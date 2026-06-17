#!/usr/bin/env python3
"""
LlamaIndex RAG 系统主入口脚本

提供命令行接口，支持：
- 索引构建
- 文档查询
- 交互模式
"""

import os
import sys
import argparse
import json
from pathlib import Path
from typing import Optional

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai_like import OpenAILike

from config.settings import settings


class RAGCLI:
    """RAG 系统命令行接口"""
    
    def __init__(self, config_file: Optional[str] = None):
        """
        初始化 CLI
        
        Args:
            config_file: 配置文件路径
        """
        self.config = self._load_config(config_file)
        self.index = None
        self.setup_environment()
    
    def _load_config(self, config_file: Optional[str]) -> dict:
        """加载配置文件"""
        if config_file and os.path.exists(config_file):
            with open(config_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {}
    
    def setup_environment(self):
        """设置环境"""
        # 设置 API Key
        api_key = self.config.get('api_key', settings.openai_api_key)
        os.environ["OPENAI_API_KEY"] = api_key
        
        base_url = self.config.get('base_url', settings.openai_base_url)
        if base_url:
            os.environ["OPENAI_API_BASE"] = base_url
        
        # 配置 LLM
        llm_model = self.config.get('llm_model', settings.llm_model)
        Settings.llm = OpenAILike(
            model=llm_model,
            temperature=self.config.get('temperature', settings.temperature),
            max_tokens=self.config.get('max_tokens', settings.max_tokens),
            api_key=api_key,
            api_base=base_url,
            is_chat_model=True,
            context_window=32768,
        )
        
        # 配置 Embedding
        embedding_model = self.config.get('embedding_model', settings.embedding_model)
        Settings.embed_model = OpenAIEmbedding(
            model_name=embedding_model,
            embed_batch_size=10,  # DashScope 限制单次 batch 不超过 10
        )
        
        # 配置分块
        Settings.chunk_size = self.config.get('chunk_size', settings.chunk_size)
        Settings.chunk_overlap = self.config.get('chunk_overlap', settings.chunk_overlap)
    
    def build_index(self, data_dir: str, persist_dir: str, force: bool = False):
        """
        构建索引
        
        Args:
            data_dir: 数据目录
            persist_dir: 持久化目录
            force: 是否强制重建
        """
        print("=" * 60)
        print("🔨 构建索引")
        print("=" * 60)
        
        # 检查数据目录
        if not os.path.exists(data_dir):
            print(f"❌ 数据目录不存在: {data_dir}")
            return False
        
        # 检查是否已有索引
        if os.path.exists(persist_dir) and not force:
            print(f"⚠️  索引已存在: {persist_dir}")
            print("   使用 --force 参数强制重建")
            return False
        
        # 创建持久化目录
        os.makedirs(persist_dir, exist_ok=True)
        
        # 加载文档
        print(f"📂 加载文档: {data_dir}")
        documents = SimpleDirectoryReader(
            data_dir,
            recursive=True,
            required_exts=[".txt", ".pdf", ".md", ".docx", ".json"]
        ).load_data()
        
        if not documents:
            print("❌ 未找到文档")
            return False
        
        print(f"✅ 加载 {len(documents)} 个文档")
        
        # 解析节点
        print("📝 解析文档...")
        node_parser = SentenceSplitter(
            chunk_size=Settings.chunk_size,
            chunk_overlap=Settings.chunk_overlap
        )
        nodes = node_parser.get_nodes_from_documents(documents)
        print(f"✅ 生成 {len(nodes)} 个文本块")
        
        # 创建索引
        print("🔍 创建向量索引...")
        self.index = VectorStoreIndex(nodes, show_progress=True)
        
        # 持久化
        print(f"💾 保存索引到: {persist_dir}")
        self.index.storage_context.persist(persist_dir)
        
        print("\n✅ 索引构建完成!")
        return True
    
    def load_index(self, persist_dir: str):
        """
        加载索引
        
        Args:
            persist_dir: 持久化目录
        """
        from llama_index.core import StorageContext, load_index_from_storage
        
        if not os.path.exists(persist_dir):
            print(f"❌ 索引不存在: {persist_dir}")
            print("   请先使用 'build' 命令构建索引")
            return False
        
        print(f"📂 加载索引: {persist_dir}")
        storage_context = StorageContext.from_defaults(persist_dir=persist_dir)
        self.index = load_index_from_storage(storage_context)
        print("✅ 索引加载完成")
        
        return True
    
    def query(self, query_text: str, persist_dir: str, top_k: int = 3, 
              streaming: bool = False):
        """
        查询
        
        Args:
            query_text: 查询文本
            persist_dir: 持久化目录
            top_k: 返回结果数量
            streaming: 是否流式输出
        """
        # 加载索引
        if not self.index:
            if not self.load_index(persist_dir):
                return
        
        print("=" * 60)
        print("❓ 查询")
        print("=" * 60)
        print(f"问题: {query_text}")
        print("-" * 60)
        
        # 创建查询引擎
        query_engine = self.index.as_query_engine(
            similarity_top_k=top_k,
            streaming=streaming
        )
        
        # 执行查询
        if streaming:
            print("💡 回答: ", end="", flush=True)
            response = query_engine.query(query_text)
            for text in response.response_gen:
                print(text, end="", flush=True)
            print("\n")
        else:
            response = query_engine.query(query_text)
            print(f"💡 回答: {response.response}")
        
        # 显示来源
        print("\n📚 参考来源:")
        for i, node in enumerate(response.source_nodes, 1):
            print(f"   [{i}] 相似度: {node.score:.4f}")
            print(f"       {node.node.text[:100]}...")
    
    def interactive_mode(self, persist_dir: str, top_k: int = 3):
        """
        交互模式
        
        Args:
            persist_dir: 持久化目录
            top_k: 返回结果数量
        """
        # 加载索引
        if not self.index:
            if not self.load_index(persist_dir):
                return
        
        print("=" * 60)
        print("💬 交互模式")
        print("=" * 60)
        print("输入问题进行查询，输入 'quit' 或 'exit' 退出")
        print("输入 'clear' 清屏，输入 'help' 查看帮助")
        print("-" * 60)
        
        # 创建查询引擎
        query_engine = self.index.as_query_engine(
            similarity_top_k=top_k,
            streaming=True
        )
        
        while True:
            try:
                query = input("\n👤 你: ").strip()
                
                if not query:
                    continue
                
                # 命令处理
                if query.lower() in ['quit', 'exit']:
                    print("👋 再见!")
                    break
                elif query.lower() == 'clear':
                    os.system('clear' if os.name != 'nt' else 'cls')
                    continue
                elif query.lower() == 'help':
                    print("\n可用命令:")
                    print("  quit/exit - 退出程序")
                    print("  clear     - 清屏")
                    print("  help      - 显示帮助")
                    continue
                
                # 执行查询
                print("🤖 助手: ", end="", flush=True)
                response = query_engine.query(query)
                for text in response.response_gen:
                    print(text, end="", flush=True)
                print()
                
            except KeyboardInterrupt:
                print("\n\n👋 再见!")
                break
            except Exception as e:
                print(f"\n❌ 错误: {e}")
    
    def show_stats(self, persist_dir: str):
        """
        显示索引统计信息
        
        Args:
            persist_dir: 持久化目录
        """
        if not self.load_index(persist_dir):
            return
        
        print("=" * 60)
        print("📊 索引统计")
        print("=" * 60)
        
        # 获取索引信息
        docstore = self.index.docstore
        
        print(f"索引路径: {persist_dir}")
        print(f"文档数量: {len(docstore.docs)}")
        print(f"节点数量: {len(self.index.index_struct.nodes_dict)}")
        print(f"分块大小: {Settings.chunk_size}")
        print(f"分块重叠: {Settings.chunk_overlap}")
        print(f"LLM 模型: {self.config.get('llm_model', settings.llm_model)}")
        print(f"Embedding 模型: {self.config.get('embedding_model', settings.embedding_model)}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="LlamaIndex RAG 系统命令行工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 构建索引
  python main.py build --data-dir ./data --persist-dir ./storage
  
  # 查询
  python main.py query --question "文档的主要内容是什么？"
  
  # 交互模式
  python main.py interactive
  
  # 显示统计信息
  python main.py stats
        """
    )
    
    # 全局参数
    parser.add_argument('--config', type=str, help='配置文件路径')
    parser.add_argument('--persist-dir', type=str, default=settings.persist_dir,
                        help='索引持久化目录')
    
    # 子命令
    subparsers = parser.add_subparsers(dest='command', help='可用命令')
    
    # build 命令
    build_parser = subparsers.add_parser('build', help='构建索引')
    build_parser.add_argument('--data-dir', type=str, default=settings.data_dir,
                              help='数据目录')
    build_parser.add_argument('--force', action='store_true',
                              help='强制重建索引')
    
    # query 命令
    query_parser = subparsers.add_parser('query', help='查询')
    query_parser.add_argument('--question', '-q', type=str, required=True,
                              help='查询问题')
    query_parser.add_argument('--top-k', type=int, default=3,
                              help='返回结果数量')
    query_parser.add_argument('--streaming', action='store_true',
                              help='流式输出')
    
    # interactive 命令
    interactive_parser = subparsers.add_parser('interactive', help='交互模式')
    interactive_parser.add_argument('--top-k', type=int, default=3,
                                     help='返回结果数量')
    
    # stats 命令
    stats_parser = subparsers.add_parser('stats', help='显示统计信息')
    
    args = parser.parse_args()
    
    # 创建 CLI 实例
    cli = RAGCLI(config_file=args.config)
    
    # 执行命令
    if args.command == 'build':
        cli.build_index(args.data_dir, args.persist_dir, args.force)
    elif args.command == 'query':
        cli.query(args.question, args.persist_dir, args.top_k, args.streaming)
    elif args.command == 'interactive':
        cli.interactive_mode(args.persist_dir, args.top_k)
    elif args.command == 'stats':
        cli.show_stats(args.persist_dir)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()