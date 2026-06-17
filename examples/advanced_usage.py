"""
高级使用示例 - LlamaIndex RAG 系统

本示例展示高级功能和优化技巧，包括：
- 自定义配置
- 混合检索
- 对话历史管理
- 性能优化
"""

import os
import sys
import time
from pathlib import Path
from typing import List, Dict, Any

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    Settings,
    PromptTemplate,
    Document
)
from llama_index.core.node_parser import (
    SentenceSplitter,
    SemanticSplitterNodeParser,
    HierarchicalNodeParser
)
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.postprocessor import (
    SimilarityPostprocessor,
    LongContextReorder,
    KeywordNodePostprocessor
)
from llama_index.core.chat_engine import ContextChatEngine
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.storage.chat_store import SimpleChatStore
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb

from config.settings import settings


class AdvancedRAGSystem:
    """高级 RAG 系统类"""
    
    def __init__(self, custom_config: Dict[str, Any] = None):
        """
        初始化高级 RAG 系统
        
        Args:
            custom_config: 自定义配置字典
        """
        self.config = custom_config or {}
        self.setup_environment()
        self.index = None
        self.chat_engine = None
        self.chat_store = None
    
    def setup_environment(self):
        """设置环境和自定义配置"""
        # 设置 API Key
        os.environ["OPENAI_API_KEY"] = self.config.get('api_key', settings.openai_api_key)
        
        base_url = self.config.get('base_url', settings.openai_base_url)
        if base_url:
            os.environ["OPENAI_API_BASE"] = base_url
        
        # 自定义 LLM 配置
        llm_model = self.config.get('llm_model', settings.llm_model)
        temperature = self.config.get('temperature', settings.temperature)
        max_tokens = self.config.get('max_tokens', settings.max_tokens)
        
        Settings.llm = OpenAI(
            model=llm_model,
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        # 自定义 Embedding 配置
        embedding_model = self.config.get('embedding_model', settings.embedding_model)
        Settings.embed_model = OpenAIEmbedding(model=embedding_model)
        
        # 自定义分块配置
        Settings.chunk_size = self.config.get('chunk_size', settings.chunk_size)
        Settings.chunk_overlap = self.config.get('chunk_overlap', settings.chunk_overlap)
        
        print("✅ 自定义环境配置完成")
        print(f"   LLM 模型: {llm_model}")
        print(f"   Embedding 模型: {embedding_model}")
        print(f"   分块大小: {Settings.chunk_size}")
    
    def create_hierarchical_index(self, documents: List[Document]):
        """
        创建层次化索引
        
        层次化索引可以更好地处理长文档，保持上下文连贯性
        """
        print("🔨 创建层次化索引...")
        
        # 创建层次化节点解析器
        node_parser = HierarchicalNodeParser.from_defaults(
            chunk_sizes=[2048, 512, 128]  # 三层结构
        )
        
        nodes = node_parser.get_nodes_from_documents(documents)
        print(f"   生成 {len(nodes)} 个层次化节点")
        
        self.index = VectorStoreIndex(nodes, show_progress=True)
        print("✅ 层次化索引创建完成")
        
        return self.index
    
    def create_semantic_index(self, documents: List[Document]):
        """
        创建语义分割索引
        
        语义分割可以更好地保持文本的语义完整性
        """
        print("🔨 创建语义分割索引...")
        
        # 创建语义分割器
        splitter = SemanticSplitterNodeParser(
            buffer_size=1,
            breakpoint_percentile_threshold=95,
            embed_model=Settings.embed_model
        )
        
        nodes = splitter.get_nodes_from_documents(documents)
        print(f"   生成 {len(nodes)} 个语义节点")
        
        self.index = VectorStoreIndex(nodes, show_progress=True)
        print("✅ 语义分割索引创建完成")
        
        return self.index
    
    def create_chroma_index(self, documents: List[Document], collection_name: str = "rag_collection"):
        """
        使用 ChromaDB 创建持久化向量索引
        
        ChromaDB 提供更好的性能和持久化能力
        """
        print("🔨 创建 ChromaDB 向量索引...")
        
        # 初始化 ChromaDB 客户端
        chroma_client = chromadb.PersistentClient(path=settings.persist_dir)
        chroma_collection = chroma_client.get_or_create_collection(collection_name)
        
        # 创建向量存储
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        
        # 解析文档
        node_parser = SentenceSplitter(
            chunk_size=Settings.chunk_size,
            chunk_overlap=Settings.chunk_overlap
        )
        nodes = node_parser.get_nodes_from_documents(documents)
        
        # 创建索引
        self.index = VectorStoreIndex(
            nodes,
            storage_context=StorageContext.from_defaults(vector_store=vector_store),
            show_progress=True
        )
        
        print("✅ ChromaDB 索引创建完成")
        return self.index
    
    def hybrid_retrieval(self, query: str, top_k: int = 5):
        """
        混合检索示例
        
        结合向量检索和关键词检索，提高检索质量
        """
        print(f"\n🔍 执行混合检索: {query}")
        
        # 向量检索器
        vector_retriever = VectorIndexRetriever(
            index=self.index,
            similarity_top_k=top_k
        )
        
        # 执行向量检索
        vector_nodes = vector_retriever.retrieve(query)
        print(f"   向量检索返回 {len(vector_nodes)} 个结果")
        
        # 关键词后处理
        keyword_postprocessor = KeywordNodePostprocessor(
            required_keywords=[],  # 必须包含的关键词
            exclude_keywords=[]    # 排除的关键词
        )
        
        # 应用后处理
        filtered_nodes = keyword_postprocessor.postprocess_nodes(vector_nodes)
        print(f"   过滤后剩余 {len(filtered_nodes)} 个结果")
        
        return filtered_nodes
    
    def query_with_reranking(self, query: str, top_k: int = 5):
        """
        带重排序的查询
        
        使用相似度后处理和长上下文重排序提高结果质量
        """
        print(f"\n🎯 执行重排序查询: {query}")
        
        # 创建查询引擎，添加多个后处理器
        query_engine = self.index.as_query_engine(
            similarity_top_k=top_k * 2,  # 获取更多候选
            node_postprocessors=[
                SimilarityPostprocessor(similarity_cutoff=0.7),  # 相似度阈值
                LongContextReorder()  # 长上下文重排序
            ]
        )
        
        response = query_engine.query(query)
        
        print(f"💡 回答: {response.response}")
        print(f"\n📚 参考来源 ({len(response.source_nodes)} 个):")
        for i, node in enumerate(response.source_nodes[:3], 1):
            print(f"   [{i}] 相似度: {node.score:.4f}")
        
        return response
    
    def setup_chat_engine(self, chat_store_path: str = None):
        """
        设置对话引擎，支持对话历史管理
        
        Args:
            chat_store_path: 对话历史存储路径
        """
        print("💬 设置对话引擎...")
        
        # 创建对话存储
        if chat_store_path:
            try:
                self.chat_store = SimpleChatStore.from_persist_path(chat_store_path)
                print("   加载已有对话历史")
            except:
                self.chat_store = SimpleChatStore()
                print("   创建新的对话存储")
        else:
            self.chat_store = SimpleChatStore()
        
        # 创建对话记忆缓冲区
        memory = ChatMemoryBuffer.from_defaults(
            token_limit=4096  # 对话历史 token 限制
        )
        
        # 创建对话引擎
        self.chat_engine = ContextChatEngine.from_defaults(
            retriever=self.index.as_retriever(similarity_top_k=3),
            chat_store=self.chat_store,
            memory=memory,
            system_prompt=(
                "你是一个专业的助手，能够基于提供的文档内容回答问题。\n"
                "请准确、详细地回答用户的问题，并在适当的时候引用文档内容。"
            )
        )
        
        print("✅ 对话引擎设置完成")
    
    def chat(self, message: str, session_id: str = "default"):
        """
        进行对话
        
        Args:
            message: 用户消息
            session_id: 会话 ID，用于区分不同对话
        
        Returns:
            助手回复
        """
        if not self.chat_engine:
            self.setup_chat_engine()
        
        print(f"\n👤 用户: {message}")
        response = self.chat_engine.chat(message, chat_id=session_id)
        print(f"🤖 助手: {response.response}")
        
        return response
    
    def save_chat_history(self, chat_store_path: str):
        """保存对话历史"""
        if self.chat_store:
            self.chat_store.persist(chat_store_path)
            print(f"✅ 对话历史已保存到 {chat_store_path}")
    
    def clear_chat_history(self, session_id: str = "default"):
        """清除指定会话的对话历史"""
        if self.chat_store:
            self.chat_store.delete_messages(session_id)
            print(f"✅ 已清除会话 {session_id} 的对话历史")


def performance_optimization_tips():
    """性能优化技巧示例"""
    print("\n" + "=" * 60)
    print("⚡ 性能优化技巧")
    print("=" * 60)
    
    tips = [
        ("1. 使用更小的分块大小", 
         "较小的分块可以提高检索精度，但可能丢失上下文。建议 256-512 tokens"),
        
        ("2. 调整检索数量 (top_k)", 
         "top_k=3-5 通常足够，过多会增加 LLM 调用成本"),
        
        ("3. 使用相似度阈值过滤", 
         "设置 similarity_cutoff 过滤低质量结果"),
        
        ("4. 启用流式输出", 
         "streaming=True 可以更快看到响应，改善用户体验"),
        
        ("5. 使用持久化向量存储", 
         "ChromaDB、Pinecone 等提供更好的性能和持久化"),
        
        ("6. 批量处理文档", 
         "一次性处理多个文档比逐个处理更高效"),
        
        ("7. 缓存查询结果", 
         "对常见查询使用缓存减少重复计算"),
        
        ("8. 异步处理", 
         "使用 async API 提高并发性能")
    ]
    
    for title, description in tips:
        print(f"\n{title}")
        print(f"   {description}")


def benchmark_query(index, queries: List[str], iterations: int = 5):
    """
    查询性能基准测试
    
    Args:
        index: 索引对象
        queries: 查询列表
        iterations: 每个查询的迭代次数
    """
    print("\n" + "=" * 60)
    print("📊 查询性能基准测试")
    print("=" * 60)
    
    query_engine = index.as_query_engine(similarity_top_k=3)
    
    for query in queries:
        times = []
        print(f"\n查询: {query}")
        
        for i in range(iterations):
            start = time.time()
            response = query_engine.query(query)
            elapsed = time.time() - start
            times.append(elapsed)
            print(f"  第 {i+1} 次: {elapsed:.3f}s")
        
        avg_time = sum(times) / len(times)
        print(f"  平均时间: {avg_time:.3f}s")
        print(f"  最小时间: {min(times):.3f}s")
        print(f"  最大时间: {max(times):.3f}s")


def custom_prompt_template():
    """自定义提示词模板示例"""
    print("\n" + "=" * 60)
    print("📝 自定义提示词模板")
    print("=" * 60)
    
    # 自定义问答模板
    qa_template = PromptTemplate(
        "你是一个专业的文档助手。请基于以下上下文回答问题。\n"
        "如果上下文中没有相关信息，请明确说明。\n\n"
        "上下文:\n{context_str}\n\n"
        "问题: {query_str}\n\n"
        "请提供详细、准确的回答:"
    )
    
    print("自定义问答模板:")
    print(qa_template.template)
    
    # 自定义精炼模板
    refine_template = PromptTemplate(
        "原始问题: {query_str}\n"
        "已有回答: {existing_answer}\n"
        "新上下文: {context_msg}\n\n"
        "请基于新上下文优化已有回答，使其更加完整和准确:"
    )
    
    print("\n自定义精炼模板:")
    print(refine_template.template)
    
    return qa_template, refine_template


def main():
    """主函数 - 演示高级功能"""
    print("=" * 60)
    print("🚀 LlamaIndex RAG 高级使用示例")
    print("=" * 60)
    
    # 自定义配置
    custom_config = {
        'llm_model': 'gpt-3.5-turbo',
        'embedding_model': 'text-embedding-ada-002',
        'chunk_size': 512,
        'chunk_overlap': 50,
        'temperature': 0.1
    }
    
    # 创建高级 RAG 系统
    rag_system = AdvancedRAGSystem(custom_config)
    
    # 加载文档
    from examples.basic_usage import load_documents
    documents = load_documents()
    
    if not documents:
        print("\n💡 提示: 请在 data 目录中添加文档文件")
        return
    
    # 创建索引（选择一种方式）
    # rag_system.create_hierarchical_index(documents)
    rag_system.create_semantic_index(documents)
    
    # 演示混合检索
    print("\n" + "=" * 60)
    print("🔍 混合检索示例")
    print("=" * 60)
    rag_system.hybrid_retrieval("文档的主要内容是什么？")
    
    # 演示重排序查询
    print("\n" + "=" * 60)
    print("🎯 重排序查询示例")
    print("=" * 60)
    rag_system.query_with_reranking("请总结文档的核心观点")
    
    # 演示对话功能
    print("\n" + "=" * 60)
    print("💬 对话历史管理示例")
    print("=" * 60)
    rag_system.setup_chat_engine()
    rag_system.chat("这个文档主要讲了什么？")
    rag_system.chat("能详细解释一下吗？")
    rag_system.chat("有哪些实际应用场景？")
    
    # 性能优化建议
    performance_optimization_tips()
    
    # 自定义提示词模板
    custom_prompt_template()
    
    # 性能基准测试
    # benchmark_query(rag_system.index, ["测试查询1", "测试查询2"])


if __name__ == "__main__":
    main()