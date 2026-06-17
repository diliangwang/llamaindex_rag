"""
基础使用示例 - LlamaIndex RAG 系统

本示例展示完整的 RAG 系统使用流程，包括：
- 文档加载
- 索引构建
- 查询示例
- 流式输出
"""

import os
import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI

from config.settings import settings


def setup_environment():
    """设置环境和配置"""
    # 设置 API Key
    os.environ["OPENAI_API_KEY"] = settings.openai_api_key
    if settings.openai_api_base:
        os.environ["OPENAI_API_BASE"] = settings.openai_api_base
    
    # 配置全局设置
    Settings.llm = OpenAI(
        model=settings.openai_model_name,
        temperature=settings.temperature,
        max_tokens=settings.max_tokens
    )
    Settings.embed_model = OpenAIEmbedding(
        model=settings.embedding_model_name
    )
    Settings.chunk_size = settings.chunk_size
    Settings.chunk_overlap = settings.chunk_overlap
    
    print("✅ 环境配置完成")


def load_documents(data_dir: str = None):
    """
    加载文档
    
    Args:
        data_dir: 文档目录路径，默认使用配置中的路径
    
    Returns:
        Document 对象列表
    """
    if data_dir is None:
        data_dir = settings.data_dir
    
    print(f"📂 正在从 {data_dir} 加载文档...")
    
    # 检查目录是否存在
    if not os.path.exists(data_dir):
        os.makedirs(data_dir, exist_ok=True)
        print(f"⚠️  目录 {data_dir} 不存在，已创建空目录")
        print("   请将文档文件放入该目录后重新运行")
        return None
    
    # 加载文档
    documents = SimpleDirectoryReader(
        data_dir,
        recursive=True,  # 递归读取子目录
        required_exts=[".txt", ".pdf", ".md", ".docx"]  # 支持的文件类型
    ).load_data()
    
    print(f"✅ 成功加载 {len(documents)} 个文档")
    return documents


def create_index(documents, persist_dir: str = None):
    """
    创建向量索引
    
    Args:
        documents: 文档列表
        persist_dir: 索引持久化目录
    
    Returns:
        VectorStoreIndex 对象
    """
    if persist_dir is None:
        persist_dir = settings.persist_dir
    
    print("🔨 正在构建索引...")
    
    # 创建节点解析器
    node_parser = SentenceSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap
    )
    
    # 解析文档为节点
    nodes = node_parser.get_nodes_from_documents(documents)
    print(f"   生成 {len(nodes)} 个文本块")
    
    # 创建索引
    index = VectorStoreIndex(nodes, show_progress=True)
    
    # 持久化索引
    if persist_dir:
        index.storage_context.persist(persist_dir)
        print(f"✅ 索引已保存到 {persist_dir}")
    
    return index


def load_index(persist_dir: str = None):
    """
    加载已存在的索引
    
    Args:
        persist_dir: 索引持久化目录
    
    Returns:
        VectorStoreIndex 对象
    """
    from llama_index.core import StorageContext, load_index_from_storage
    
    if persist_dir is None:
        persist_dir = settings.persist_dir
    
    print(f"📂 正在从 {persist_dir} 加载索引...")
    
    storage_context = StorageContext.from_defaults(persist_dir=persist_dir)
    index = load_index_from_storage(storage_context)
    
    print("✅ 索引加载完成")
    return index


def query_index(index, query_text: str):
    """
    查询索引
    
    Args:
        index: VectorStoreIndex 对象
        query_text: 查询文本
    
    Returns:
        查询响应
    """
    print(f"\n❓ 查询: {query_text}")
    print("-" * 50)
    
    # 创建查询引擎
    query_engine = index.as_query_engine(
        similarity_top_k=3,  # 返回最相关的 3 个文档块
        response_mode="compact"  # 响应模式
    )
    
    # 执行查询
    response = query_engine.query(query_text)
    
    print(f"💡 回答: {response.response}")
    print("\n📚 参考来源:")
    for i, node in enumerate(response.source_nodes, 1):
        print(f"   [{i}] 相似度: {node.score:.4f}")
        print(f"       内容: {node.node.text[:100]}...")
    
    return response


def query_with_streaming(index, query_text: str):
    """
    流式输出查询结果
    
    Args:
        index: VectorStoreIndex 对象
        query_text: 查询文本
    """
    print(f"\n❓ 查询 (流式): {query_text}")
    print("-" * 50)
    
    # 创建流式查询引擎
    query_engine = index.as_query_engine(
        similarity_top_k=3,
        streaming=True
    )
    
    # 执行流式查询
    streaming_response = query_engine.query(query_text)
    
    print("💡 回答: ", end="", flush=True)
    for text in streaming_response.response_gen:
        print(text, end="", flush=True)
    print("\n")


def basic_rag_workflow():
    """完整的 RAG 工作流示例"""
    print("=" * 60)
    print("🚀 LlamaIndex RAG 基础使用示例")
    print("=" * 60)
    
    # 1. 设置环境
    setup_environment()
    
    # 2. 加载文档
    documents = load_documents()
    if not documents:
        print("\n💡 提示: 请在 data 目录中添加文档文件")
        return
    
    # 3. 创建索引
    index = create_index(documents)
    
    # 4. 执行查询
    print("\n" + "=" * 60)
    print("📝 开始查询测试")
    print("=" * 60)
    
    # 示例查询
    queries = [
        "这个文档的主要内容是什么？",
        "有哪些关键概念？",
        "请总结文档的核心观点"
    ]
    
    for query in queries:
        query_index(index, query)
        print()
    
    # 5. 流式输出示例
    print("\n" + "=" * 60)
    print("🌊 流式输出示例")
    print("=" * 60)
    query_with_streaming(index, "请详细解释文档的主要内容")


def load_and_query():
    """加载已有索引并查询"""
    print("=" * 60)
    print("📂 加载已有索引并查询")
    print("=" * 60)
    
    # 设置环境
    setup_environment()
    
    # 加载索引
    try:
        index = load_index()
        
        # 交互式查询
        print("\n💬 进入交互模式 (输入 'quit' 退出)")
        while True:
            query = input("\n请输入问题: ").strip()
            if query.lower() == 'quit':
                break
            if query:
                query_index(index, query)
    except Exception as e:
        print(f"❌ 加载索引失败: {e}")
        print("💡 请先运行 basic_rag_workflow() 创建索引")


if __name__ == "__main__":
    # 运行完整工作流
    basic_rag_workflow()
    
    # 或者加载已有索引
    # load_and_query()