"""
LlamaIndex RAG 系统核心模块

提供完整的RAG（检索增强生成）功能，包括：
- 混合检索器（向量检索 + 关键词检索）
- RAG引擎核心
- 文档处理
- 向量存储
- 嵌入模型集成
"""

__version__ = "1.0.0"
__author__ = "RAG System"

# 检索器模块
from .retrievers.hybrid_retriever import (
    HybridRetriever,
    BM25Retriever,
    RetrievalMode,
    RetrieverConfig,
    create_hybrid_retriever
)

# RAG引擎模块
from .engines.rag_engine import (
    RAGEngine,
    RAGEngineConfig,
    ConversationHistory,
    RetrievalMode as EngineRetrievalMode,
    create_rag_engine
)

# 导出的主要类和函数
__all__ = [
    # 版本信息
    "__version__",
    "__author__",
    
    # 检索器
    "HybridRetriever",
    "BM25Retriever",
    "RetrievalMode",
    "RetrieverConfig",
    "create_hybrid_retriever",
    
    # RAG引擎
    "RAGEngine",
    "RAGEngineConfig",
    "ConversationHistory",
    "EngineRetrievalMode",
    "create_rag_engine",
]


# 便捷导入函数
def get_default_config():
    """获取默认配置"""
    from .retrievers.hybrid_retriever import RetrieverConfig
    from .engines.rag_engine import RAGEngineConfig
    
    return {
        "retriever": RetrieverConfig(),
        "engine": RAGEngineConfig()
    }


def quick_setup(
    llm,
    embed_model,
    documents=None,
    persist_dir=None
):
    """
    快速设置RAG系统
    
    Args:
        llm: 大语言模型实例
        embed_model: 嵌入模型实例
        documents: 文档列表（可选）
        persist_dir: 索引持久化目录（可选）
    
    Returns:
        配置好的RAGEngine实例
    
    Example:
        >>> from llama_index.llms.openai import OpenAI
        >>> from llama_index.embeddings.openai import OpenAIEmbedding
        >>> 
        >>> llm = OpenAI(model="gpt-3.5-turbo")
        >>> embed_model = OpenAIEmbedding()
        >>> 
        >>> engine = quick_setup(llm, embed_model)
        >>> response = engine.query("你的问题")
    """
    from .engines.rag_engine import RAGEngineConfig, create_rag_engine
    
    config = RAGEngineConfig(persist_dir=persist_dir)
    
    engine = create_rag_engine(
        llm=llm,
        embed_model=embed_model,
        config=config,
        documents=documents
    )
    
    return engine