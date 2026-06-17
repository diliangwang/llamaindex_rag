"""
RAG引擎核心模块
整合文档加载、嵌入、向量存储、检索，支持流式输出和对话历史
"""

from typing import List, Dict, Any, Optional, Callable, AsyncGenerator
from dataclasses import dataclass, field
from enum import Enum
import asyncio
import time
import json
from collections import deque
from pathlib import Path

from llama_index.core import (
    VectorStoreIndex,
    Document,
    SimpleDirectoryReader,
    StorageContext,
    load_index_from_storage,
    Settings
)
from llama_index.core.node_parser import SimpleNodeParser, NodeParser
from llama_index.core.schema import NodeWithScore, QueryBundle
from llama_index.core.response_synthesizers import get_response_synthesizer
from llama_index.core.prompts import PromptTemplate
from llama_index.core.llms import LLM, ChatMessage
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.callbacks import CallbackManager
from llama_index.core.base.base_retriever import BaseRetriever

import logging

logger = logging.getLogger(__name__)


class RetrievalMode(str, Enum):
    """检索模式"""
    VECTOR = "vector"
    KEYWORD = "keyword"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


@dataclass
class RAGEngineConfig:
    """RAG引擎配置"""
    # 文档处理参数
    chunk_size: int = 512
    chunk_overlap: int = 50
    
    # 检索参数
    retrieval_mode: RetrievalMode = RetrievalMode.HYBRID
    top_k: int = 5
    similarity_threshold: float = 0.0
    
    # 生成参数
    max_tokens: int = 2048
    temperature: float = 0.7
    
    # 流式输出
    streaming: bool = True
    
    # 对话历史
    max_history_length: int = 10
    
    # 性能优化
    enable_cache: bool = True
    cache_ttl: int = 3600
    batch_size: int = 10
    
    # 存储路径
    persist_dir: Optional[str] = None
    
    # Prompt模板
    system_prompt: str = """你是一个专业的AI助手，请基于提供的上下文信息回答用户问题。
如果上下文中没有相关信息，请明确告知用户，不要编造答案。
回答时请保持专业、准确、简洁。"""

    qa_prompt_template: str = """上下文信息：
{context_str}

用户问题：{query_str}

请基于上述上下文信息回答用户问题。如果上下文中没有相关信息，请明确说明。"""


@dataclass
class ConversationHistory:
    """对话历史"""
    max_length: int = 10
    messages: deque = field(default_factory=lambda: deque(maxlen=10))
    
    def add_message(self, role: str, content: str):
        """添加消息"""
        self.messages.append({
            "role": role,
            "content": content,
            "timestamp": time.time()
        })
    
    def get_messages(self) -> List[Dict]:
        """获取所有消息"""
        return list(self.messages)
    
    def clear(self):
        """清空历史"""
        self.messages.clear()
    
    def to_string(self, max_messages: Optional[int] = None) -> str:
        """转换为字符串格式"""
        messages = list(self.messages)
        if max_messages:
            messages = messages[-max_messages:]
        
        history_str = ""
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            history_str += f"{role}: {content}\n"
        
        return history_str


class RAGEngine:
    """
    RAG引擎核心类
    整合文档加载、嵌入、向量存储、检索和生成
    """
    
    def __init__(
        self,
        llm: Optional[LLM] = None,
        embed_model: Optional[BaseEmbedding] = None,
        retriever: Optional[BaseRetriever] = None,
        config: Optional[RAGEngineConfig] = None,
        callback_manager: Optional[CallbackManager] = None,
        **kwargs
    ):
        """
        初始化RAG引擎
        
        Args:
            llm: 大语言模型
            embed_model: 嵌入模型
            retriever: 检索器
            config: 引擎配置
            callback_manager: 回调管理器
        """
        self.config = config or RAGEngineConfig()
        self.llm = llm
        self.embed_model = embed_model
        self.retriever = retriever
        self.callback_manager = callback_manager
        
        # 初始化组件
        self.index: Optional[VectorStoreIndex] = None
        self.documents: List[Document] = []
        self.node_parser: Optional[NodeParser] = None
        
        # 对话历史
        self.conversation_history = ConversationHistory(
            max_length=self.config.max_history_length
        )
        
        # 缓存
        self._query_cache: Dict[str, Any] = {}
        self._embedding_cache: Dict[str, List[float]] = {}
        
        # 设置全局配置
        if llm:
            Settings.llm = llm
        if embed_model:
            Settings.embed_model = embed_model
        
        # 初始化Prompt模板
        self._init_prompts()
        
        logger.info(f"RAG引擎初始化完成，配置: {self.config}")
    
    def _init_prompts(self):
        """初始化Prompt模板"""
        self.qa_prompt = PromptTemplate(self.config.qa_prompt_template)
        
        # 设置系统Prompt
        if self.llm and hasattr(self.llm, 'system_prompt'):
            self.llm.system_prompt = self.config.system_prompt
    
    def load_documents(
        self,
        documents: List[Document],
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None
    ):
        """
        加载文档
        
        Args:
            documents: 文档列表
            chunk_size: 分块大小
            chunk_overlap: 分块重叠
        """
        self.documents = documents
        
        # 创建节点解析器
        chunk_size = chunk_size or self.config.chunk_size
        chunk_overlap = chunk_overlap or self.config.chunk_overlap
        
        self.node_parser = SimpleNodeParser.from_defaults(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        
        # 解析文档为节点
        nodes = self.node_parser.get_nodes_from_documents(documents)
        
        logger.info(f"文档加载完成，文档数: {len(documents)}, 节点数: {len(nodes)}")
        
        return nodes
    
    def load_documents_from_directory(
        self,
        directory: str,
        recursive: bool = True,
        required_exts: Optional[List[str]] = None
    ) -> List[Document]:
        """
        从目录加载文档
        
        Args:
            directory: 目录路径
            recursive: 是否递归加载
            required_exts: 需要的文件扩展名列表
        
        Returns:
            文档列表
        """
        reader = SimpleDirectoryReader(
            input_dir=directory,
            recursive=recursive,
            required_exts=required_exts
        )
        
        documents = reader.load_data()
        self.documents = documents
        
        logger.info(f"从目录 {directory} 加载了 {len(documents)} 个文档")
        
        return documents
    
    def build_index(
        self,
        documents: Optional[List[Document]] = None,
        show_progress: bool = True
    ):
        """
        构建向量索引
        
        Args:
            documents: 文档列表（如果为None则使用已加载的文档）
            show_progress: 是否显示进度
        """
        if documents:
            self.documents = documents
        
        if not self.documents:
            raise ValueError("没有文档可以构建索引")
        
        # 解析节点
        if not self.node_parser:
            self.node_parser = SimpleNodeParser.from_defaults(
                chunk_size=self.config.chunk_size,
                chunk_overlap=self.config.chunk_overlap
            )
        
        nodes = self.node_parser.get_nodes_from_documents(self.documents)
        
        # 构建索引
        self.index = VectorStoreIndex(
            nodes,
            show_progress=show_progress,
            callback_manager=self.callback_manager
        )
        
        logger.info(f"索引构建完成，节点数: {len(nodes)}")
        
        return self.index
    
    def load_index(self, persist_dir: Optional[str] = None):
        """
        加载已保存的索引
        
        Args:
            persist_dir: 索引存储目录
        """
        persist_dir = persist_dir or self.config.persist_dir
        if not persist_dir:
            raise ValueError("未指定索引存储目录")
        
        storage_context = StorageContext.from_defaults(persist_dir=persist_dir)
        self.index = load_index_from_storage(storage_context)
        
        logger.info(f"索引加载完成，目录: {persist_dir}")
        
        return self.index
    
    def save_index(self, persist_dir: Optional[str] = None):
        """
        保存索引
        
        Args:
            persist_dir: 索引存储目录
        """
        if not self.index:
            raise ValueError("没有索引可以保存")
        
        persist_dir = persist_dir or self.config.persist_dir
        if not persist_dir:
            raise ValueError("未指定索引存储目录")
        
        # 确保目录存在
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        
        self.index.storage_context.persist(persist_dir=persist_dir)
        
        logger.info(f"索引保存完成，目录: {persist_dir}")
    
    def set_retriever(self, retriever: BaseRetriever):
        """设置检索器"""
        self.retriever = retriever
        logger.info("检索器已设置")
    
    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None
    ) -> List[NodeWithScore]:
        """
        检索相关文档
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
        
        Returns:
            检索结果列表
        """
        if not self.retriever and not self.index:
            raise ValueError("没有可用的检索器或索引")
        
        # 使用配置的检索器或默认的索引检索器
        retriever = self.retriever or self.index.as_retriever(
            similarity_top_k=top_k or self.config.top_k
        )
        
        # 检查缓存
        cache_key = f"retrieve:{query}:{top_k or self.config.top_k}"
        if self.config.enable_cache and cache_key in self._query_cache:
            logger.debug(f"检索缓存命中: {query}")
            return self._query_cache[cache_key]
        
        # 执行检索
        query_bundle = QueryBundle(query_str=query)
        results = retriever.retrieve(query_bundle)
        
        # 过滤低分结果
        if self.config.similarity_threshold > 0:
            results = [
                r for r in results
                if r.score >= self.config.similarity_threshold
            ]
        
        # 限制结果数量
        top_k = top_k or self.config.top_k
        results = results[:top_k]
        
        # 缓存结果
        if self.config.enable_cache:
            self._query_cache[cache_key] = results
        
        logger.info(f"检索完成，查询: {query}, 返回结果数: {len(results)}")
        
        return results
    
    def _build_context(
        self,
        nodes: List[NodeWithScore],
        max_context_length: Optional[int] = None
    ) -> str:
        """
        构建上下文
        
        Args:
            nodes: 检索到的节点
            max_context_length: 最大上下文长度
        
        Returns:
            上下文字符串
        """
        context_parts = []
        total_length = 0
        max_length = max_context_length or 4000
        
        for i, node in enumerate(nodes):
            content = node.node.get_content()
            metadata = node.node.metadata
            
            # 添加来源信息
            source_info = ""
            if 'file_name' in metadata:
                source_info = f"[来源: {metadata['file_name']}]"
            
            part = f"\n--- 文档片段 {i+1} {source_info} ---\n{content}\n"
            
            # 检查长度限制
            if total_length + len(part) > max_length:
                break
            
            context_parts.append(part)
            total_length += len(part)
        
        return "".join(context_parts)
    
    def _build_prompt(
        self,
        query: str,
        context: str,
        include_history: bool = True
    ) -> str:
        """
        构建完整的Prompt
        
        Args:
            query: 用户查询
            context: 上下文
            include_history: 是否包含对话历史
        
        Returns:
            完整的Prompt
        """
        # 添加对话历史
        history_str = ""
        if include_history and len(self.conversation_history.messages) > 0:
            history_str = f"\n对话历史：\n{self.conversation_history.to_string(max_messages=5)}\n"
        
        # 构建完整Prompt
        prompt = self.qa_prompt.format(
            context_str=context,
            query_str=query
        )
        
        if history_str:
            prompt = history_str + prompt
        
        return prompt
    
    def query(
        self,
        query: str,
        top_k: Optional[int] = None,
        include_history: bool = True,
        **kwargs
    ) -> str:
        """
        执行查询（同步）
        
        Args:
            query: 查询文本
            top_k: 检索结果数量
            include_history: 是否包含对话历史
        
        Returns:
            回答文本
        """
        if not self.llm:
            raise ValueError("未配置LLM")
        
        start_time = time.time()
        
        # 检索相关文档
        nodes = self.retrieve(query, top_k)
        
        if not nodes:
            return "抱歉，没有找到相关的信息。"
        
        # 构建上下文
        context = self._build_context(nodes)
        
        # 构建Prompt
        prompt = self._build_prompt(query, context, include_history)
        
        # 生成回答
        if self.config.streaming:
            # 流式生成
            response_text = ""
            for chunk in self._stream_generate(prompt):
                response_text += chunk
        else:
            # 同步生成
            response = self.llm.complete(prompt)
            response_text = response.text
        
        # 保存对话历史
        self.conversation_history.add_message("user", query)
        self.conversation_history.add_message("assistant", response_text)
        
        elapsed_time = time.time() - start_time
        logger.info(f"查询完成，耗时: {elapsed_time:.2f}秒")
        
        return response_text
    
    async def aquery(
        self,
        query: str,
        top_k: Optional[int] = None,
        include_history: bool = True,
        **kwargs
    ) -> str:
        """
        执行查询（异步）
        
        Args:
            query: 查询文本
            top_k: 检索结果数量
            include_history: 是否包含对话历史
        
        Returns:
            回答文本
        """
        if not self.llm:
            raise ValueError("未配置LLM")
        
        start_time = time.time()
        
        # 异步检索
        nodes = await asyncio.to_thread(self.retrieve, query, top_k)
        
        if not nodes:
            return "抱歉，没有找到相关的信息。"
        
        # 构建上下文
        context = self._build_context(nodes)
        
        # 构建Prompt
        prompt = self._build_prompt(query, context, include_history)
        
        # 异步生成
        if hasattr(self.llm, 'acomplete'):
            response = await self.llm.acomplete(prompt)
            response_text = response.text
        else:
            response_text = await asyncio.to_thread(
                self.llm.complete,
                prompt
            )
            if hasattr(response_text, 'text'):
                response_text = response_text.text
        
        # 保存对话历史
        self.conversation_history.add_message("user", query)
        self.conversation_history.add_message("assistant", response_text)
        
        elapsed_time = time.time() - start_time
        logger.info(f"异步查询完成，耗时: {elapsed_time:.2f}秒")
        
        return response_text
    
    def stream_query(
        self,
        query: str,
        top_k: Optional[int] = None,
        include_history: bool = True,
        **kwargs
    ):
        """
        流式查询
        
        Args:
            query: 查询文本
            top_k: 检索结果数量
            include_history: 是否包含对话历史
        
        Yields:
            回答文本片段
        """
        if not self.llm:
            raise ValueError("未配置LLM")
        
        # 检索相关文档
        nodes = self.retrieve(query, top_k)
        
        if not nodes:
            yield "抱歉，没有找到相关的信息。"
            return
        
        # 构建上下文
        context = self._build_context(nodes)
        
        # 构建Prompt
        prompt = self._build_prompt(query, context, include_history)
        
        # 流式生成
        full_response = ""
        for chunk in self._stream_generate(prompt):
            full_response += chunk
            yield chunk
        
        # 保存对话历史
        self.conversation_history.add_message("user", query)
        self.conversation_history.add_message("assistant", full_response)
    
    async def astream_query(
        self,
        query: str,
        top_k: Optional[int] = None,
        include_history: bool = True,
        **kwargs
    ) -> AsyncGenerator[str, None]:
        """
        异步流式查询
        
        Args:
            query: 查询文本
            top_k: 检索结果数量
            include_history: 是否包含对话历史
        
        Yields:
            回答文本片段
        """
        if not self.llm:
            raise ValueError("未配置LLM")
        
        # 异步检索
        nodes = await asyncio.to_thread(self.retrieve, query, top_k)
        
        if not nodes:
            yield "抱歉，没有找到相关的信息。"
            return
        
        # 构建上下文
        context = self._build_context(nodes)
        
        # 构建Prompt
        prompt = self._build_prompt(query, context, include_history)
        
        # 异步流式生成
        full_response = ""
        if hasattr(self.llm, 'astream_complete'):
            async for chunk in await self.llm.astream_complete(prompt):
                full_response += chunk.delta
                yield chunk.delta
        else:
            # 降级为同步流式
            for chunk in self._stream_generate(prompt):
                full_response += chunk
                yield chunk
        
        # 保存对话历史
        self.conversation_history.add_message("user", query)
        self.conversation_history.add_message("assistant", full_response)
    
    def _stream_generate(self, prompt: str):
        """流式生成文本"""
        if hasattr(self.llm, 'stream_complete'):
            for chunk in self.llm.stream_complete(prompt):
                yield chunk.delta
        else:
            # 降级为同步生成
            response = self.llm.complete(prompt)
            yield response.text
    
    def clear_history(self):
        """清空对话历史"""
        self.conversation_history.clear()
        logger.info("对话历史已清空")
    
    def clear_cache(self):
        """清空缓存"""
        self._query_cache.clear()
        self._embedding_cache.clear()
        logger.info("缓存已清空")
    
    def update_config(self, config: RAGEngineConfig):
        """更新配置"""
        self.config = config
        self.conversation_history.max_length = config.max_history_length
        self._init_prompts()
        logger.info(f"配置已更新: {config}")
    
    def get_stats(self) -> Dict[str, Any]:
        """获取引擎统计信息"""
        return {
            "documents_count": len(self.documents),
            "history_length": len(self.conversation_history.messages),
            "cache_size": len(self._query_cache),
            "config": {
                "retrieval_mode": self.config.retrieval_mode.value,
                "top_k": self.config.top_k,
                "streaming": self.config.streaming,
                "max_history_length": self.config.max_history_length
            }
        }
    
    def export_history(self, filepath: str):
        """导出对话历史"""
        history_data = {
            "messages": self.conversation_history.get_messages(),
            "export_time": time.time()
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(history_data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"对话历史已导出到: {filepath}")
    
    def import_history(self, filepath: str):
        """导入对话历史"""
        with open(filepath, 'r', encoding='utf-8') as f:
            history_data = json.load(f)
        
        self.conversation_history.clear()
        for msg in history_data.get("messages", []):
            self.conversation_history.add_message(
                msg["role"],
                msg["content"]
            )
        
        logger.info(f"对话历史已从 {filepath} 导入")


def create_rag_engine(
    llm: LLM,
    embed_model: BaseEmbedding,
    config: Optional[RAGEngineConfig] = None,
    documents: Optional[List[Document]] = None,
    **kwargs
) -> RAGEngine:
    """
    创建RAG引擎的便捷函数
    
    Args:
        llm: 大语言模型
        embed_model: 嵌入模型
        config: 引擎配置
        documents: 初始文档列表
    
    Returns:
        RAGEngine实例
    """
    engine = RAGEngine(
        llm=llm,
        embed_model=embed_model,
        config=config,
        **kwargs
    )
    
    if documents:
        engine.load_documents(documents)
        engine.build_index()
    
    return engine