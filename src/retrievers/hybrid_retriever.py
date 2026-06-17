"""
混合检索器模块
支持向量检索、关键词检索、混合检索和重排序
"""

from typing import List, Dict, Any, Optional, Callable
from enum import Enum
import asyncio
from dataclasses import dataclass
import numpy as np
from rank_bm25 import BM25Okapi
from llama_index.core import VectorStoreIndex, Document
from llama_index.core.schema import NodeWithScore, QueryBundle
from llama_index.core.retrievers import BaseRetriever, VectorIndexRetriever
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.callbacks import CallbackManager
import logging

logger = logging.getLogger(__name__)


class RetrievalMode(str, Enum):
    """检索模式枚举"""
    VECTOR = "vector"  # 向量检索
    KEYWORD = "keyword"  # 关键词检索（BM25）
    HYBRID = "hybrid"  # 混合检索
    HYBRID_RERANK = "hybrid_rerank"  # 混合检索+重排序


@dataclass
class RetrieverConfig:
    """检索器配置"""
    # 向量检索参数
    vector_top_k: int = 10
    vector_similarity_threshold: float = 0.0
    
    # 关键词检索参数
    keyword_top_k: int = 10
    
    # 混合检索参数
    hybrid_alpha: float = 0.5  # 向量检索权重 (0-1), 关键词权重为 1-alpha
    hybrid_top_k: int = 10
    
    # 重排序参数
    rerank_top_n: int = 5
    rerank_model: Optional[str] = None
    
    # 并发控制
    max_concurrent_queries: int = 5
    
    # 缓存配置
    enable_cache: bool = True
    cache_ttl: int = 3600  # 缓存过期时间（秒）


class BM25Retriever(BaseRetriever):
    """BM25关键词检索器"""
    
    def __init__(
        self,
        nodes: List[Document],
        top_k: int = 10,
        callback_manager: Optional[CallbackManager] = None,
        **kwargs
    ):
        super().__init__(callback_manager=callback_manager, **kwargs)
        self.nodes = nodes
        self.top_k = top_k
        
        # 预处理文档文本
        self.corpus = [node.get_content() for node in nodes]
        
        # 简单的分词（可以替换为更复杂的分词器）
        self.tokenized_corpus = [self._tokenize(doc) for doc in self.corpus]
        
        # 初始化BM25
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        
        logger.info(f"BM25检索器初始化完成，文档数量: {len(nodes)}")
    
    def _tokenize(self, text: str) -> List[str]:
        """简单的分词函数"""
        # 移除标点符号，转换为小写，按空格分词
        import re
        text = re.sub(r'[^\w\s]', ' ', text.lower())
        return text.split()
    
    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        """执行BM25检索"""
        query_str = query_bundle.query_str
        tokenized_query = self._tokenize(query_str)
        
        # 获取BM25分数
        scores = self.bm25.get_scores(tokenized_query)
        
        # 获取top_k个结果
        top_indices = np.argsort(scores)[::-1][:self.top_k]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # 只返回有分数的结果
                node_with_score = NodeWithScore(
                    node=self.nodes[idx],
                    score=float(scores[idx])
                )
                results.append(node_with_score)
        
        logger.debug(f"BM25检索完成，查询: {query_str}, 返回结果数: {len(results)}")
        return results


class HybridRetriever(BaseRetriever):
    """
    混合检索器
    结合向量检索和关键词检索，支持重排序
    """
    
    def __init__(
        self,
        vector_retriever: VectorIndexRetriever,
        bm25_retriever: BM25Retriever,
        config: Optional[RetrieverConfig] = None,
        reranker: Optional[BaseNodePostprocessor] = None,
        callback_manager: Optional[CallbackManager] = None,
        **kwargs
    ):
        super().__init__(callback_manager=callback_manager, **kwargs)
        self.vector_retriever = vector_retriever
        self.bm25_retriever = bm25_retriever
        self.config = config or RetrieverConfig()
        self.reranker = reranker
        
        # 缓存
        self._cache: Dict[str, List[NodeWithScore]] = {}
        
        logger.info(f"混合检索器初始化完成，配置: {self.config}")
    
    def _get_cache_key(self, query: str, mode: RetrievalMode) -> str:
        """生成缓存键"""
        return f"{mode.value}:{query}"
    
    def _retrieve_from_cache(self, cache_key: str) -> Optional[List[NodeWithScore]]:
        """从缓存获取结果"""
        if not self.config.enable_cache:
            return None
        
        import time
        cached = self._cache.get(cache_key)
        if cached:
            cached_time, results = cached
            if time.time() - cached_time < self.config.cache_ttl:
                logger.debug(f"缓存命中: {cache_key}")
                return results
            else:
                # 缓存过期，删除
                del self._cache[cache_key]
        
        return None
    
    def _save_to_cache(self, cache_key: str, results: List[NodeWithScore]):
        """保存结果到缓存"""
        if self.config.enable_cache:
            import time
            self._cache[cache_key] = (time.time(), results)
            logger.debug(f"结果已缓存: {cache_key}")
    
    def _normalize_scores(self, nodes: List[NodeWithScore]) -> List[NodeWithScore]:
        """归一化分数到0-1范围"""
        if not nodes:
            return nodes
        
        scores = [n.score for n in nodes]
        min_score = min(scores)
        max_score = max(scores)
        
        if max_score == min_score:
            # 所有分数相同
            return [NodeWithScore(node=n.node, score=1.0) for n in nodes]
        
        # Min-Max归一化
        normalized = []
        for n in nodes:
            normalized_score = (n.score - min_score) / (max_score - min_score)
            normalized.append(NodeWithScore(node=n.node, score=normalized_score))
        
        return normalized
    
    def _merge_results(
        self,
        vector_results: List[NodeWithScore],
        keyword_results: List[NodeWithScore],
        alpha: float = 0.5
    ) -> List[NodeWithScore]:
        """
        合并向量和关键词检索结果
        alpha: 向量检索权重 (0-1)
        """
        # 归一化分数
        vector_results = self._normalize_scores(vector_results)
        keyword_results = self._normalize_scores(keyword_results)
        
        # 使用字典合并结果，key为node_id
        merged_dict: Dict[str, NodeWithScore] = {}
        
        # 添加向量检索结果
        for n in vector_results:
            node_id = n.node.node_id
            merged_dict[node_id] = NodeWithScore(
                node=n.node,
                score=n.score * alpha
            )
        
        # 添加/更新关键词检索结果
        for n in keyword_results:
            node_id = n.node.node_id
            if node_id in merged_dict:
                # 合并分数
                merged_dict[node_id] = NodeWithScore(
                    node=n.node,
                    score=merged_dict[node_id].score + n.score * (1 - alpha)
                )
            else:
                merged_dict[node_id] = NodeWithScore(
                    node=n.node,
                    score=n.score * (1 - alpha)
                )
        
        # 按分数排序
        merged_results = sorted(
            merged_dict.values(),
            key=lambda x: x.score,
            reverse=True
        )
        
        return merged_results
    
    def _rerank_results(
        self,
        query: str,
        nodes: List[NodeWithScore]
    ) -> List[NodeWithScore]:
        """使用重排序模型对结果进行重排序"""
        if not self.reranker or not nodes:
            return nodes
        
        try:
            # 使用重排序器
            query_bundle = QueryBundle(query_str=query)
            reranked = self.reranker.postprocess_nodes(
                nodes,
                query_bundle
            )
            
            # 限制返回数量
            return reranked[:self.config.rerank_top_n]
        except Exception as e:
            logger.error(f"重排序失败: {e}")
            return nodes[:self.config.rerank_top_n]
    
    async def _aretrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        """异步检索"""
        return self._retrieve(query_bundle)
    
    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        """
        执行检索
        根据配置的检索模式进行检索
        """
        query_str = query_bundle.query_str
        
        # 检查缓存
        cache_key = self._get_cache_key(query_str, RetrievalMode.HYBRID)
        cached = self._retrieve_from_cache(cache_key)
        if cached:
            return cached
        
        # 根据模式执行检索
        vector_results = []
        keyword_results = []
        
        # 向量检索
        if self.config.vector_top_k > 0:
            try:
                vector_results = self.vector_retriever.retrieve(query_bundle)
                logger.debug(f"向量检索返回 {len(vector_results)} 个结果")
            except Exception as e:
                logger.error(f"向量检索失败: {e}")
        
        # 关键词检索
        if self.config.keyword_top_k > 0:
            try:
                keyword_results = self.bm25_retriever.retrieve(query_bundle)
                logger.debug(f"关键词检索返回 {len(keyword_results)} 个结果")
            except Exception as e:
                logger.error(f"关键词检索失败: {e}")
        
        # 合并结果
        merged_results = self._merge_results(
            vector_results,
            keyword_results,
            self.config.hybrid_alpha
        )
        
        # 限制结果数量
        merged_results = merged_results[:self.config.hybrid_top_k]
        
        # 重排序
        if self.reranker:
            merged_results = self._rerank_results(query_str, merged_results)
        
        # 缓存结果
        self._save_to_cache(cache_key, merged_results)
        
        logger.info(f"混合检索完成，查询: {query_str}, 返回结果数: {len(merged_results)}")
        return merged_results
    
    def retrieve_vector_only(self, query: str) -> List[NodeWithScore]:
        """仅使用向量检索"""
        query_bundle = QueryBundle(query_str=query)
        cache_key = self._get_cache_key(query, RetrievalMode.VECTOR)
        
        cached = self._retrieve_from_cache(cache_key)
        if cached:
            return cached
        
        results = self.vector_retriever.retrieve(query_bundle)
        results = results[:self.config.vector_top_k]
        
        self._save_to_cache(cache_key, results)
        return results
    
    def retrieve_keyword_only(self, query: str) -> List[NodeWithScore]:
        """仅使用关键词检索"""
        query_bundle = QueryBundle(query_str=query)
        cache_key = self._get_cache_key(query, RetrievalMode.KEYWORD)
        
        cached = self._retrieve_from_cache(cache_key)
        if cached:
            return cached
        
        results = self.bm25_retriever.retrieve(query_bundle)
        results = results[:self.config.keyword_top_k]
        
        self._save_to_cache(cache_key, results)
        return results
    
    def clear_cache(self):
        """清空缓存"""
        self._cache.clear()
        logger.info("缓存已清空")
    
    def update_config(self, config: RetrieverConfig):
        """更新配置"""
        self.config = config
        logger.info(f"配置已更新: {config}")


def create_hybrid_retriever(
    vector_index: VectorStoreIndex,
    nodes: List[Document],
    config: Optional[RetrieverConfig] = None,
    reranker: Optional[BaseNodePostprocessor] = None
) -> HybridRetriever:
    """
    创建混合检索器的便捷函数
    
    Args:
        vector_index: 向量索引
        nodes: 文档节点列表
        config: 检索器配置
        reranker: 重排序器
    
    Returns:
        HybridRetriever实例
    """
    config = config or RetrieverConfig()
    
    # 创建向量检索器
    vector_retriever = VectorStoreIndex(
        vector_index,
        similarity_top_k=config.vector_top_k
    ).as_retriever()
    
    # 创建BM25检索器
    bm25_retriever = BM25Retriever(
        nodes=nodes,
        top_k=config.keyword_top_k
    )
    
    # 创建混合检索器
    hybrid_retriever = HybridRetriever(
        vector_retriever=vector_retriever,
        bm25_retriever=bm25_retriever,
        config=config,
        reranker=reranker
    )
    
    return hybrid_retriever