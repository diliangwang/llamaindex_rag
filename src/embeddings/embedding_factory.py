"""
嵌入模型工厂模块
支持多种嵌入模型的创建、配置和缓存
"""

import os
from typing import Optional, Dict, Any
import logging
from functools import lru_cache

from llama_index.core.embeddings import BaseEmbedding
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

logger = logging.getLogger(__name__)


class EmbeddingFactory:
    """
    嵌入模型工厂类
    支持多种嵌入模型的创建、配置和缓存
    """
    
    # 支持的嵌入模型类型
    EMBEDDING_TYPES = {
        'openai': 'OpenAI嵌入模型',
        'huggingface': 'HuggingFace本地嵌入模型',
        'custom': '自定义嵌入模型',
    }
    
    # 预定义的嵌入模型配置
    PRESET_MODELS = {
        # OpenAI模型
        'openai-text-embedding-ada-002': {
            'type': 'openai',
            'model': 'text-embedding-ada-002',
            'dimensions': 1536,
        },
        'openai-text-embedding-3-small': {
            'type': 'openai',
            'model': 'text-embedding-3-small',
            'dimensions': 1536,
        },
        'openai-text-embedding-3-large': {
            'type': 'openai',
            'model': 'text-embedding-3-large',
            'dimensions': 3072,
        },
        # HuggingFace模型
        'huggingface-bge-small-zh': {
            'type': 'huggingface',
            'model': 'BAAI/bge-small-zh',
            'dimensions': 512,
        },
        'huggingface-bge-base-zh': {
            'type': 'huggingface',
            'model': 'BAAI/bge-base-zh',
            'dimensions': 768,
        },
        'huggingface-bge-large-zh': {
            'type': 'huggingface',
            'model': 'BAAI/bge-large-zh',
            'dimensions': 1024,
        },
        'huggingface-bge-m3': {
            'type': 'huggingface',
            'model': 'BAAI/bge-m3',
            'dimensions': 1024,
        },
        'huggingface-all-MiniLM-L6-v2': {
            'type': 'huggingface',
            'model': 'sentence-transformers/all-MiniLM-L6-v2',
            'dimensions': 384,
        },
    }
    
    def __init__(self, cache_size: int = 10):
        """
        初始化嵌入模型工厂
        
        Args:
            cache_size: 缓存大小
        """
        self.cache_size = cache_size
        self._cache: Dict[str, BaseEmbedding] = {}
        
    def create_embedding(self,
                        embedding_type: str = 'openai',
                        model_name: Optional[str] = None,
                        api_key: Optional[str] = None,
                        api_base: Optional[str] = None,
                        dimensions: Optional[int] = None,
                        **kwargs) -> BaseEmbedding:
        """
        创建嵌入模型
        
        Args:
            embedding_type: 嵌入模型类型 ('openai', 'huggingface', 'custom')
            model_name: 模型名称
            api_key: API密钥（OpenAI需要）
            api_base: API基础URL
            dimensions: 嵌入维度
            **kwargs: 其他参数
            
        Returns:
            嵌入模型实例
        """
        # 生成缓存键
        cache_key = self._generate_cache_key(embedding_type, model_name, **kwargs)
        
        # 检查缓存
        if cache_key in self._cache:
            logger.info(f"从缓存加载嵌入模型: {cache_key}")
            return self._cache[cache_key]
        
        logger.info(f"创建嵌入模型: type={embedding_type}, model={model_name}")
        
        # 根据类型创建嵌入模型
        if embedding_type == 'openai':
            embedding = self._create_openai_embedding(
                model_name=model_name,
                api_key=api_key,
                api_base=api_base,
                dimensions=dimensions,
                **kwargs
            )
        elif embedding_type == 'huggingface':
            embedding = self._create_huggingface_embedding(
                model_name=model_name,
                **kwargs
            )
        elif embedding_type == 'custom':
            embedding = self._create_custom_embedding(**kwargs)
        else:
            raise ValueError(f"不支持的嵌入模型类型: {embedding_type}")
        
        # 缓存模型
        self._cache[cache_key] = embedding
        self._manage_cache()
        
        logger.info(f"成功创建嵌入模型: {embedding.__class__.__name__}")
        return embedding
    
    def create_from_preset(self, preset_name: str, **kwargs) -> BaseEmbedding:
        """
        从预设配置创建嵌入模型
        
        Args:
            preset_name: 预设模型名称
            **kwargs: 覆盖参数
            
        Returns:
            嵌入模型实例
        """
        if preset_name not in self.PRESET_MODELS:
            available = list(self.PRESET_MODELS.keys())
            raise ValueError(f"未知的预设模型: {preset_name}, 可用: {available}")
        
        config = self.PRESET_MODELS[preset_name].copy()
        config.update(kwargs)
        
        return self.create_embedding(**config)
    
    def _create_openai_embedding(self,
                                 model_name: Optional[str] = None,
                                 api_key: Optional[str] = None,
                                 api_base: Optional[str] = None,
                                 dimensions: Optional[int] = None,
                                 **kwargs) -> OpenAIEmbedding:
        """创建OpenAI嵌入模型"""
        # 获取API密钥
        if api_key is None:
            api_key = os.getenv('OPENAI_API_KEY')
            if api_key is None:
                raise ValueError("未提供OpenAI API密钥，请设置OPENAI_API_KEY环境变量或传入api_key参数")
        
        # 默认模型
        if model_name is None:
            model_name = 'text-embedding-3-small'
        
        # 构建参数
        embed_kwargs = {
            'model': model_name,
            'api_key': api_key,
        }
        
        if api_base:
            embed_kwargs['api_base'] = api_base
        
        if dimensions:
            embed_kwargs['dimensions'] = dimensions
        
        # 添加其他参数
        for key in ['embed_batch_size', 'truncate_dim']:
            if key in kwargs:
                embed_kwargs[key] = kwargs[key]
        
        return OpenAIEmbedding(**embed_kwargs)
    
    def _create_huggingface_embedding(self,
                                      model_name: Optional[str] = None,
                                      **kwargs) -> HuggingFaceEmbedding:
        """创建HuggingFace嵌入模型"""
        # 默认模型
        if model_name is None:
            model_name = 'BAAI/bge-base-zh'
        
        # 构建参数
        embed_kwargs = {
            'model_name': model_name,
        }
        
        # 添加其他参数
        for key in ['max_length', 'cache_folder', 'trust_remote_code']:
            if key in kwargs:
                embed_kwargs[key] = kwargs[key]
        
        return HuggingFaceEmbedding(**embed_kwargs)
    
    def _create_custom_embedding(self, **kwargs) -> BaseEmbedding:
        """创建自定义嵌入模型"""
        if 'embedding_model' not in kwargs:
            raise ValueError("自定义嵌入模型需要提供embedding_model参数")
        
        embedding_model = kwargs['embedding_model']
        
        if not isinstance(embedding_model, BaseEmbedding):
            raise ValueError("embedding_model必须是BaseEmbedding的实例")
        
        return embedding_model
    
    def _generate_cache_key(self, embedding_type: str, model_name: Optional[str], **kwargs) -> str:
        """生成缓存键"""
        key_parts = [embedding_type, model_name or 'default']
        
        # 添加关键参数
        for key in sorted(kwargs.keys()):
            if key not in ['api_key', 'embedding_model']:  # 排除敏感信息
                key_parts.append(f"{key}={kwargs[key]}")
        
        return "|".join(key_parts)
    
    def _manage_cache(self):
        """管理缓存大小"""
        if len(self._cache) > self.cache_size:
            # 移除最早的缓存项
            oldest_key = next(iter(self._cache))
            del self._cache[oldest_key]
            logger.debug(f"移除缓存: {oldest_key}")
    
    def clear_cache(self):
        """清空缓存"""
        self._cache.clear()
        logger.info("已清空嵌入模型缓存")
    
    def get_cached_models(self) -> Dict[str, str]:
        """获取已缓存的模型"""
        return {key: str(model) for key, model in self._cache.items()}
    
    def list_preset_models(self) -> Dict[str, Dict[str, Any]]:
        """列出所有预设模型"""
        return self.PRESET_MODELS.copy()
    
    def get_supported_types(self) -> Dict[str, str]:
        """获取支持的嵌入模型类型"""
        return self.EMBEDDING_TYPES.copy()


# 全局工厂实例（带缓存）
_global_factory: Optional[EmbeddingFactory] = None


def get_embedding_factory(cache_size: int = 10) -> EmbeddingFactory:
    """
    获取全局嵌入模型工厂实例
    
    Args:
        cache_size: 缓存大小
        
    Returns:
        EmbeddingFactory实例
    """
    global _global_factory
    if _global_factory is None:
        _global_factory = EmbeddingFactory(cache_size=cache_size)
    return _global_factory


def create_embedding(embedding_type: str = 'openai',
                    model_name: Optional[str] = None,
                    **kwargs) -> BaseEmbedding:
    """
    创建嵌入模型的便捷函数
    
    Args:
        embedding_type: 嵌入模型类型
        model_name: 模型名称
        **kwargs: 其他参数
        
    Returns:
        嵌入模型实例
    """
    factory = get_embedding_factory()
    return factory.create_embedding(
        embedding_type=embedding_type,
        model_name=model_name,
        **kwargs
    )


def create_openai_embedding(model_name: str = 'text-embedding-3-small',
                           api_key: Optional[str] = None,
                           **kwargs) -> OpenAIEmbedding:
    """
    创建OpenAI嵌入模型的便捷函数
    
    Args:
        model_name: 模型名称
        api_key: API密钥
        **kwargs: 其他参数
        
    Returns:
        OpenAIEmbedding实例
    """
    return create_embedding(
        embedding_type='openai',
        model_name=model_name,
        api_key=api_key,
        **kwargs
    )


def create_huggingface_embedding(model_name: str = 'BAAI/bge-base-zh',
                                 **kwargs) -> HuggingFaceEmbedding:
    """
    创建HuggingFace嵌入模型的便捷函数
    
    Args:
        model_name: 模型名称
        **kwargs: 其他参数
        
    Returns:
        HuggingFaceEmbedding实例
    """
    return create_embedding(
        embedding_type='huggingface',
        model_name=model_name,
        **kwargs
    )