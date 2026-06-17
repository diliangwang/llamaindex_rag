"""
向量存储工厂模块
支持多种向量数据库的创建、配置和管理
"""

import os
from typing import Optional, Dict, Any, List
import logging
from pathlib import Path

from llama_index.core.vector_stores.types import VectorStore
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.vector_stores.milvus import MilvusVectorStore

logger = logging.getLogger(__name__)


class VectorStoreFactory:
    """
    向量存储工厂类
    支持多种向量数据库的创建、配置和管理
    """
    
    # 支持的向量存储类型
    STORE_TYPES = {
        'chroma': 'ChromaDB - 本地轻量级向量数据库',
        'milvus': 'Milvus - 高性能分布式向量数据库',
    }
    
    def __init__(self):
        """初始化向量存储工厂"""
        self._instances: Dict[str, VectorStore] = {}
        
    def create_vector_store(self,
                           store_type: str = 'chroma',
                           collection_name: str = 'default_collection',
                           persist_dir: Optional[str] = None,
                           **kwargs) -> VectorStore:
        """
        创建向量存储
        
        Args:
            store_type: 向量存储类型 ('chroma', 'milvus')
            collection_name: 集合名称
            persist_dir: 持久化目录
            **kwargs: 其他参数
            
        Returns:
            向量存储实例
        """
        logger.info(f"创建向量存储: type={store_type}, collection={collection_name}")
        
        # 生成实例键
        instance_key = f"{store_type}_{collection_name}"
        
        # 检查是否已有实例
        if instance_key in self._instances:
            logger.info(f"返回已存在的向量存储实例: {instance_key}")
            return self._instances[instance_key]
        
        # 根据类型创建向量存储
        if store_type == 'chroma':
            vector_store = self._create_chroma_store(
                collection_name=collection_name,
                persist_dir=persist_dir,
                **kwargs
            )
        elif store_type == 'milvus':
            vector_store = self._create_milvus_store(
                collection_name=collection_name,
                **kwargs
            )
        else:
            raise ValueError(f"不支持的向量存储类型: {store_type}")
        
        # 缓存实例
        self._instances[instance_key] = vector_store
        
        logger.info(f"成功创建向量存储: {vector_store.__class__.__name__}")
        return vector_store
    
    def _create_chroma_store(self,
                            collection_name: str = 'default_collection',
                            persist_dir: Optional[str] = None,
                            **kwargs) -> ChromaVectorStore:
        """
        创建ChromaDB向量存储
        
        Args:
            collection_name: 集合名称
            persist_dir: 持久化目录
            **kwargs: 其他参数
            
        Returns:
            ChromaVectorStore实例
        """
        try:
            import chromadb
        except ImportError:
            raise ImportError(
                "未安装chromadb，请运行: pip install chromadb"
            )
        
        # 设置持久化目录
        if persist_dir is None:
            persist_dir = os.path.join(os.getcwd(), 'chroma_db')
        
        # 确保目录存在
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        
        logger.info(f"初始化ChromaDB: persist_dir={persist_dir}, collection={collection_name}")
        
        # 创建Chroma客户端
        client_kwargs = kwargs.get('client_kwargs', {})
        
        # 检查是否使用持久化
        if kwargs.get('ephemeral', False):
            # 临时模式（不持久化）
            client = chromadb.EphemeralClient()
        else:
            # 持久化模式
            client = chromadb.PersistentClient(path=persist_dir, **client_kwargs)
        
        # 获取或创建集合
        collection_metadata = kwargs.get('collection_metadata', None)
        collection = client.get_or_create_collection(
            name=collection_name,
            metadata=collection_metadata
        )
        
        # 创建向量存储
        vector_store = ChromaVectorStore(
            chroma_collection=collection,
            collection_name=collection_name,
        )
        
        logger.info(f"ChromaDB初始化完成: {collection_name}")
        return vector_store
    
    def _create_milvus_store(self,
                            collection_name: str = 'default_collection',
                            host: str = 'localhost',
                            port: int = 19530,
                            user: str = '',
                            password: str = '',
                            **kwargs) -> MilvusVectorStore:
        """
        创建Milvus向量存储
        
        Args:
            collection_name: 集合名称
            host: Milvus服务器地址
            port: Milvus服务器端口
            user: 用户名
            password: 密码
            **kwargs: 其他参数
            
        Returns:
            MilvusVectorStore实例
        """
        try:
            from pymilvus import connections, utility
        except ImportError:
            raise ImportError(
                "未安装pymilvus，请运行: pip install pymilvus"
            )
        
        logger.info(f"初始化Milvus: host={host}, port={port}, collection={collection_name}")
        
        # 连接参数
        connect_kwargs = {
            'alias': kwargs.get('alias', 'default'),
            'host': host,
            'port': port,
        }
        
        if user:
            connect_kwargs['user'] = user
        if password:
            connect_kwargs['password'] = password
        
        # 连接到Milvus
        try:
            connections.connect(**connect_kwargs)
            logger.info("成功连接到Milvus服务器")
        except Exception as e:
            logger.error(f"连接Milvus失败: {str(e)}")
            raise
        
        # 创建向量存储
        vector_store = MilvusVectorStore(
            uri=f"tcp://{host}:{port}",
            collection_name=collection_name,
            dim=kwargs.get('dim', 1536),  # 向量维度
            embedding_field=kwargs.get('embedding_field', 'embedding'),
            doc_id_field=kwargs.get('doc_id_field', 'doc_id'),
            text_field=kwargs.get('text_field', 'text'),
            metadata_field=kwargs.get('metadata_field', 'metadata'),
            overwrite=kwargs.get('overwrite', False),
        )
        
        logger.info(f"Milvus初始化完成: {collection_name}")
        return vector_store
    
    def get_or_create_collection(self,
                                store_type: str,
                                collection_name: str,
                                **kwargs) -> VectorStore:
        """
        获取或创建向量存储集合
        
        Args:
            store_type: 向量存储类型
            collection_name: 集合名称
            **kwargs: 其他参数
            
        Returns:
            向量存储实例
        """
        return self.create_vector_store(
            store_type=store_type,
            collection_name=collection_name,
            **kwargs
        )
    
    def delete_collection(self,
                         store_type: str,
                         collection_name: str,
                         **kwargs) -> bool:
        """
        删除向量存储集合
        
        Args:
            store_type: 向量存储类型
            collection_name: 集合名称
            **kwargs: 其他参数
            
        Returns:
            是否删除成功
        """
        logger.info(f"删除向量存储集合: type={store_type}, collection={collection_name}")
        
        try:
            if store_type == 'chroma':
                return self._delete_chroma_collection(collection_name, **kwargs)
            elif store_type == 'milvus':
                return self._delete_milvus_collection(collection_name, **kwargs)
            else:
                raise ValueError(f"不支持的向量存储类型: {store_type}")
        except Exception as e:
            logger.error(f"删除集合失败: {str(e)}")
            return False
    
    def _delete_chroma_collection(self, collection_name: str, **kwargs) -> bool:
        """删除ChromaDB集合"""
        try:
            import chromadb
            
            persist_dir = kwargs.get('persist_dir', os.path.join(os.getcwd(), 'chroma_db'))
            
            if kwargs.get('ephemeral', False):
                client = chromadb.EphemeralClient()
            else:
                client = chromadb.PersistentClient(path=persist_dir)
            
            client.delete_collection(collection_name)
            
            # 从缓存中移除
            instance_key = f"chroma_{collection_name}"
            if instance_key in self._instances:
                del self._instances[instance_key]
            
            logger.info(f"成功删除ChromaDB集合: {collection_name}")
            return True
        except Exception as e:
            logger.error(f"删除ChromaDB集合失败: {str(e)}")
            return False
    
    def _delete_milvus_collection(self, collection_name: str, **kwargs) -> bool:
        """删除Milvus集合"""
        try:
            from pymilvus import connections, utility
            
            host = kwargs.get('host', 'localhost')
            port = kwargs.get('port', 19530)
            
            connections.connect(
                alias='default',
                host=host,
                port=port
            )
            
            if utility.has_collection(collection_name):
                utility.drop_collection(collection_name)
            
            # 从缓存中移除
            instance_key = f"milvus_{collection_name}"
            if instance_key in self._instances:
                del self._instances[instance_key]
            
            logger.info(f"成功删除Milvus集合: {collection_name}")
            return True
        except Exception as e:
            logger.error(f"删除Milvus集合失败: {str(e)}")
            return False
    
    def list_collections(self, store_type: str, **kwargs) -> List[str]:
        """
        列出所有集合
        
        Args:
            store_type: 向量存储类型
            **kwargs: 其他参数
            
        Returns:
            集合名称列表
        """
        if store_type == 'chroma':
            return self._list_chroma_collections(**kwargs)
        elif store_type == 'milvus':
            return self._list_milvus_collections(**kwargs)
        else:
            raise ValueError(f"不支持的向量存储类型: {store_type}")
    
    def _list_chroma_collections(self, **kwargs) -> List[str]:
        """列出ChromaDB集合"""
        try:
            import chromadb
            
            persist_dir = kwargs.get('persist_dir', os.path.join(os.getcwd(), 'chroma_db'))
            
            if kwargs.get('ephemeral', False):
                client = chromadb.EphemeralClient()
            else:
                client = chromadb.PersistentClient(path=persist_dir)
            
            collections = client.list_collections()
            return [col.name for col in collections]
        except Exception as e:
            logger.error(f"列出ChromaDB集合失败: {str(e)}")
            return []
    
    def _list_milvus_collections(self, **kwargs) -> List[str]:
        """列出Milvus集合"""
        try:
            from pymilvus import connections, utility
            
            host = kwargs.get('host', 'localhost')
            port = kwargs.get('port', 19530)
            
            connections.connect(
                alias='default',
                host=host,
                port=port
            )
            
            return utility.list_collections()
        except Exception as e:
            logger.error(f"列出Milvus集合失败: {str(e)}")
            return []
    
    def get_supported_types(self) -> Dict[str, str]:
        """获取支持的向量存储类型"""
        return self.STORE_TYPES.copy()
    
    def clear_cache(self):
        """清空缓存的实例"""
        self._instances.clear()
        logger.info("已清空向量存储缓存")


# 全局工厂实例
_global_factory: Optional[VectorStoreFactory] = None


def get_vector_store_factory() -> VectorStoreFactory:
    """
    获取全局向量存储工厂实例
    
    Returns:
        VectorStoreFactory实例
    """
    global _global_factory
    if _global_factory is None:
        _global_factory = VectorStoreFactory()
    return _global_factory


def create_vector_store(store_type: str = 'chroma',
                       collection_name: str = 'default_collection',
                       **kwargs) -> VectorStore:
    """
    创建向量存储的便捷函数
    
    Args:
        store_type: 向量存储类型
        collection_name: 集合名称
        **kwargs: 其他参数
        
    Returns:
        向量存储实例
    """
    factory = get_vector_store_factory()
    return factory.create_vector_store(
        store_type=store_type,
        collection_name=collection_name,
        **kwargs
    )


def create_chroma_store(collection_name: str = 'default_collection',
                       persist_dir: Optional[str] = None,
                       **kwargs) -> ChromaVectorStore:
    """
    创建ChromaDB向量存储的便捷函数
    
    Args:
        collection_name: 集合名称
        persist_dir: 持久化目录
        **kwargs: 其他参数
        
    Returns:
        ChromaVectorStore实例
    """
    return create_vector_store(
        store_type='chroma',
        collection_name=collection_name,
        persist_dir=persist_dir,
        **kwargs
    )


def create_milvus_store(collection_name: str = 'default_collection',
                       host: str = 'localhost',
                       port: int = 19530,
                       **kwargs) -> MilvusVectorStore:
    """
    创建Milvus向量存储的便捷函数
    
    Args:
        collection_name: 集合名称
        host: Milvus服务器地址
        port: Milvus服务器端口
        **kwargs: 其他参数
        
    Returns:
        MilvusVectorStore实例
    """
    return create_vector_store(
        store_type='milvus',
        collection_name=collection_name,
        host=host,
        port=port,
        **kwargs
    )