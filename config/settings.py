"""
配置管理模块
支持从环境变量和YAML文件读取配置
"""
import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from dotenv import load_dotenv


class Settings:
    """配置管理类"""
    
    def __init__(self, config_file: Optional[str] = None, env_file: Optional[str] = None):
        """
        初始化配置
        
        Args:
            config_file: YAML配置文件路径
            env_file: .env文件路径
        """
        # 加载环境变量（override=True 确保 .env 覆盖 shell 环境变量）
        if env_file:
            load_dotenv(env_file, override=True)
        else:
            # 尝试加载默认.env文件
            env_path = Path(__file__).parent.parent / ".env"
            if env_path.exists():
                load_dotenv(env_path, override=True)
        
        # 加载YAML配置
        self._yaml_config: Dict[str, Any] = {}
        if config_file:
            self._load_yaml_config(config_file)
        else:
            # 尝试加载默认配置文件
            config_path = Path(__file__).parent.parent / "config" / "config.yaml"
            if config_path.exists():
                self._load_yaml_config(str(config_path))
    
    def _load_yaml_config(self, config_file: str) -> None:
        """加载YAML配置文件"""
        try:
            with open(config_file, 'r', encoding='utf-8') as f:
                self._yaml_config = yaml.safe_load(f) or {}
        except Exception as e:
            print(f"Warning: Failed to load config file {config_file}: {e}")
            self._yaml_config = {}
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        获取配置值，优先级：环境变量 > YAML配置 > 默认值
        
        Args:
            key: 配置键名
            default: 默认值
            
        Returns:
            配置值
        """
        # 优先从环境变量获取
        value = os.getenv(key)
        if value is not None:
            return value
        
        # 然后从YAML配置获取
        if key in self._yaml_config:
            return self._yaml_config[key]
        
        # 最后返回默认值
        return default
    
    def get_int(self, key: str, default: int = 0) -> int:
        """获取整数配置值"""
        value = self.get(key, default)
        try:
            return int(value)
        except (TypeError, ValueError):
            return default
    
    def get_float(self, key: str, default: float = 0.0) -> float:
        """获取浮点数配置值"""
        value = self.get(key, default)
        try:
            return float(value)
        except (TypeError, ValueError):
            return default
    
    def get_bool(self, key: str, default: bool = False) -> bool:
        """获取布尔配置值"""
        value = self.get(key, default)
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.lower() in ('true', '1', 'yes', 'on')
        return bool(value)
    
    def get_list(self, key: str, default: Optional[list] = None) -> list:
        """获取列表配置值"""
        value = self.get(key, default or [])
        if isinstance(value, list):
            return value
        if isinstance(value, str):
            return [item.strip() for item in value.split(',')]
        return default or []
    
    @property
    def openai_api_key(self) -> str:
        """OpenAI API密钥"""
        return self.get("OPENAI_API_KEY", "")
    
    @property
    def openai_api_base(self) -> str:
        """OpenAI API基础URL"""
        return self.get("OPENAI_API_BASE", "https://api.openai.com/v1")

    @property
    def openai_base_url(self) -> str:
        """OpenAI API基础URL (别名)"""
        return self.openai_api_base

    @property
    def openai_model_name(self) -> str:
        """OpenAI模型名称"""
        return self.get("OPENAI_MODEL_NAME", "gpt-3.5-turbo")
    
    @property
    def llm_model(self) -> str:
        """LLM模型名称"""
        return self.openai_model_name

    @property
    def temperature(self) -> float:
        """LLM温度参数"""
        return self.get_float("TEMPERATURE", 0.1)

    @property
    def max_tokens(self) -> int:
        """LLM最大输出token数"""
        return self.get_int("MAX_TOKENS", 2048)

    @property
    def embedding_model_name(self) -> str:
        """嵌入模型名称"""
        return self.get("EMBEDDING_MODEL_NAME", "text-embedding-ada-002")

    @property
    def embedding_model(self) -> str:
        """嵌入模型名称 (别名)"""
        return self.embedding_model_name
    
    @property
    def vector_store_type(self) -> str:
        """向量存储类型"""
        return self.get("VECTOR_STORE_TYPE", "chroma")
    
    @property
    def chroma_persist_dir(self) -> str:
        """Chroma持久化目录"""
        return self.get("CHROMA_PERSIST_DIR", "./data/chroma")
    
    @property
    def milvus_host(self) -> str:
        """Milvus主机地址"""
        return self.get("MILVUS_HOST", "localhost")
    
    @property
    def milvus_port(self) -> int:
        """Milvus端口"""
        return self.get_int("MILVUS_PORT", 19530)
    
    @property
    def milvus_collection_name(self) -> str:
        """Milvus集合名称"""
        return self.get("MILVUS_COLLECTION_NAME", "llamaindex_collection")
    
    @property
    def embedding_type(self) -> str:
        """嵌入类型"""
        return self.get("EMBEDDING_TYPE", "openai")
    
    @property
    def huggingface_embedding_model(self) -> str:
        """HuggingFace嵌入模型"""
        return self.get("HUGGINGFACE_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    
    @property
    def chunk_size(self) -> int:
        """文档分块大小"""
        return self.get_int("CHUNK_SIZE", 1024)

    @property
    def persist_dir(self) -> str:
        """索引持久化目录"""
        return self.get("PERSIST_DIR", "./storage")

    @property
    def data_dir(self) -> str:
        """文档数据目录"""
        return self.get("DATA_DIR", "./data")
    
    @property
    def chunk_overlap(self) -> int:
        """文档分块重叠大小"""
        return self.get_int("CHUNK_OVERLAP", 200)
    
    @property
    def debug(self) -> bool:
        """调试模式"""
        return self.get_bool("DEBUG", False)
    
    @property
    def log_level(self) -> str:
        """日志级别"""
        return self.get("LOG_LEVEL", "INFO")
    
    def to_dict(self) -> Dict[str, Any]:
        """将配置转换为字典"""
        return {
            "openai_api_key": "***" if self.openai_api_key else "",
            "openai_api_base": self.openai_api_base,
            "openai_model_name": self.openai_model_name,
            "embedding_model_name": self.embedding_model_name,
            "vector_store_type": self.vector_store_type,
            "chroma_persist_dir": self.chroma_persist_dir,
            "milvus_host": self.milvus_host,
            "milvus_port": self.milvus_port,
            "milvus_collection_name": self.milvus_collection_name,
            "embedding_type": self.embedding_type,
            "huggingface_embedding_model": self.huggingface_embedding_model,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "debug": self.debug,
            "log_level": self.log_level,
        }


# 全局配置实例
settings = Settings()


if __name__ == "__main__":
    # 测试配置加载
    print("Configuration Settings:")
    print("-" * 50)
    for key, value in settings.to_dict().items():
        print(f"{key}: {value}")