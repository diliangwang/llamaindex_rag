"""
文档加载器模块
支持多种文档格式的加载、批量处理和元数据提取
"""

import os
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
import logging
from datetime import datetime

from llama_index.core import Document, SimpleDirectoryReader
from llama_index.readers.file import (
    PyMuPDFReader,
    DocxReader,
    HTMLReader,
    MarkdownReader,
)

logger = logging.getLogger(__name__)


class DocumentLoader:
    """
    文档加载器类
    支持多种文档格式的加载、批量处理和元数据提取
    """
    
    # 支持的文档格式
    SUPPORTED_FORMATS = {
        '.pdf': 'PDF文档',
        '.txt': '文本文件',
        '.md': 'Markdown文档',
        '.docx': 'Word文档',
        '.html': 'HTML文档',
        '.htm': 'HTML文档',
    }
    
    def __init__(self, 
                 encoding: str = 'utf-8',
                 extract_metadata: bool = True,
                 show_progress: bool = True):
        """
        初始化文档加载器
        
        Args:
            encoding: 文件编码
            extract_metadata: 是否提取元数据
            show_progress: 是否显示进度
        """
        self.encoding = encoding
        self.extract_metadata = extract_metadata
        self.show_progress = show_progress
        
    def load_document(self, file_path: Union[str, Path]) -> List[Document]:
        """
        加载单个文档
        
        Args:
            file_path: 文档路径
            
        Returns:
            文档对象列表
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")
            
        suffix = file_path.suffix.lower()
        
        if suffix not in self.SUPPORTED_FORMATS:
            raise ValueError(f"不支持的文件格式: {suffix}")
        
        logger.info(f"正在加载文档: {file_path}")
        
        try:
            # 根据文件类型选择加载器
            if suffix == '.pdf':
                documents = self._load_pdf(file_path)
            elif suffix == '.docx':
                documents = self._load_docx(file_path)
            elif suffix in ['.html', '.htm']:
                documents = self._load_html(file_path)
            elif suffix == '.md':
                documents = self._load_markdown(file_path)
            else:  # .txt
                documents = self._load_text(file_path)
            
            # 添加元数据
            if self.extract_metadata:
                documents = self._add_metadata(documents, file_path)
                
            logger.info(f"成功加载文档: {file_path}, 共 {len(documents)} 个片段")
            return documents
            
        except Exception as e:
            logger.error(f"加载文档失败 {file_path}: {str(e)}")
            raise
    
    def load_directory(self, 
                      directory: Union[str, Path],
                      recursive: bool = True,
                      file_extensions: Optional[List[str]] = None) -> List[Document]:
        """
        批量加载目录中的文档
        
        Args:
            directory: 目录路径
            recursive: 是否递归加载子目录
            file_extensions: 指定文件扩展名列表，None表示加载所有支持的格式
            
        Returns:
            文档对象列表
        """
        directory = Path(directory)
        
        if not directory.exists():
            raise FileNotFoundError(f"目录不存在: {directory}")
            
        if not directory.is_dir():
            raise ValueError(f"路径不是目录: {directory}")
        
        # 确定要加载的文件扩展名
        if file_extensions is None:
            file_extensions = list(self.SUPPORTED_FORMATS.keys())
        else:
            file_extensions = [ext if ext.startswith('.') else f'.{ext}' 
                             for ext in file_extensions]
        
        logger.info(f"开始加载目录: {directory}, 递归: {recursive}")
        
        # 使用SimpleDirectoryReader进行批量加载
        reader = SimpleDirectoryReader(
            input_dir=str(directory),
            recursive=recursive,
            required_exts=file_extensions,
            encoding=self.encoding,
            exclude_hidden=True,
            raise_on_error=False,
        )
        
        documents = reader.load_data(show_progress=self.show_progress)
        
        # 为每个文档添加额外元数据
        if self.extract_metadata:
            for doc in documents:
                if 'file_path' in doc.metadata:
                    file_path = Path(doc.metadata['file_path'])
                    doc.metadata.update(self._extract_file_metadata(file_path))
        
        logger.info(f"成功加载目录: {directory}, 共 {len(documents)} 个文档")
        return documents
    
    def load_files(self, 
                   file_paths: List[Union[str, Path]],
                   show_progress: Optional[bool] = None) -> List[Document]:
        """
        批量加载多个文件
        
        Args:
            file_paths: 文件路径列表
            show_progress: 是否显示进度
            
        Returns:
            文档对象列表
        """
        if show_progress is None:
            show_progress = self.show_progress
            
        all_documents = []
        failed_files = []
        
        for file_path in file_paths:
            try:
                documents = self.load_document(file_path)
                all_documents.extend(documents)
            except Exception as e:
                failed_files.append((str(file_path), str(e)))
                logger.warning(f"跳过文件 {file_path}: {str(e)}")
        
        if failed_files:
            logger.warning(f"加载失败的文件数: {len(failed_files)}")
            for file_path, error in failed_files:
                logger.warning(f"  - {file_path}: {error}")
        
        logger.info(f"批量加载完成，成功: {len(all_documents)} 个文档, 失败: {len(failed_files)} 个文件")
        return all_documents
    
    def _load_pdf(self, file_path: Path) -> List[Document]:
        """加载PDF文档"""
        reader = PyMuPDFReader()
        documents = reader.load_data(file=str(file_path))
        return documents
    
    def _load_docx(self, file_path: Path) -> List[Document]:
        """加载Word文档"""
        reader = DocxReader()
        documents = reader.load_data(file=str(file_path))
        return documents
    
    def _load_html(self, file_path: Path) -> List[Document]:
        """加载HTML文档"""
        reader = HTMLReader()
        documents = reader.load_data(file=str(file_path))
        return documents
    
    def _load_markdown(self, file_path: Path) -> List[Document]:
        """加载Markdown文档"""
        reader = MarkdownReader()
        documents = reader.load_data(file=str(file_path))
        return documents
    
    def _load_text(self, file_path: Path) -> List[Document]:
        """加载纯文本文档"""
        with open(file_path, 'r', encoding=self.encoding) as f:
            content = f.read()
        
        document = Document(text=content)
        return [document]
    
    def _add_metadata(self, documents: List[Document], file_path: Path) -> List[Document]:
        """为文档添加元数据"""
        file_metadata = self._extract_file_metadata(file_path)
        
        for doc in documents:
            # 保留原有元数据，添加新的元数据
            doc.metadata.update(file_metadata)
            
        return documents
    
    def _extract_file_metadata(self, file_path: Path) -> Dict[str, Any]:
        """提取文件元数据"""
        try:
            stat = file_path.stat()
            
            metadata = {
                'file_name': file_path.name,
                'file_path': str(file_path.absolute()),
                'file_type': file_path.suffix.lower(),
                'file_size': stat.st_size,
                'created_time': datetime.fromtimestamp(stat.st_ctime).isoformat(),
                'modified_time': datetime.fromtimestamp(stat.st_mtime).isoformat(),
                'directory': str(file_path.parent),
            }
            
            return metadata
        except Exception as e:
            logger.warning(f"提取元数据失败 {file_path}: {str(e)}")
            return {
                'file_name': file_path.name,
                'file_path': str(file_path.absolute()),
            }
    
    def get_supported_formats(self) -> Dict[str, str]:
        """获取支持的文档格式"""
        return self.SUPPORTED_FORMATS.copy()
    
    def scan_directory(self, 
                      directory: Union[str, Path],
                      recursive: bool = True) -> Dict[str, List[str]]:
        """
        扫描目录，统计支持的文件
        
        Args:
            directory: 目录路径
            recursive: 是否递归扫描
            
        Returns:
            按文件类型分组的文件列表
        """
        directory = Path(directory)
        
        if not directory.exists():
            raise FileNotFoundError(f"目录不存在: {directory}")
        
        files_by_type = {ext: [] for ext in self.SUPPORTED_FORMATS.keys()}
        
        if recursive:
            pattern = '**/*'
        else:
            pattern = '*'
        
        for file_path in directory.glob(pattern):
            if file_path.is_file():
                suffix = file_path.suffix.lower()
                if suffix in self.SUPPORTED_FORMATS:
                    files_by_type[suffix].append(str(file_path))
        
        # 统计信息
        total_files = sum(len(files) for files in files_by_type.values())
        logger.info(f"扫描完成: {directory}, 共找到 {total_files} 个支持的文件")
        
        for ext, files in files_by_type.items():
            if files:
                logger.info(f"  {ext} ({self.SUPPORTED_FORMATS[ext]}): {len(files)} 个文件")
        
        return files_by_type


def create_document_loader(encoding: str = 'utf-8',
                          extract_metadata: bool = True,
                          show_progress: bool = True) -> DocumentLoader:
    """
    创建文档加载器的便捷函数
    
    Args:
        encoding: 文件编码
        extract_metadata: 是否提取元数据
        show_progress: 是否显示进度
        
    Returns:
        DocumentLoader实例
    """
    return DocumentLoader(
        encoding=encoding,
        extract_metadata=extract_metadata,
        show_progress=show_progress
    )