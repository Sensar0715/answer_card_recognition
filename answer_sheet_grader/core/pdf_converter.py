"""PDF 转图片模块。

使用 pdf2image 将 PDF 的每一页转为图片。
如果输入本身就是图片，直接返回图片路径。
"""

import os
from pathlib import Path
from typing import List, Optional
from loguru import logger

from utils.file_utils import ensure_dir, is_pdf_file, is_image_file


class PDFConverter:
    """PDF 到图片的转换器。"""

    def __init__(self, dpi: int = 200, output_format: str = "png"):
        """
        Args:
            dpi: 转换分辨率
            output_format: 输出图片格式（png / jpg）
        """
        self.dpi = dpi
        self.output_format = output_format.lower()

    def convert(
        self,
        input_path: str,
        output_dir: str,
        page_prefix: str = "page",
    ) -> List[str]:
        """将 PDF 或图片转为统一的图片路径列表。

        Args:
            input_path: 输入文件路径（PDF 或图片）
            output_dir: 输出目录
            page_prefix: 图片文件名前缀

        Returns:
            图片路径列表

        Raises:
            FileNotFoundError: 输入文件不存在
            RuntimeError: 转换失败
        """
        input_path = str(input_path)
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"输入文件不存在: {input_path}")

        ensure_dir(output_dir)
        logger.info(f"PDFConverter: 开始转换 {input_path}")

        # 如果已经是图片，直接返回
        if is_image_file(input_path):
            logger.info(f"输入为图片文件，直接返回: {input_path}")
            return [input_path]

        # PDF 转图片
        if is_pdf_file(input_path):
            return self._convert_pdf(input_path, output_dir, page_prefix)

        raise ValueError(f"不支持的文件格式: {input_path}")

    def _convert_pdf(
        self,
        pdf_path: str,
        output_dir: str,
        page_prefix: str,
    ) -> List[str]:
        """将 PDF 逐页转为图片。"""
        try:
            from pdf2image import convert_from_path
        except ImportError as e:
            raise ImportError(
                "pdf2image 未安装，请运行: pip install pdf2image\n"
                "同时需要安装 poppler:\n"
                "  - Windows: 下载 poppler 并设置 PATH\n"
                "  - macOS: brew install poppler\n"
                "  - Linux: apt-get install poppler-utils"
            ) from e

        logger.info(f"正在将 PDF 转为图片 (DPI={self.dpi}): {pdf_path}")
        output_paths: List[str] = []

        try:
            images = convert_from_path(
                pdf_path,
                dpi=self.dpi,
                fmt=self.output_format,
            )
        except Exception as e:
            raise RuntimeError(f"PDF 转图片失败: {pdf_path}\n错误: {e}") from e

        for i, img in enumerate(images, start=1):
            output_name = f"{page_prefix}_{i:03d}.{self.output_format}"
            output_path = os.path.join(output_dir, output_name)
            img.save(output_path)
            output_paths.append(output_path)
            logger.debug(f"  第 {i} 页已保存: {output_path}")

        logger.info(f"PDF 转换完成，共 {len(output_paths)} 页")
        return output_paths
