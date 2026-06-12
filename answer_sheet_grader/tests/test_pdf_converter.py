"""PDF 转换模块测试。"""

import os
import sys
import pytest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.pdf_converter import PDFConverter
from utils.file_utils import ensure_dir


class TestPDFConverter:
    """PDFConverter 单元测试。"""

    def test_init_default_params(self):
        """测试默认初始化参数。"""
        converter = PDFConverter()
        assert converter.dpi == 200
        assert converter.output_format == "png"

    def test_init_custom_params(self):
        """测试自定义参数。"""
        converter = PDFConverter(dpi=300, output_format="jpg")
        assert converter.dpi == 300
        assert converter.output_format == "jpg"

    def test_convert_image_passthrough(self, tmp_path):
        """测试图片文件直接返回原路径。"""
        converter = PDFConverter()
        # 创建一个假图片
        import numpy as np
        import cv2
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img_path = str(tmp_path / "test.png")
        cv2.imwrite(img_path, img)

        output_dir = str(tmp_path / "output")
        results = converter.convert(img_path, output_dir)
        assert len(results) == 1
        assert results[0] == img_path

    def test_convert_nonexistent_file(self, tmp_path):
        """测试不存在的文件应抛出异常。"""
        converter = PDFConverter()
        fake_path = str(tmp_path / "nonexistent.pdf")
        with pytest.raises(FileNotFoundError):
            converter.convert(fake_path, str(tmp_path / "output"))

    def test_convert_unsupported_format(self, tmp_path):
        """测试不支持的格式。"""
        converter = PDFConverter()
        txt_path = tmp_path / "test.txt"
        txt_path.write_text("hello")
        with pytest.raises(ValueError):
            converter.convert(str(txt_path), str(tmp_path / "output"))
