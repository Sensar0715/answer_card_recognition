"""OCR 识别模块测试。"""

import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.ocr_recognizer import OCRRecognizer


# 测试用配置
OCR_CONFIG = {
    "engine": "paddleocr",
    "lang": "ch",
    "use_gpu": False,
    "show_log": False,
    "use_angle_cls": True,
}

FIELDS_CONFIG = {
    "school": {
        "keywords": ["学校", "学院", "中学", "大学"],
        "pattern": "",
    },
    "name": {
        "keywords": ["姓名", "名字"],
        "pattern": r'[一-鿿]{2,4}',
    },
    "student_id": {
        "keywords": ["学号", "考号", "准考证号"],
        "pattern": r'\d{8,20}',
    },
    "class_name": {
        "keywords": ["班级", "班别"],
        "pattern": r'[一-鿿0-9]{1,10}班?',
    },
    "subject": {
        "keywords": ["科目", "学科", "课程"],
        "pattern": r'[一-鿿]{2,10}',
    },
}


class TestOCRRecognizer:
    """OCRRecognizer 单元测试。"""

    def test_init(self):
        """测试初始化（可能因 PaddleOCR 未安装而降级）。"""
        recognizer = OCRRecognizer(OCR_CONFIG, FIELDS_CONFIG)
        assert recognizer.engine_name == "paddleocr"
        assert recognizer.lang == "ch"
        # 即使 PaddleOCR 未安装，也不应崩溃
        assert recognizer is not None

    def test_ocr_with_nonexistent_image(self):
        """测试对不存在的图片进行 OCR。"""
        recognizer = OCRRecognizer(OCR_CONFIG, FIELDS_CONFIG)
        results = recognizer.ocr_image("/nonexistent/path/image.png")
        assert results == []

    def test_ocr_region_with_nonexistent_image(self):
        """测试对不存在图片的区域 OCR。"""
        recognizer = OCRRecognizer(OCR_CONFIG, FIELDS_CONFIG)
        results = recognizer.ocr_region("/nonexistent/path.png", (0, 0, 100, 100))
        assert results == []

    def test_extract_fields_with_empty_ocr(self):
        """测试无 OCR 结果时返回空字段。"""
        recognizer = OCRRecognizer(OCR_CONFIG, FIELDS_CONFIG)
        fields = recognizer._empty_fields()
        assert "school" in fields
        assert "name" in fields
        assert "student_id" in fields
        assert "class_name" in fields
        assert "subject" in fields
        for v in fields.values():
            assert v.value == ""
            assert v.confidence == 0.0

    def test_extract_field_keyword_match(self):
        """测试基于关键词的字段提取。"""
        recognizer = OCRRecognizer(OCR_CONFIG, FIELDS_CONFIG)
        text_lines = [
            "学校: 北京市第一中学",
            "姓名: 张三",
            "学号: 20240001",
            "班级: 高三1班",
            "科目: 数学",
        ]
        field = recognizer._extract_field("name", text_lines)
        assert field.value == "张三"
        assert field.confidence >= 0.5

    def test_extract_field_student_id_regex(self):
        """测试学号正则提取。"""
        recognizer = OCRRecognizer(OCR_CONFIG, FIELDS_CONFIG)
        text_lines = [
            "准考证号 20240613001",
        ]
        # 需要 pattern 匹配优先于关键词
        field = recognizer._extract_field("student_id", text_lines)
        # 关键词 "准考证号" 匹配 → 提取 "20240613001"
        assert "20240613001" in field.value

    def test_extract_field_no_match(self):
        """测试无匹配时返回空值。"""
        recognizer = OCRRecognizer(OCR_CONFIG, FIELDS_CONFIG)
        # 使用既不包含关键词、也不匹配正则的文本
        text_lines = ["12345", "hello world"]
        field = recognizer._extract_field("name", text_lines)
        assert field.value == ""
        assert field.confidence == 0.0

    def test_format_ocr_results_paddleocr_format(self):
        """测试 PaddleOCR 格式结果的文本行提取。"""
        recognizer = OCRRecognizer(OCR_CONFIG, FIELDS_CONFIG)
        # 模拟 PaddleOCR 输出格式
        mock_results = [
            [[[0, 0], [100, 0], [100, 30], [0, 30]], ("学校: XX中学", 0.95)],
            [[[0, 50], [100, 50], [100, 80], [0, 80]], ("姓名: 李四", 0.90)],
        ]
        lines = recognizer._format_ocr_results(mock_results)
        assert len(lines) == 2
        assert "学校: XX中学" in lines
        assert "姓名: 李四" in lines

    def test_detect_question_numbers(self):
        """测试题号检测。"""
        recognizer = OCRRecognizer(OCR_CONFIG, FIELDS_CONFIG)
        # 空结果应返回空列表
        result = recognizer.detect_question_numbers("/nonexistent/path.png")
        assert result == []

    def test_detect_choice_options(self):
        """测试选项检测。"""
        recognizer = OCRRecognizer(OCR_CONFIG, FIELDS_CONFIG)
        result = recognizer.detect_choice_options("/nonexistent/path.png")
        assert result == []
