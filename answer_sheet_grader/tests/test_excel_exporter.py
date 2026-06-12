"""Excel 导出模块测试。"""

import os
import sys
import pytest
import pandas as pd
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.excel_exporter import ExcelExporter
from models.sheet_info import SheetInfo, FieldInfo, FillStatus
from models.answer import Option, Question


# 测试用配置
EXCEL_CONFIG = {
    "export_format": "per_question",
    "sheet_name": "答题卡识别结果",
    "include_debug_info": False,
    "encoding": "utf-8",
}


def _make_mock_sheet_info() -> SheetInfo:
    """创建模拟 SheetInfo。"""
    options = [
        Option("A", 0.85, FillStatus.FILLED, (10, 10, 40, 40), 0.85),
        Option("B", 0.05, FillStatus.EMPTY, (50, 10, 80, 40), 0.95),
        Option("C", 0.08, FillStatus.EMPTY, (90, 10, 120, 40), 0.92),
        Option("D", 0.02, FillStatus.EMPTY, (130, 10, 160, 40), 0.98),
    ]
    question = Question(
        question_number=1,
        options=options,
        student_answer="A",
        is_multi=False,
        is_empty=False,
        is_suspicious=False,
        confidence=0.90,
        region_bbox=(10, 10, 160, 40),
    )

    return SheetInfo(
        file_name="test_sheet.pdf",
        page_number=1,
        task_id="test_task_001",
        school=FieldInfo("school", "北京市第一中学", 0.9),
        name=FieldInfo("name", "张三", 0.95),
        student_id=FieldInfo("student_id", "20240001", 0.92),
        class_name=FieldInfo("class_name", "高三1班", 0.88),
        subject=FieldInfo("subject", "数学", 0.94),
        choice_results=[question],
        parse_success=True,
    )


class TestExcelExporter:
    """ExcelExporter 单元测试。"""

    def test_init(self):
        """测试初始化。"""
        exporter = ExcelExporter(EXCEL_CONFIG)
        assert exporter.export_format == "per_question"
        assert exporter.sheet_name == "答题卡识别结果"

    def test_export_per_question_format(self, tmp_path):
        """测试 per_question 格式导出。"""
        exporter = ExcelExporter(EXCEL_CONFIG)
        sheet_info = _make_mock_sheet_info()
        output_path = str(tmp_path / "test_per_question.xlsx")

        result = exporter.export([sheet_info], output_path, format="per_question")
        assert os.path.exists(result)

        # 验证 Excel 内容
        df = pd.read_excel(result)
        assert len(df) == 1  # 1 题 = 1 行
        assert df.iloc[0]["姓名"] == "张三"
        assert str(df.iloc[0]["学号"]) == "20240001"
        assert df.iloc[0]["考生答案"] == "A"

    def test_export_per_student_format(self, tmp_path):
        """测试 per_student 格式导出。"""
        exporter = ExcelExporter(EXCEL_CONFIG)
        sheet_info = _make_mock_sheet_info()
        output_path = str(tmp_path / "test_per_student.xlsx")

        result = exporter.export([sheet_info], output_path, format="per_student")
        assert os.path.exists(result)

        df = pd.read_excel(result)
        assert len(df) == 1  # 1 学生 = 1 行
        assert df.iloc[0]["姓名"] == "张三"
        assert "1:A" in str(df.iloc[0]["选择题答案"])

    def test_export_empty_list(self, tmp_path):
        """测试导出空列表。"""
        exporter = ExcelExporter(EXCEL_CONFIG)
        output_path = str(tmp_path / "test_empty.xlsx")

        result = exporter.export([], output_path)
        assert os.path.exists(result)

    def test_export_with_debug_info(self, tmp_path):
        """测试包含调试信息的导出。"""
        config = {**EXCEL_CONFIG, "include_debug_info": True}
        exporter = ExcelExporter(config)
        sheet_info = _make_mock_sheet_info()
        output_path = str(tmp_path / "test_debug.xlsx")

        result = exporter.export([sheet_info], output_path)
        assert os.path.exists(result)

        df = pd.read_excel(result)
        assert "区域坐标" in df.columns

    def test_export_unsupported_format(self, tmp_path):
        """测试不支持的格式。"""
        exporter = ExcelExporter(EXCEL_CONFIG)
        sheet_info = _make_mock_sheet_info()
        output_path = str(tmp_path / "test_bad.xlsx")

        with pytest.raises(ValueError):
            exporter.export([sheet_info], output_path, format="invalid_format")

    def test_export_multiple_sheets(self, tmp_path):
        """测试导出多张答题卡。"""
        exporter = ExcelExporter(EXCEL_CONFIG)
        sheet1 = _make_mock_sheet_info()
        sheet2 = _make_mock_sheet_info()
        sheet2.file_name = "sheet2.pdf"
        sheet2.name = FieldInfo("name", "李四", 0.93)

        output_path = str(tmp_path / "test_multi.xlsx")
        result = exporter.export([sheet1, sheet2], output_path)
        assert os.path.exists(result)

        df = pd.read_excel(result)
        assert len(df) == 2
        names = set(df["姓名"].tolist())
        assert "张三" in names
        assert "李四" in names
