"""答题卡基础信息模型。"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class FillStatus(Enum):
    FILLED = "filled"
    EMPTY = "empty"
    SUSPICIOUS = "suspicious"


@dataclass
class FieldInfo:
    field_name: str
    value: str
    confidence: float
    raw_ocr_text: str = ""
    bbox: Optional[tuple] = None


@dataclass
class SheetInfo:
    """单张答题卡完整信息。"""
    file_name: str = ""
    page_number: int = 1
    task_id: str = ""
    template_id: str = ""

    # 学生信息
    class_name: Optional[FieldInfo] = None
    name: Optional[FieldInfo] = None
    seat_no: Optional[FieldInfo] = None
    admission_number: Optional[FieldInfo] = None

    # 选择题结果 {题号: 答案字符串}
    choice_answers: dict = field(default_factory=dict)
    choice_details: list = field(default_factory=list)

    # 状态
    parse_success: bool = False
    error_messages: list = field(default_factory=list)

    # 兼容旧字段
    @property
    def school(self):
        return None

    @property
    def student_id(self):
        return self.admission_number

    @property
    def subject(self):
        return None

    @property
    def choice_results(self):
        return self.choice_details

    @property
    def total_questions(self) -> int:
        return len(self.choice_answers)

    def get_abnormal_questions(self) -> list:
        """返回异常题目列表。"""
        abnormal = []
        for d in self.choice_details:
            status = d.get("status", "")
            if status not in ("正常", ""):
                abnormal.append(d.get("question_number"))
        return abnormal
