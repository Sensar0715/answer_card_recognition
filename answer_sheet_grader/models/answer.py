"""选择题答题模型。"""

from dataclasses import dataclass, field
from typing import Optional

from models.sheet_info import FillStatus


@dataclass
class Option:
    """单个选项的检测结果。"""
    label: str                  # A / B / C / D / E / F
    fill_ratio: float           # 填涂比例 0-1
    status: FillStatus = FillStatus.EMPTY
    bbox: Optional[tuple] = None  # (x1, y1, x2, y2)
    confidence: float = 0.0     # 检测置信度


@dataclass
class Question:
    """单道选择题的完整检测结果。"""
    question_number: int                        # 题号
    options: list = field(default_factory=list) # List[Option]
    student_answer: str = ""                    # 学生答案，如 "A" / "AB" / ""
    is_multi: bool = False                      # 是否为多选题（被填涂选项 > 1 个）
    is_empty: bool = False                      # 是否为空答
    is_suspicious: bool = False                 # 是否存在疑似异常选项
    confidence: float = 0.0                     # 整体置信度
    region_bbox: Optional[tuple] = None         # 该题在原始图片中的区域 (x1,y1,x2,y2)


# 别名，保持向后兼容
ChoiceResult = Question
