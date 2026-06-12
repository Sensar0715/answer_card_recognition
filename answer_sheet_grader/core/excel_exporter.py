"""Excel 导出模块。

支持两种格式：
- per_question: 每题一行
- per_student: 每学生一行
"""

import os
from pathlib import Path
from typing import List, Optional
from loguru import logger

import pandas as pd

from models.sheet_info import SheetInfo
from utils.file_utils import ensure_dir


class ExcelExporter:
    """Excel 导出器。"""

    def __init__(self, config: dict):
        """
        Args:
            config: excel 配置（来自 config.yaml）
        """
        self.export_format = config.get("export_format", "per_question")
        self.sheet_name = config.get("sheet_name", "答题卡识别结果")
        self.include_debug = config.get("include_debug_info", False)
        self.encoding = config.get("encoding", "utf-8")

    def export(
        self,
        sheet_infos: List[SheetInfo],
        output_path: str,
        format: Optional[str] = None,
    ) -> str:
        """导出 Excel 文件。

        Args:
            sheet_infos: SheetInfo 列表
            output_path: 输出 Excel 文件路径
            format: 格式覆盖 ("per_question" / "per_student")

        Returns:
            输出文件路径
        """
        fmt = format or self.export_format
        ensure_dir(os.path.dirname(output_path) or ".")

        logger.info(f"导出 Excel: format={fmt}, 共 {len(sheet_infos)} 张答题卡")

        if not sheet_infos:
            logger.warning("SheetInfo 列表为空，导出空 Excel")
            df = pd.DataFrame()
            df.to_excel(output_path, index=False, sheet_name=self.sheet_name)
            return output_path

        if fmt == "per_question":
            df = self._build_per_question(sheet_infos)
        elif fmt == "per_student":
            df = self._build_per_student(sheet_infos)
        else:
            raise ValueError(f"不支持的导出格式: {fmt}")

        df.to_excel(
            output_path,
            index=False,
            sheet_name=self.sheet_name,
        )
        logger.info(f"Excel 已导出: {output_path} ({len(df)} 行)")
        return output_path

    # ================================================================
    # 格式一：一题一行
    # ================================================================

    def _build_per_question(self, sheet_infos: List[SheetInfo]) -> pd.DataFrame:
        """每题一行的 DataFrame。"""
        rows = []
        for info in sheet_infos:
            school = info.school.value if info.school else ""
            name = info.name.value if info.name else ""
            student_id = info.student_id.value if info.student_id else ""
            class_name = info.class_name.value if info.class_name else ""
            subject = info.subject.value if info.subject else ""

            if info.choice_results:
                for cr in info.choice_results:
                    row = {
                        "文件名": info.file_name,
                        "页码": info.page_number,
                        "学校": school,
                        "姓名": name,
                        "学号": student_id,
                        "班级": class_name,
                        "科目": subject,
                        "题号": cr.question_number,
                        "考生答案": cr.student_answer,
                        "是否多选": "是" if cr.is_multi else "否",
                        "是否异常": "是" if cr.is_suspicious else "否",
                        "置信度": round(cr.confidence, 4),
                    }
                    if self.include_debug and cr.region_bbox:
                        row["区域坐标"] = str(cr.region_bbox)
                    rows.append(row)
            else:
                # 没有选择题结果时，至少输出一行学生信息
                rows.append({
                    "文件名": info.file_name,
                    "页码": info.page_number,
                    "学校": school,
                    "姓名": name,
                    "学号": student_id,
                    "班级": class_name,
                    "科目": subject,
                    "题号": "",
                    "考生答案": "",
                    "是否多选": "",
                    "是否异常": "",
                    "置信度": 0.0,
                })

        return pd.DataFrame(rows)

    # ================================================================
    # 格式二：一学生一行
    # ================================================================

    def _build_per_student(self, sheet_infos: List[SheetInfo]) -> pd.DataFrame:
        """每学生一行的 DataFrame。"""
        rows = []
        for info in sheet_infos:
            school = info.school.value if info.school else ""
            name = info.name.value if info.name else ""
            student_id = info.student_id.value if info.student_id else ""
            class_name = info.class_name.value if info.class_name else ""
            subject = info.subject.value if info.subject else ""

            # 构建答案字符串 "1:A,2:B,3:C,..."
            answers_list = []
            for cr in info.choice_results:
                answers_list.append(f"{cr.question_number}:{cr.student_answer or '未作答'}")

            row = {
                "文件名": info.file_name,
                "页码": info.page_number,
                "学校": school,
                "姓名": name,
                "学号": student_id,
                "班级": class_name,
                "科目": subject,
                "选择题答案": "; ".join(answers_list),
                "答题总数": info.total_questions,
                "空答数量": info.empty_count,
                "异常数量": info.suspicious_count,
                "多选数量": info.multi_select_count,
            }
            rows.append(row)

        return pd.DataFrame(rows)
