"""统一导出管理器。

输出 CSV 和 Excel，支持动态题号。
"""

import csv
import os
from pathlib import Path
from typing import List, Optional
from loguru import logger

import pandas as pd

from models.sheet_info import SheetInfo


class ExportManager:

    def __init__(self):
        pass

    # ================================================================
    # 主入口
    # ================================================================

    def export(
        self,
        sheet_infos: List[SheetInfo],
        output_dir: str,
        task_id: str,
        layout_graph: Optional[dict] = None,
    ) -> dict:
        """导出 CSV 和 Excel。

        Args:
            sheet_infos: 答题卡信息列表
            output_dir: 输出目录
            task_id: 任务 ID
            layout_graph: 布局图（用于确定动态列）

        Returns:
            {"csv": path, "excel": path}
        """
        os.makedirs(output_dir, exist_ok=True)

        # 从布局图或数据中提取题号列表
        choice_numbers = self._collect_choice_numbers(sheet_infos, layout_graph)

        rows = [self._build_row(info, choice_numbers) for info in sheet_infos]
        field_names = self._build_field_names(choice_numbers)

        csv_path = os.path.join(output_dir, f"{task_id}_result.csv")
        self._write_csv(csv_path, rows, field_names)
        logger.info(f"CSV 已导出: {csv_path} ({len(rows)} 行)")

        xlsx_path = os.path.join(output_dir, f"{task_id}_result.xlsx")
        self._write_excel(xlsx_path, rows, field_names)
        logger.info(f"Excel 已导出: {xlsx_path} ({len(rows)} 行)")

        return {"csv": csv_path, "excel": xlsx_path}

    # ================================================================
    # 列定义
    # ================================================================

    @staticmethod
    def _build_field_names(choice_numbers: List[int]) -> List[str]:
        names = [
            "文件名", "页码",
            "班级", "姓名", "座位号", "准考证号", "准考证号识别状态",
        ]
        for qn in sorted(choice_numbers):
            names.append(f"Q{qn}")
            names.append(f"Q{qn}_status")
            names.append(f"Q{qn}_scores")
        names.append("异常题目")
        names.append("识别状态")
        return names

    @staticmethod
    def _collect_choice_numbers(
        sheet_infos: List[SheetInfo], layout_graph: Optional[dict] = None,
    ) -> List[int]:
        """收集所有选择题号。"""
        numbers = set()
        # 从数据中收集
        for info in sheet_infos:
            for qn in info.choice_answers.keys():
                try:
                    numbers.add(int(qn))
                except (ValueError, TypeError):
                    pass
            for d in info.choice_details:
                qn = d.get("question_number")
                if qn is not None:
                    try:
                        numbers.add(int(qn))
                    except (ValueError, TypeError):
                        pass
        # 从布局图中收集
        if layout_graph:
            for region in layout_graph.get("regions", []):
                if region.get("type") == "choice":
                    for q in region.get("questions", []):
                        qn = q.get("number")
                        if qn is not None:
                            try:
                                numbers.add(int(qn))
                            except (ValueError, TypeError):
                                pass
        return sorted(numbers) if numbers else [13, 14, 15, 16]

    # ================================================================
    # 行构建
    # ================================================================

    def _build_row(self, info: SheetInfo, choice_numbers: List[int]) -> dict:
        # 准考证号状态
        adm = info.admission_number
        if adm and adm.value:
            if "?" in adm.value:
                adm_status = "部分失败"
            elif adm.confidence >= 0.6:
                adm_status = "正常"
            else:
                adm_status = "低置信度"
        else:
            adm_status = "失败"

        row = {
            "文件名": info.file_name,
            "页码": info.page_number,
            "班级": info.class_name.value if info.class_name else "",
            "姓名": info.name.value if info.name else "",
            "座位号": info.seat_no.value if info.seat_no else "",
            "准考证号": adm.value if adm else "",
            "准考证号识别状态": adm_status,
        }

        abnormal_parts = []
        for qn in sorted(choice_numbers):
            detail = next(
                (d for d in info.choice_details if d.get("question_number") == qn),
                {},
            )
            answer = detail.get("answer", "")
            status = detail.get("status", "未知")
            scores = detail.get("scores", {})

            row[f"Q{qn}"] = answer
            row[f"Q{qn}_status"] = status
            row[f"Q{qn}_scores"] = " | ".join(
                f"{k}:{v:.3f}" for k, v in scores.items()
            )

            if status not in ("正常", ""):
                abnormal_parts.append(f"{qn}:{status}")

        row["异常题目"] = "; ".join(abnormal_parts) if abnormal_parts else ""

        if info.error_messages:
            row["识别状态"] = "部分失败"
        elif not info.parse_success:
            row["识别状态"] = "失败"
        elif abnormal_parts:
            row["识别状态"] = "部分异常"
        else:
            row["识别状态"] = "成功"

        return row

    # ================================================================
    # 写入
    # ================================================================

    def _write_csv(self, path: str, rows: List[dict], field_names: List[str]):
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=field_names)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)

    def _write_excel(self, path: str, rows: List[dict], field_names: List[str]):
        df = pd.DataFrame(rows, columns=field_names)
        df.to_excel(path, index=False, sheet_name="答题卡识别结果")
