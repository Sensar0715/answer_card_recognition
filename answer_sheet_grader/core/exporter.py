"""结果导出模块 — 增强版。

输出 CSV 和 Excel，包含每题答案、状态、分数。
"""

import csv
import os
from pathlib import Path
from typing import List
from loguru import logger

import pandas as pd

from models.sheet_info import SheetInfo


class ResultExporter:

    FIELD_NAMES = [
        "文件名", "页码", "模板ID",
        "班级", "姓名", "座位号", "准考证号", "准考证号识别状态",
        "Q13", "Q13_status", "Q13_scores",
        "Q14", "Q14_status", "Q14_scores",
        "Q15", "Q15_status", "Q15_scores",
        "Q16", "Q16_status", "Q16_scores",
        "异常题目", "识别状态",
    ]

    CHOICE_QUESTIONS = [13, 14, 15, 16]

    def export(self, sheet_infos: List[SheetInfo], output_dir: str, task_id: str) -> dict:
        os.makedirs(output_dir, exist_ok=True)
        rows = [self._build_row(info) for info in sheet_infos]

        csv_path = os.path.join(output_dir, f"{task_id}_result.csv")
        self._write_csv(csv_path, rows)
        logger.info(f"CSV 已导出: {csv_path} ({len(rows)} 行)")

        xlsx_path = os.path.join(output_dir, f"{task_id}_result.xlsx")
        self._write_excel(xlsx_path, rows)
        logger.info(f"Excel 已导出: {xlsx_path} ({len(rows)} 行)")

        return {"csv": csv_path, "excel": xlsx_path}

    def _build_row(self, info: SheetInfo) -> dict:
        # 准考证号识别状态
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

        # 选择题
        row = {
            "文件名": info.file_name,
            "页码": info.page_number,
            "模板ID": info.template_id,
            "班级": info.class_name.value if info.class_name else "",
            "姓名": info.name.value if info.name else "",
            "座位号": info.seat_no.value if info.seat_no else "",
            "准考证号": adm.value if adm else "",
            "准考证号识别状态": adm_status,
        }

        abnormal_parts = []
        for q_num in self.CHOICE_QUESTIONS:
            detail = next(
                (d for d in info.choice_details if d.get("question_number") == q_num),
                {},
            )
            answer = detail.get("answer", "")
            status = detail.get("status", "未知")
            scores = detail.get("scores", {})

            row[f"Q{q_num}"] = answer
            row[f"Q{q_num}_status"] = status
            row[f"Q{q_num}_scores"] = " | ".join(
                f"{k}:{v:.3f}" for k, v in scores.items()
            )

            if status not in ("正常", ""):
                abnormal_parts.append(f"{q_num}:{status}")

        row["异常题目"] = "; ".join(abnormal_parts) if abnormal_parts else ""

        # 整体识别状态
        if info.error_messages:
            row["识别状态"] = "部分失败"
        elif not info.parse_success:
            row["识别状态"] = "失败"
        elif abnormal_parts:
            row["识别状态"] = "部分异常"
        else:
            row["识别状态"] = "成功"

        return row

    def _write_csv(self, path: str, rows: List[dict]):
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.FIELD_NAMES)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)

    def _write_excel(self, path: str, rows: List[dict]):
        df = pd.DataFrame(rows, columns=self.FIELD_NAMES)
        df.to_excel(path, index=False, sheet_name="答题卡识别结果")
