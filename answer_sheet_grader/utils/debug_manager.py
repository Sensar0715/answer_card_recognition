"""Debug 管理器。

debug/{task_id}/
├── 01_normalized.png
├── 02_student_info_overlay.png
├── 03_choice_overlay.png
├── 03_cropped/admission_digit_01.png ...
├── 04_choice_area.png
├── 04_omr/omr_scores.json
├── 04_omr/omr_result.json
├── 06_result.csv
├── 07_result.xlsx
└── logs/run.log
"""

import os
import json
import shutil
from pathlib import Path
from typing import Optional
from loguru import logger

import cv2
import numpy as np


class DebugManager:

    def __init__(self, task_id: str, base_dir: str = "./debug"):
        self.task_id = task_id
        self.base_dir = Path(base_dir)
        self.task_dir = self.base_dir / task_id

    def init_structure(self):
        self.task_dir.mkdir(parents=True, exist_ok=True)
        # 确保子目录存在
        for sub in ["03_cropped", "04_omr", "logs"]:
            (self.task_dir / sub).mkdir(parents=True, exist_ok=True)
        logger.info(f"Debug 目录: {self.task_dir}")

    def save_image(self, filename: str, image: np.ndarray) -> str:
        """保存图片。filename 可含子目录路径如 '03_cropped/foo.png'。"""
        path = self.task_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), image)
        logger.debug(f"Debug 图片: {path}")
        return str(path)

    def save_output(self, filename: str, content: str) -> str:
        path = self.task_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        logger.debug(f"Debug 输出: {path}")
        return str(path)

    def save_json(self, filename: str, data: dict) -> str:
        path = self.task_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, default=str)
        logger.debug(f"Debug JSON: {path}")
        return str(path)

    def copy_output(self, filename: str, src_path: str) -> Optional[str]:
        if not os.path.exists(src_path):
            return None
        dst = self.task_dir / filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, dst)
        return str(dst)
