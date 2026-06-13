"""学生信息解析器。

自动定位 label 并提取右侧/下方值。
自动检测准考证号数字格并逐格 OCR。
"""

import re
import cv2
import numpy as np
from typing import Optional, List, Dict, Tuple
from loguru import logger
from utils.debug_manager import DebugManager
from utils.image_utils import crop_by_bbox
from models.sheet_info import FieldInfo


class StudentInfoParser:

    def __init__(self, ocr_recognizer=None):
        self.ocr = ocr_recognizer

    # ================================================================
    # 主入口
    # ================================================================

    def parse(
        self,
        image: np.ndarray,
        classified_regions: List[dict],
        grammar_matches: List[dict],
        debug: Optional[DebugManager] = None,
    ) -> dict:
        """解析学生信息。"""
        logger.info("开始解析学生信息")

        si_regions = [r for r in classified_regions if r["type"] == "student_info"]

        # 无学生信息区域时返回空结果（不做整页回退以避免误识别）
        if not si_regions:
            result = {
                "type": "student_info",
                "bbox": [0, 0, 0, 0],
                "region_id": "",
                "fields": {},
            }
            for key in ["class_name", "name", "exam_room", "seat_no", "admission_number"]:
                result["fields"][key] = {"field_name": key, "value": "", "confidence": 0.0}
            for k, v in result["fields"].items():
                logger.info(f"  {k}: '{v.get('value', '')}' (conf={v.get('confidence', 0):.2f})")
            return result

        bbox = si_regions[0]["bbox"]
        rid = si_regions[0]["region_id"]
        roi = image[bbox[1]:bbox[3], bbox[0]:bbox[2]]

        result = {
            "type": "student_info",
            "bbox": bbox,
            "region_id": rid,
            "fields": {},
        }

        # 提取各字段
        fields_def = {
            "class_name": ["班级"],
            "name": ["姓名"],
            "exam_room": ["考场号"],
            "seat_no": ["座位号"],
            "admission_number": ["准考证号", "考生号"],
        }

        all_ocr = []
        if self.ocr:
            try:
                all_ocr = self.ocr.ocr_image(roi)
            except Exception as e:
                logger.warning(f"学生信息 OCR 失败: {e}")

        for field_key, keywords in fields_def.items():
            field_info = self._extract_field(roi, all_ocr, field_key, keywords, bbox)
            result["fields"][field_key] = field_info

            if debug and field_info.get("crop_path"):
                crop_img = cv2.imread(field_info["crop_path"]) if field_info["crop_path"] else None
                if crop_img is not None:
                    debug.save_image(f"cropped/student_info/{field_key}.png", crop_img)

        # 特殊处理准考证号数字格
        if self.ocr:
            result["fields"]["admission_number"] = self._parse_admission_digits(
                image, bbox, all_ocr, debug,
            )

        # 日志
        for k, v in result["fields"].items():
            if isinstance(v, dict):
                logger.info(f"  {k}: '{v.get('value', '')}' (conf={v.get('confidence', 0):.2f})")

        return result

    # ================================================================
    # 字段提取
    # ================================================================

    def _extract_field(
        self, roi: np.ndarray, ocr_results: list,
        field_key: str, keywords: List[str], roi_offset: List[int],
    ) -> dict:
        """通过关键词定位字段值（支持同行后缀和下方相邻行）。"""
        ox, oy = roi_offset[0], roi_offset[1]
        value = ""
        confidence = 0.0

        # 建立 OCR 条目索引
        entries = []
        for item in ocr_results:
            if len(item) < 2:
                continue
            bbox_poly = item[0]
            text_info = item[1]
            text = text_info[0] if isinstance(text_info, (list, tuple)) else str(text_info)
            conf = float(text_info[1]) if isinstance(text_info, (list, tuple)) and len(text_info) >= 2 else 0.5
            if bbox_poly and len(bbox_poly) >= 4:
                cy = sum(p[1] for p in bbox_poly[:4]) / 4  # center y
            else:
                cy = 0
            entries.append({"text": text.strip(), "conf": conf, "bbox": bbox_poly, "cy": cy})

        instruction_keywords = {"填写", "相应位置", "请在", "注意", "涂写", "正确"}
        label_keywords = {"班级", "姓名", "座位号", "准考证号", "考生号", "考场号", "学校", "注"}

        for i, entry in enumerate(entries):
            found_kw = None
            for kw in keywords:
                if kw in entry["text"]:
                    found_kw = kw
                    break
            if not found_kw:
                continue

            # 跳过指令性文本（不是实际字段值）
            if any(ik in entry["text"] for ik in instruction_keywords):
                continue

            # 尝试同行后缀
            idx = entry["text"].find(found_kw)
            suffix = entry["text"][idx + len(found_kw):].strip().lstrip("：: \t，、")
            if suffix and not suffix.startswith("区") and len(suffix) >= 1:
                # 排除后缀本身是指令或标签
                if not any(ik in suffix for ik in instruction_keywords) and \
                   not any(lk in suffix for lk in label_keywords):
                    value = suffix
                    confidence = entry["conf"]
                    break

            # 尝试下一行（同一 x 范围），排除其他 label 关键词和指令文本
            for j in range(i + 1, min(i + 3, len(entries))):
                next_entry = entries[j]
                if abs(next_entry["cy"] - entry["cy"]) < 50:
                    val_text = next_entry["text"]
                    # 跳过标签文本和指令文本
                    if any(lk in val_text for lk in label_keywords):
                        continue
                    if any(ik in val_text for ik in instruction_keywords):
                        continue
                    val_text = re.sub(r'[：:\s]', '', val_text)
                    if val_text and len(val_text) <= 30:
                        value = val_text
                        confidence = next_entry["conf"]
                        break
            if value:
                break

        return {
            "field_name": field_key,
            "value": value,
            "confidence": confidence,
        }

    # ================================================================
    # 准考证号数字格解析
    # ================================================================

    def _parse_admission_digits(
        self, image: np.ndarray, region_bbox: List[int],
        ocr_results: list, debug: Optional[DebugManager] = None,
    ) -> dict:
        """检测并解析准考证号数字格。"""
        # 先尝试从整块 OCR 中提取
        all_text = " ".join(
            (item[1][0] if isinstance(item[1], (list, tuple)) else str(item[1]))
            for item in ocr_results if len(item) >= 2
        )
        # 查找独立的连续数字串（准考证号通常 10-14 位，连续不中断）
        digit_matches = re.findall(r'\b\d{10,14}\b', all_text)
        digits_only = digit_matches[0] if digit_matches else re.sub(r'\D', '', all_text)[:14]

        # 尝试检测数字格
        rx1, ry1, rx2, ry2 = region_bbox
        roi = image[ry1:ry2, rx1:rx2]
        rh, rw = roi.shape[:2]
        digit_cells = self._detect_digit_cells(roi)

        # 过滤：只保留页面顶部 1/3 区域内的数字格（准考证号通常在顶部）
        top_cells = [c for c in digit_cells if c[1] < rh * 0.4]

        # 在顶部区域按 y 聚类，只保留最大行的 cells
        if top_cells:
            top_cells.sort(key=lambda c: c[1])
            y_clusters = []
            cur = [top_cells[0]]
            for c in top_cells[1:]:
                if abs(c[1] - cur[0][1]) < 10:
                    cur.append(c)
                else:
                    if len(cur) >= 3:
                        y_clusters.append(cur)
                    cur = [c]
            if len(cur) >= 3:
                y_clusters.append(cur)
            if y_clusters:
                top_cells = max(y_clusters, key=len)

        # 过滤后的 cells 数量合理（8-20 个）才使用
        valid_cells = top_cells if 8 <= len(top_cells) <= 20 else digit_cells

        # 如果 cells 太多（>25），取前 20 个并按 x 去重
        if len(valid_cells) > 25:
            valid_cells = sorted(valid_cells, key=lambda c: c[0])[:20]

        if not valid_cells or len(valid_cells) < 3:
            # 尝试从 OCR 文本中提取合理长度的数字串
            for match in re.finditer(r'\d{5,20}', all_text):
                num = match.group()
                return {
                    "field_name": "admission_number",
                    "value": num,
                    "confidence": 0.6,
                    "digit_cells": [],
                    "raw_ocr": all_text,
                }
            return {
                "field_name": "admission_number",
                "value": digits_only[:20] if len(digits_only) >= 5 else "",
                "confidence": 0.6 if len(digits_only) >= 5 else 0.2,
                "digit_cells": [],
                "raw_ocr": all_text,
            }

        # 逐格 OCR
        cells_sorted = sorted(valid_cells, key=lambda c: c[0])  # 按 x 排序
        digits = []
        confs = []

        for i, (cx1, cy1, cx2, cy2) in enumerate(cells_sorted):
            try:
                cell_img = roi[cy1:cy2, cx1:cx2]
                processed = self._preprocess_digit(cell_img)
                if debug and i < 30:
                    debug.save_image(f"cropped/student_info/admission_digit_{i+1:02d}.png", processed)
                results = self.ocr.ocr_image(processed) if self.ocr else []
                digit, conf = self._best_digit(results) if results else ("?", 0.0)
            except Exception:
                digit, conf = "?", 0.0

            digits.append(digit)
            confs.append(conf)

        full_number = "".join(digits)
        avg_conf = sum(confs) / len(confs) if confs else 0.0

        # 截断到合理长度（准考证号一般 10-14 位）
        if len(full_number) > 20:
            full_number = full_number[:14]

        # 如果逐格结果不完整，用整块 OCR 结果
        missing = sum(1 for d in digits if d == "?")
        if missing > 2 and 5 <= len(digits_only) <= 20:
            final = digits_only
            final_conf = 0.7
        else:
            final = full_number
            final_conf = avg_conf

        return {
            "field_name": "admission_number",
            "value": final,
            "confidence": final_conf,
            "digit_cells": [[x + rx1, y + ry1, x + rx1 + cw, y + ry1 + ch] for x, y, cw, ch in cells_sorted],
            "raw_ocr": all_text,
            "missing_count": missing,
        }

    def _detect_digit_cells(self, roi: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """检测同行的等间距小矩形。"""
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        cells = []
        for cnt in contours:
            rx, ry, rw, rh = cv2.boundingRect(cnt)
            if 6 < rw < 35 and 8 < rh < 35:
                ar = rw / rh if rh > 0 else 0
                if 0.5 < ar < 2.0:
                    cells.append((rx, ry, rw, rh))

        if len(cells) < 3:
            return []

        cells.sort(key=lambda c: c[1])
        clusters = []
        cur = [cells[0]]
        for c in cells[1:]:
            if abs(c[1] - cur[0][1]) < 10:
                cur.append(c)
            else:
                if len(cur) >= 3:
                    clusters.append(cur)
                cur = [c]
        if len(cur) >= 3:
            clusters.append(cur)

        return max(clusters, key=len) if clusters else []

    def _preprocess_digit(self, cell_img: np.ndarray) -> np.ndarray:
        h, w = cell_img.shape[:2]
        margin_x = int(w * 0.12)
        margin_y = int(h * 0.12)
        inner = cell_img[margin_y:h - margin_y, margin_x:w - margin_x] if h > 2 * margin_y else cell_img
        if inner.size == 0:
            inner = cell_img
        ih, iw = inner.shape[:2]
        scaled = cv2.resize(inner, (iw * 5, ih * 5), interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        return cv2.cvtColor(cleaned, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def _best_digit(ocr_results: list) -> Tuple[str, float]:
        for item in ocr_results:
            if len(item) < 2:
                continue
            text_info = item[1]
            text = text_info[0] if isinstance(text_info, (list, tuple)) else str(text_info)
            conf = float(text_info[1]) if isinstance(text_info, (list, tuple)) and len(text_info) >= 2 else 0.5
            m = re.search(r'[0-9]', text)
            if m:
                return m.group(), conf
        return "?", 0.0
