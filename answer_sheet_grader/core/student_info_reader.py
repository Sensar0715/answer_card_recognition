"""学生信息读取器 — 增强版。

- read_text_field: 裁剪→放大3x→灰度→二值化→OCR
- read_digit_cells: 逐格裁剪→去边框→放大5x→OCR→拼接
- 三层准考证号策略: 整块OCR / 逐格OCR / ?占位
"""

import re
import cv2
import numpy as np
from typing import Optional, Dict, Tuple, List
from loguru import logger

from models.sheet_info import FieldInfo
from core.template_loader import TemplateConfig
from utils.image_utils import crop_by_bbox
from utils.debug_manager import DebugManager


class StudentInfoReader:

    def __init__(self, ocr_recognizer):
        self.ocr = ocr_recognizer

    # ================================================================
    # 主入口
    # ================================================================

    def read(
        self,
        image: np.ndarray,
        template: TemplateConfig,
        debug: Optional[DebugManager] = None,
    ) -> Dict[str, FieldInfo]:
        """读取全部学生信息字段。"""
        logger.info("开始读取学生信息")

        result = {}

        # 班级
        result["class_name"] = self.read_text_field(
            image, template.class_name_bbox, "班级", debug, "class_name",
        )
        # 姓名
        result["name"] = self.read_text_field(
            image, template.name_bbox, "姓名", debug, "name",
        )
        # 座位号
        result["seat_no"] = self.read_text_field(
            image, template.seat_no_bbox, "座位号", debug, "seat_no",
        )
        # 准考证号 — 三层策略
        result["admission_number"] = self.read_admission_number(
            image, template, debug,
        )

        for key, fi in result.items():
            logger.info(f"  {fi.field_name}: '{fi.value}' (conf={fi.confidence:.2f})")

        return result

    # ================================================================
    # 文本字段读取
    # ================================================================

    def read_text_field(
        self,
        image: np.ndarray,
        bbox: Optional[tuple],
        field_name: str,
        debug: Optional[DebugManager] = None,
        debug_key: str = "",
    ) -> FieldInfo:
        """读取单个文本字段。

        流程: 裁剪→放大3x→灰度化→二值化→OCR
        """
        if bbox is None:
            return FieldInfo(field_name, "", 0.0)

        try:
            roi = crop_by_bbox(image, bbox, margin=2)
        except Exception as e:
            logger.error(f"裁剪失败 ({field_name}): {e}")
            return FieldInfo(field_name, "", 0.0)

        if roi.size == 0:
            return FieldInfo(field_name, "", 0.0)

        # 预处理：放大 3x
        h, w = roi.shape[:2]
        scaled = cv2.resize(roi, (w * 3, h * 3), interpolation=cv2.INTER_CUBIC)

        # 灰度化
        gray = cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY)

        # 二值化（Otsu）
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # 保存 debug
        if debug and debug_key:
            debug.save_image(f"03_cropped/{debug_key}.png", binary)

        # OCR
        results = self.ocr.ocr_image(binary)
        return self._parse_ocr_results(results, field_name, bbox)

    # ================================================================
    # 准考证号 — 三层策略
    # ================================================================

    def read_admission_number(
        self,
        image: np.ndarray,
        template: TemplateConfig,
        debug: Optional[DebugManager] = None,
    ) -> FieldInfo:
        """三层策略读取准考证号。

        L1: 整块 bbox OCR，提取连续数字
        L2: 逐格 OCR，每格识别一个 0-9
        L3: 失败格用 '?' 占位
        """
        # === L1: 整块 OCR ===
        full_text = ""
        if template.admission_bbox:
            try:
                roi = crop_by_bbox(image, template.admission_bbox, margin=2)
                h, w = roi.shape[:2]
                scaled = cv2.resize(roi, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
                gray = cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY)
                _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                if debug:
                    debug.save_image("03_cropped/admission_number.png", binary)

                results = self.ocr.ocr_image(binary)
                all_text = self._concat_ocr(results)
                digits_only = re.sub(r'\D', '', all_text)
                if len(digits_only) >= 5:  # 至少 5 位数字才信任
                    full_text = digits_only
                    logger.debug(f"L1 整块 OCR: '{all_text}' → digits='{digits_only}'")
            except Exception as e:
                logger.warning(f"L1 整块 OCR 失败: {e}")

        # === L2: 逐格 OCR ===
        cells = template.admission_cells
        if not cells:
            return FieldInfo("admission_number", full_text, 0.5 if full_text else 0.0,
                             raw_ocr_text=full_text)

        digits = []
        confs = []
        missing_count = 0

        for i, cell_bbox in enumerate(cells):
            digit, conf = self._read_single_digit_cell(image, cell_bbox, i + 1, debug)
            if digit == "?":
                missing_count += 1
            digits.append(digit)
            confs.append(conf)

        full_number = "".join(digits)
        avg_conf = sum(confs) / len(confs) if confs else 0.0

        # L3: 如果 L1 结果更好（位数够），用 L1
        if full_text and len(full_text) >= len(cells) - 1:
            final = full_text
            final_conf = 0.7
        elif missing_count <= 2:
            final = full_number
            final_conf = avg_conf
        else:
            final = full_text if full_text else full_number
            final_conf = 0.3

        raw = f"L1={full_text} | L2={full_number} | missing={missing_count}"
        logger.info(f"准考证号: L1='{full_text}' L2='{full_number}' → final='{final}' (missing={missing_count})")

        fi = FieldInfo("admission_number", final, final_conf, raw_ocr_text=raw)
        return fi

    # ================================================================
    # 单格数字识别
    # ================================================================

    def _read_single_digit_cell(
        self,
        image: np.ndarray,
        bbox: tuple,
        cell_index: int,
        debug: Optional[DebugManager] = None,
    ) -> Tuple[str, float]:
        """读取单个准考证号数字格。

        流程: 裁剪→去边框→放大5x→灰度→二值化→形态学→OCR→只取0-9
        """
        try:
            roi = crop_by_bbox(image, bbox, margin=0)
        except Exception:
            return "?", 0.0

        if roi.size == 0:
            return "?", 0.0

        # 预处理
        processed = self._preprocess_digit_cell(roi)

        # 保存 debug
        if debug:
            debug.save_image(f"03_cropped/admission_digit_{cell_index:02d}.png", processed)

        # OCR
        results = self.ocr.ocr_image(processed)

        if not results:
            logger.debug(f"  第{cell_index}格: OCR 无结果")
            return "?", 0.0

        # 提取最佳数字
        best_digit = ""
        best_conf = 0.0
        for item in results:
            if len(item) < 2:
                continue
            text_info = item[1]
            text = text_info[0] if isinstance(text_info, (list, tuple)) else str(text_info)
            conf = float(text_info[1]) if isinstance(text_info, (list, tuple)) and len(text_info) >= 2 else 0.5

            # 只取数字
            m = re.search(r'[0-9]', text)
            if m:
                if conf > best_conf:
                    best_digit = m.group()
                    best_conf = conf

        if best_digit:
            logger.debug(f"  第{cell_index}格: '{best_digit}' (conf={best_conf:.2f})")
            return best_digit, best_conf

        logger.debug(f"  第{cell_index}格: 未找到数字")
        return "?", 0.0

    def _preprocess_digit_cell(self, cell_img: np.ndarray) -> np.ndarray:
        """预处理数字格图片。

        流程:
        1. 裁掉四周 15% 边缘（去边框）
        2. 放大 5x
        3. 灰度化
        4. Otsu 二值化
        5. 形态学开运算（去噪）
        """
        h, w = cell_img.shape[:2]

        # 1. 裁掉边缘
        margin_x = int(w * 0.12)
        margin_y = int(h * 0.12)
        inner = cell_img[margin_y:h - margin_y, margin_x:w - margin_x]

        if inner.size == 0:
            inner = cell_img

        # 2. 放大 5x
        ih, iw = inner.shape[:2]
        scaled = cv2.resize(inner, (iw * 5, ih * 5), interpolation=cv2.INTER_CUBIC)

        # 3. 灰度化
        gray = cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY)

        # 4. Otsu 二值化
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # 5. 形态学开运算
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

        return cleaned

    # ================================================================
    # 辅助
    # ================================================================

    def _parse_ocr_results(self, results: list, field_name: str, bbox: tuple = None) -> FieldInfo:
        """将 OCR 原始结果解析为 FieldInfo。"""
        if not results:
            return FieldInfo(field_name, "", 0.0, raw_ocr_text="", bbox=bbox)

        texts = []
        confs = []
        for item in results:
            if len(item) < 2:
                continue
            text_info = item[1]
            text = text_info[0] if isinstance(text_info, (list, tuple)) else str(text_info)
            conf = float(text_info[1]) if isinstance(text_info, (list, tuple)) and len(text_info) >= 2 else 0.5
            texts.append(text)
            confs.append(conf)

        value = "".join(texts).strip().replace(" ", "")
        avg_conf = sum(confs) / len(confs) if confs else 0.0

        return FieldInfo(field_name, value, avg_conf,
                         raw_ocr_text="|".join(texts), bbox=bbox)

    @staticmethod
    def _concat_ocr(results: list) -> str:
        """将 OCR 结果拼接为单个字符串。"""
        parts = []
        for item in results:
            if len(item) < 2:
                continue
            text_info = item[1]
            text = text_info[0] if isinstance(text_info, (list, tuple)) else str(text_info)
            parts.append(text)
        return "".join(parts).strip()
