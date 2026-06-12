"""OCR 识别模块。

基于 PaddleOCR 实现整图 OCR 和区域 OCR，
提取学校、姓名、学号、班级、科目等字段。
"""

import re
import os
import cv2
from pathlib import Path
from typing import Optional, List, Tuple, Dict
from loguru import logger

from models.sheet_info import FieldInfo
from utils.image_utils import read_image


class OCRRecognizer:
    """OCR 识别器，封装 PaddleOCR 并提供字段提取逻辑。"""

    def __init__(self, config: dict, fields_config: dict):
        """
        Args:
            config: ocr 配置（来自 config.yaml 的 ocr 节点）
            fields_config: 字段关键词配置（来自 config.yaml 的 fields 节点）
        """
        self.engine_name = config.get("engine", "paddleocr")
        self.lang = config.get("lang", "ch")
        self.use_gpu = config.get("use_gpu", False)
        self.use_textline_orientation = config.get("use_textline_orientation", True)
        self.fields_config = fields_config
        self._engine = None
        self._init_engine()

    # ================================================================
    # 初始化
    # ================================================================

    def _init_engine(self):
        """初始化 OCR 引擎。"""
        if self.engine_name == "paddleocr":
            self._init_paddleocr()
        else:
            logger.warning(f"未知 OCR 引擎: {self.engine_name}，尝试 PaddleOCR")
            self._init_paddleocr()

    def _init_paddleocr(self):
        """初始化 PaddleOCR。"""
        try:
            from paddleocr import PaddleOCR
            # PaddleOCR 3.7: 关闭文档预处理（旋转校正/展平），
            # 因为我们传入的是已裁剪对齐的小区域图片
            self._engine = PaddleOCR(
                lang=self.lang,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=self.use_textline_orientation,
            )
            logger.info("PaddleOCR 初始化成功")
        except ImportError:
            logger.warning(
                "PaddleOCR 未安装。请运行:\n"
                "  pip install paddlepaddle paddleocr\n"
                "OCR 功能将以退化模式运行。"
            )
            self._engine = None
        except Exception as e:
            logger.error(f"PaddleOCR 初始化失败: {e}")
            self._engine = None

    # ================================================================
    # 核心 OCR 方法
    # ================================================================

    def ocr_image(self, image) -> List[Tuple]:
        """对整张图片进行 OCR。

        Args:
            image: 图片路径 (str) 或 numpy 数组

        Returns:
            OCR 结果列表，统一格式: [[bbox, (text, confidence)], ...]
            bbox 为 [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
        """
        if self._engine is None:
            logger.warning("OCR 引擎未初始化，返回空结果")
            return []

        try:
            if isinstance(image, str):
                img_path = image
                if not os.path.exists(img_path):
                    logger.error(f"图片不存在: {img_path}")
                    return []
            else:
                # numpy 数组 — PaddleOCR predict() 需要 3 通道 BGR
                if image.ndim == 2:
                    image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                elif image.ndim == 3 and image.shape[2] == 1:
                    image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                img_path = image

            raw_results = self._engine.predict(img_path)

            if not raw_results:
                logger.warning("OCR 未检测到任何文本")
                return []

            return self._parse_predict_results(raw_results)

        except Exception as e:
            logger.error(f"OCR 识别异常: {e}")
            return []

    def _parse_predict_results(self, raw_results: list) -> List[Tuple]:
        """将 PaddleOCR 3.7 predict() 结果转换为统一格式。

        Input dict keys:
          - rec_texts: [str, ...]  识别文本
          - rec_scores: [float, ...]  置信度
          - dt_polys: [ndarray(4,2), ...]  检测框坐标
          - rec_polys: [ndarray(4,2), ...]  识别框坐标

        Returns: [[bbox, (text, confidence)], ...]
        """
        parsed = []
        for page in raw_results:
            if not isinstance(page, dict):
                continue
            texts = page.get("rec_texts", [])
            scores = page.get("rec_scores", [])
            polys = page.get("dt_polys") or page.get("rec_polys", [])

            for i, text in enumerate(texts):
                if not text:
                    continue
                bbox = polys[i].tolist() if i < len(polys) else []
                conf = float(scores[i]) if i < len(scores) else 0.5
                parsed.append([bbox, (text, conf)])

        return parsed

    def ocr_region(self, image_path: str, bbox: tuple) -> List[Tuple]:
        """对指定区域进行 OCR。

        Args:
            image_path: 图片路径
            bbox: (x1, y1, x2, y2) 区域坐标

        Returns:
            该区域内的 OCR 结果
        """
        try:
            img = read_image(image_path)
            x1, y1, x2, y2 = [int(v) for v in bbox]
            h, w = img.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x1 >= x2 or y1 >= y2:
                return []
            region = img[y1:y2, x1:x2]
            return self.ocr_image(region)
        except Exception as e:
            logger.error(f"区域 OCR 失败: {e}")
            return []

    def ocr_image_path(self, image_path: str) -> List[Tuple]:
        """对图片文件路径进行 OCR（便捷方法）。"""
        return self.ocr_image(image_path)

    # ================================================================
    # 字段提取
    # ================================================================

    def extract_all_fields(
        self,
        image_path: str,
        region_bboxes: Optional[Dict[str, tuple]] = None,
    ) -> Dict[str, FieldInfo]:
        """提取所有学生信息字段。

        Args:
            image_path: 答题卡图片路径
            region_bboxes: 各字段的候选区域 bbox，
                           {"school": (x1,y1,x2,y2), ...}
                           为 None 则对整图进行 OCR

        Returns:
            {"school": FieldInfo, "name": FieldInfo, ...}
        """
        logger.info(f"开始提取学生信息字段: {image_path}")

        if region_bboxes:
            # 按区域分别 OCR
            all_ocr = []
            for field_name, bbox in region_bboxes.items():
                results = self.ocr_region(image_path, bbox)
                # 每个 result 附带它所属的字段名
                all_ocr.extend(results)
            ocr_results = all_ocr
        else:
            # 整图 OCR
            ocr_results = self.ocr_image_path(image_path)

        if not ocr_results:
            logger.warning("OCR 无结果，返回空字段")
            return self._empty_fields()

        # 收集所有 OCR 文本
        full_text_lines = self._format_ocr_results(ocr_results)
        full_text = "\n".join(full_text_lines)

        logger.debug(f"OCR 完整文本:\n{full_text}")

        # 提取各字段
        fields = {
            "school":     self._extract_field("school", full_text_lines),
            "name":       self._extract_field("name", full_text_lines),
            "student_id": self._extract_field("student_id", full_text_lines),
            "class_name": self._extract_field("class_name", full_text_lines),
            "subject":    self._extract_field("subject", full_text_lines),
        }
        return fields

    def _extract_field(self, field_name: str, text_lines: List[str]) -> FieldInfo:
        """基于关键词匹配 + 正则表达式提取单个字段。

        策略:
        1. 找到包含关键词的行
        2. 在该行提取目标值（关键词之后的内容）
        3. 如果没有关键词，用正则全文本搜索

        Args:
            field_name: 字段名
            text_lines: OCR 文本行列表

        Returns:
            FieldInfo
        """
        field_cfg = self.fields_config.get(field_name, {})
        keywords = field_cfg.get("keywords", [])
        pattern = field_cfg.get("pattern", "")

        value = ""
        confidence = 0.0
        raw_text = ""

        # 策略 1: 关键词匹配
        for line in text_lines:
            for kw in keywords:
                if kw in line:
                    raw_text = line
                    # 提取关键词之后的内容
                    idx = line.find(kw)
                    suffix = line[idx + len(kw):].strip()
                    # 去除冒号、空格等前缀
                    suffix = suffix.lstrip("：: \t")
                    if suffix:
                        value = suffix
                        confidence = 0.8
                        break
            if value:
                break

        # 策略 2: 正则全文本搜索（如果有关键词但没提取到值）
        if not value and pattern:
            full_text = "\n".join(text_lines)
            m = re.search(pattern, full_text)
            if m:
                value = m.group(0)
                raw_text = full_text
                confidence = 0.6

        return FieldInfo(
            field_name=field_name,
            value=value,
            confidence=confidence,
            raw_ocr_text=raw_text,
        )

    # ================================================================
    # 辅助方法
    # ================================================================

    @staticmethod
    def _format_ocr_results(ocr_results: List) -> List[str]:
        """将 OCR 结果格式化为文本行列表。

        PaddleOCR 格式: [[[x1,y1],[x2,y2],[x3,y3],[x4,y4]], (text, confidence)]
        """
        lines = []
        for item in ocr_results:
            if len(item) >= 2:
                text_info = item[1]
                if isinstance(text_info, (list, tuple)) and len(text_info) >= 2:
                    text = text_info[0]
                elif isinstance(text_info, str):
                    text = text_info
                else:
                    text = str(text_info)
                lines.append(text)
        return lines

    def _empty_fields(self) -> Dict[str, FieldInfo]:
        """返回空字段字典。"""
        return {
            "school":     FieldInfo("school", "", 0.0),
            "name":       FieldInfo("name", "", 0.0),
            "student_id": FieldInfo("student_id", "", 0.0),
            "class_name": FieldInfo("class_name", "", 0.0),
            "subject":    FieldInfo("subject", "", 0.0),
        }

    # ================================================================
    # 选择题相关 OCR
    # ================================================================

    def detect_choice_options(
        self,
        image_path: str,
        region_bbox: Optional[tuple] = None,
    ) -> List[str]:
        """检测选择题区域中的选项文本。

        用于策略二的 OCR 辅助检测。
        检测 A/B/C/D/E/F 等选项标记。

        Args:
            image_path: 图片路径
            region_bbox: 选择题候选区域

        Returns:
            检测到的选项标记列表，如 ["A", "B", "C", "D"]
        """
        if region_bbox:
            results = self.ocr_region(image_path, region_bbox)
        else:
            results = self.ocr_image_path(image_path)

        option_pattern = re.compile(r'^[A-Fa-f]$|^[A-Fa-f][\.\、\s]')
        found_options = set()
        for item in results:
            if len(item) >= 2:
                text_info = item[1]
                text = text_info[0] if isinstance(text_info, (list, tuple)) else str(text_info)
                m = option_pattern.match(text.strip())
                if m:
                    opt = m.group()[0].upper()
                    found_options.add(opt)

        return sorted(found_options)

    def detect_question_numbers(
        self,
        image_path: str,
        region_bbox: Optional[tuple] = None,
    ) -> List[int]:
        """检测题号（连续数字标记）。

        Args:
            image_path: 图片路径
            region_bbox: 候选区域

        Returns:
            检测到的题号列表
        """
        if region_bbox:
            results = self.ocr_region(image_path, region_bbox)
        else:
            results = self.ocr_image_path(image_path)

        numbers = []
        qn_pattern = re.compile(r'^(\d+)[\.\、\s]')
        for item in results:
            if len(item) >= 2:
                text_info = item[1]
                text = text_info[0] if isinstance(text_info, (list, tuple)) else str(text_info)
                m = qn_pattern.match(text.strip())
                if m:
                    numbers.append(int(m.group(1)))

        return sorted(set(numbers))
