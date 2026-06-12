"""选择题区域检测模块。

融合三种策略：
1. MinerU 文本块：检测连续题号
2. OCR 结果：检测题号 + 选项排列
3. OpenCV 轮廓：检测密集选项框群组

最后 merge_detection_results() 融合多种检测结果，去重合并重叠区域。
"""

import re
import cv2
import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple, Dict
from dataclasses import dataclass
from loguru import logger

from utils.image_utils import read_image, save_image, crop_by_bbox, draw_bbox


@dataclass
class ChoiceRegion:
    """选择题候选区域。"""
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    start_number: int                 # 起始题号
    end_number: int                   # 结束题号
    confidence: float                 # 置信度
    source: str                       # 来源: mineru / ocr / opencv
    metadata: dict = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class ChoiceDetector:
    """选择题区域检测器。"""

    def __init__(self, config: dict):
        """
        Args:
            config: choice_detection 配置（来自 config.yaml）
        """
        self.mineru_cfg = config.get("mineru_strategy", {})
        self.ocr_cfg = config.get("ocr_strategy", {})
        self.opencv_cfg = config.get("opencv_strategy", {})
        self.merge_iou = config.get("merge_iou_threshold", 0.3)
        self.expand_margin = config.get("expand_margin", 10)

    # ================================================================
    # 策略一：基于 MinerU 文本块
    # ================================================================

    def detect_by_mineru_blocks(self, parse_result: dict) -> List[ChoiceRegion]:
        """从 MinerU 文本块中检测连续题号。

        判定逻辑：
        - 如果一个 block 中出现连续题号（如 "1. 2. 3." → 至少 min_consecutive_numbers 个）
        - 将整个 block 视为选择题候选区域

        Args:
            parse_result: MinerU JSON dict

        Returns:
            ChoiceRegion 列表
        """
        from core.mineru_parser import MineruParser

        if parse_result is None:
            return []

        min_consecutive = self.mineru_cfg.get("min_consecutive_numbers", 3)
        qn_patterns = self.mineru_cfg.get("question_number_patterns", [r'\d+[\.\、\s]'])

        blocks = MineruParser.extract_all_blocks(parse_result)
        if not blocks:
            logger.debug("策略一: 无 MinerU blocks")
            return []

        regions: List[ChoiceRegion] = []
        compiled_patterns = [re.compile(p) for p in qn_patterns]

        for block in blocks:
            text = block.get("text") or ""
            if not text.strip():
                continue

            # 提取文本中所有题号
            numbers = []
            for pattern in compiled_patterns:
                for m in pattern.finditer(text):
                    num_str = re.sub(r'[^\d]', '', m.group())
                    if num_str.isdigit():
                        numbers.append(int(num_str))

            if not numbers:
                continue

            # 判断连号
            numbers = sorted(set(numbers))
            consecutive_count = self._count_consecutive(numbers)

            if consecutive_count >= min_consecutive:
                bbox = MineruParser.get_bbox_from_block(block)
                if bbox is None:
                    continue

                x1, y1, x2, y2 = [int(v) for v in bbox]
                region = ChoiceRegion(
                    bbox=(x1, y1, x2, y2),
                    start_number=numbers[0],
                    end_number=numbers[-1],
                    confidence=0.7,
                    source="mineru",
                    metadata={"block_type": block.get("type", ""), "numbers": numbers},
                )
                regions.append(region)
                logger.debug(
                    f"策略一: 检测到选择题区域 "
                    f"({numbers[0]}-{numbers[-1]}, {consecutive_count}连号)"
                )

        logger.info(f"策略一 (MinerU): 检测到 {len(regions)} 个选择题区域")
        return regions

    # ================================================================
    # 策略二：基于 OCR 结果
    # ================================================================

    def detect_by_ocr(
        self,
        ocr_results: list,
        image_shape: Optional[Tuple[int, int]] = None,
    ) -> List[ChoiceRegion]:
        """从 OCR 结果中检测选择题区域。

        判定逻辑：
        - 检测题号 + 选项（A/B/C/D/E/F）
        - 如果同一区域出现 min_question_count 个以上题号，
          且伴随选项标记，则判定为选择题区域

        Args:
            ocr_results: OCR 原始结果 (PaddleOCR 格式)
            image_shape: (H, W) 可选

        Returns:
            ChoiceRegion 列表
        """
        if not ocr_results:
            logger.debug("策略二: 无 OCR 结果")
            return []

        min_qc = self.ocr_cfg.get("min_question_count", 3)

        # 分类 OCR 文本：题号 vs 选项 vs 其他
        qn_pattern = re.compile(r'^(\d+)[\.\、\s\)]')
        opt_pattern = re.compile(r'^[A-Fa-f][\.\、\s\)]?$')

        qn_items = []  # (number, bbox)
        opt_items = []  # (option_label, bbox)

        for item in ocr_results:
            if len(item) < 2:
                continue
            bbox = item[0]
            text_info = item[1]
            text = text_info[0] if isinstance(text_info, (list, tuple)) else str(text_info)
            text = text.strip()

            # 计算 bbox
            if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
                pts = np.array(bbox, dtype=np.float32)
                x1, y1 = pts.min(axis=0)
                x2, y2 = pts.max(axis=0)
                rect = (int(x1), int(y1), int(x2), int(y2))
            else:
                continue

            m_qn = qn_pattern.match(text)
            if m_qn:
                qn_items.append((int(m_qn.group(1)), rect))

            m_opt = opt_pattern.match(text)
            if m_opt:
                opt_items.append((text[0].upper(), rect))

        if len(qn_items) < min_qc:
            return []

        # 将题号和选项合并为区域
        regions = self._cluster_qn_opt_regions(qn_items, opt_items)
        logger.info(f"策略二 (OCR): 检测到 {len(regions)} 个选择题区域")

        return regions

    # ================================================================
    # 策略三：基于 OpenCV 轮廓
    # ================================================================

    def detect_by_opencv(self, image_path: str) -> List[ChoiceRegion]:
        """基于 OpenCV 轮廓检测密集选项框群组。

        步骤:
        1. 灰度化 → 二值化
        2. 轮廓检测
        3. 按圆形度/面积筛选候选选项框
        4. 聚类判断是否存在密集选项框群组
        5. 按行聚类形成题目区域

        Args:
            image_path: 答题卡图片路径

        Returns:
            ChoiceRegion 列表
        """
        min_bubbles = self.opencv_cfg.get("min_bubble_count", 4)
        cluster_tol = self.opencv_cfg.get("bubble_cluster_tolerance", 50)

        try:
            img = read_image(image_path)
        except Exception as e:
            logger.error(f"OpenCV 策略: 读取图片失败: {e}")
            return []

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 增强 + 二值化
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # 轮廓检测
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # 筛选候选框（圆形或矩形填涂框）
        candidates = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 30 or area > 3000:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            aspect_ratio = w / h if h > 0 else 0
            if aspect_ratio < 0.3 or aspect_ratio > 3.0:
                continue

            # 圆形度
            perimeter = cv2.arcLength(cnt, True)
            if perimeter == 0:
                continue
            circularity = 4 * np.pi * area / (perimeter * perimeter)

            candidates.append({
                "bbox": (x, y, x + w, y + h),
                "center": (x + w // 2, y + h // 2),
                "area": area,
                "circularity": circularity,
            })

        if len(candidates) < min_bubbles:
            logger.debug(f"策略三: 候选框不足 ({len(candidates)} < {min_bubbles})")
            return []

        # 按 Y 坐标聚类（同一行）
        candidates.sort(key=lambda c: c["center"][1])
        rows = self._cluster_by_y(candidates, cluster_tol)

        # 判断是否存在密集选择题群组
        regions = []
        for row in rows:
            if len(row) >= min_bubbles:
                row.sort(key=lambda c: c["center"][0])
                xs = [c["bbox"][0] for c in row]
                ys = [c["bbox"][1] for c in row]
                xe = [c["bbox"][2] for c in row]
                ye = [c["bbox"][3] for c in row]
                region = ChoiceRegion(
                    bbox=(min(xs) - 10, min(ys) - 10, max(xe) + 10, max(ye) + 10),
                    start_number=1,
                    end_number=len(row),
                    confidence=0.5,
                    source="opencv",
                    metadata={"bubble_count": len(row)},
                )
                regions.append(region)

        logger.info(f"策略三 (OpenCV): 检测到 {len(regions)} 个选择题区域")
        return regions

    # ================================================================
    # 融合
    # ================================================================

    def merge_detection_results(
        self,
        mineru_regions: List[ChoiceRegion],
        ocr_regions: List[ChoiceRegion],
        opencv_regions: List[ChoiceRegion],
    ) -> List[ChoiceRegion]:
        """融合三种策略的检测结果。

        策略:
        1. 合并所有 region
        2. 按 IoU 去重（IoU > merge_iou_threshold → 保留置信度最高的）
        3. 按起始题号排序
        """
        all_regions = []
        for r_list in [mineru_regions, ocr_regions, opencv_regions]:
            all_regions.extend(r_list)

        if not all_regions:
            logger.warning("所有策略均未检测到选择题区域")
            return []

        logger.info(f"融合前共 {len(all_regions)} 个候选区域")

        # IoU 去重
        merged = self._nms_regions(all_regions, self.merge_iou)

        # 按起始题号排序
        merged.sort(key=lambda r: (r.bbox[1], r.bbox[0]))  # 先按 Y 再按 X

        logger.info(f"融合后共 {len(merged)} 个选择题区域")
        for i, r in enumerate(merged):
            logger.debug(
                f"  区域 {i+1}: bbox={r.bbox}, "
                f"题号={r.start_number}-{r.end_number}, "
                f"来源={r.source}, conf={r.confidence:.2f}"
            )

        return merged

    # ================================================================
    # 可视化
    # ================================================================

    def visualize_regions(
        self,
        image_path: str,
        regions: List[ChoiceRegion],
        output_path: str,
    ) -> str:
        """在图片上绘制选择题区域。"""
        img = read_image(image_path)
        vis = img.copy()

        colors = {
            "mineru": (0, 255, 0),
            "ocr": (255, 0, 0),
            "opencv": (0, 0, 255),
        }

        for i, r in enumerate(regions):
            color = colors.get(r.source, (128, 128, 128))
            label = f"Q{r.start_number}-{r.end_number} ({r.source})"
            draw_bbox(vis, r.bbox, color=color, thickness=2, label=label)

        save_image(vis, output_path)
        logger.info(f"选择题区域可视化已保存: {output_path}")
        return output_path

    # ================================================================
    # 辅助方法
    # ================================================================

    @staticmethod
    def _count_consecutive(numbers: List[int]) -> int:
        """计算连续序列的最大长度。"""
        if not numbers:
            return 0
        numbers = sorted(set(numbers))
        max_len = 1
        cur_len = 1
        for i in range(1, len(numbers)):
            if numbers[i] == numbers[i - 1] + 1:
                cur_len += 1
                max_len = max(max_len, cur_len)
            else:
                cur_len = 1
        return max_len

    @staticmethod
    def _cluster_by_y(candidates: list, tolerance: int) -> List[list]:
        """按 Y 坐标聚类。"""
        if not candidates:
            return []
        candidates = sorted(candidates, key=lambda c: c["center"][1])
        rows = []
        current_row = [candidates[0]]
        for c in candidates[1:]:
            if abs(c["center"][1] - current_row[-1]["center"][1]) <= tolerance:
                current_row.append(c)
            else:
                rows.append(current_row)
                current_row = [c]
        rows.append(current_row)
        return rows

    def _cluster_qn_opt_regions(
        self,
        qn_items: List[Tuple[int, tuple]],
        opt_items: List[Tuple[str, tuple]],
    ) -> List[ChoiceRegion]:
        """将题号和选项聚类为选择题区域。"""
        if not qn_items:
            return []

        regions = []
        # 将空间邻近的题号+选项归为同一区域
        # 简单策略: 按题号 bbox 聚类
        all_items = [(n, bbox) for n, bbox in qn_items]
        all_items.sort(key=lambda x: (x[1][1], x[1][0]))  # Y -> X

        # 按行聚类
        row_groups = []
        current_row = [all_items[0]]
        for item in all_items[1:]:
            prev_y_center = (current_row[-1][1][1] + current_row[-1][1][3]) / 2
            cur_y_center = (item[1][1] + item[1][3]) / 2
            if abs(cur_y_center - prev_y_center) < 30:
                current_row.append(item)
            else:
                row_groups.append(current_row)
                current_row = [item]
        row_groups.append(current_row)

        for row in row_groups:
            if len(row) < self.ocr_cfg.get("min_question_count", 3):
                continue
            numbers = [n for n, _ in row]
            bboxes = [b for _, b in row]
            xs = [b[0] for b in bboxes]
            ys = [b[1] for b in bboxes]
            xe = [b[2] for b in bboxes]
            ye = [b[3] for b in bboxes]
            region = ChoiceRegion(
                bbox=(min(xs) - 5, min(ys) - 5, max(xe) + 5, max(ye) + 5),
                start_number=min(numbers),
                end_number=max(numbers),
                confidence=0.6,
                source="ocr",
                metadata={"question_count": len(row), "numbers": numbers},
            )
            regions.append(region)

        return regions

    @staticmethod
    def _compute_iou(bbox_a: tuple, bbox_b: tuple) -> float:
        """计算两个 bbox 的 IoU。"""
        xa1, ya1, xa2, ya2 = bbox_a
        xb1, yb1, xb2, yb2 = bbox_b

        xi1 = max(xa1, xb1)
        yi1 = max(ya1, yb1)
        xi2 = min(xa2, xb2)
        yi2 = min(ya2, yb2)

        inter_w = max(0, xi2 - xi1)
        inter_h = max(0, yi2 - yi1)
        inter_area = inter_w * inter_h

        area_a = (xa2 - xa1) * (ya2 - ya1)
        area_b = (xb2 - xb1) * (yb2 - yb1)
        union = area_a + area_b - inter_area

        return inter_area / union if union > 0 else 0.0

    def _nms_regions(
        self,
        regions: List[ChoiceRegion],
        iou_threshold: float,
    ) -> List[ChoiceRegion]:
        """对 ChoiceRegion 列表进行 IoU NMS 去重。"""
        if not regions:
            return []

        # 按置信度降序
        regions = sorted(regions, key=lambda r: r.confidence, reverse=True)
        kept = []

        for r in regions:
            overlap = False
            for k in kept:
                if self._compute_iou(r.bbox, k.bbox) > iou_threshold:
                    overlap = True
                    break
            if not overlap:
                kept.append(r)

        return kept
