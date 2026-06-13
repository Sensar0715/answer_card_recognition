"""区域特征提取器。

对每个候选区域提取视觉特征、OCR 特征和结构特征。
"""

import cv2
import numpy as np
import re
from typing import Optional, List, Tuple
from loguru import logger
from utils.debug_manager import DebugManager


class RegionFeatureExtractor:

    def __init__(self, ocr_recognizer=None):
        self.ocr = ocr_recognizer
        # 关键词列表
        self.field_label_words = ["班级", "姓名", "座位号", "准考证号", "考场号", "考生号"]
        self.title_words = ["选择题", "填空题", "解答题", "非选择题", "作文", "写作"]
        self.option_letters = list("ABCDEFGH")
        self.barcode_words = ["贴条形码区"]
        self.score_pattern = re.compile(r'(\d+)\s*分|满分\s*(\d+)')

    # ================================================================
    # 主入口
    # ================================================================

    def extract(
        self,
        image: np.ndarray,
        regions: List[dict],
        debug: Optional[DebugManager] = None,
    ) -> List[dict]:
        """为每个候选区域提取特征。"""
        logger.info(f"提取 {len(regions)} 个区域的特征")
        features_list = []

        for i, region in enumerate(regions):
            bbox = region["bbox"]
            x1, y1, x2, y2 = bbox
            roi = image[y1:y2, x1:x2]

            features = {
                "region_id": region["region_id"],
                "bbox": bbox,
                "source": region.get("source", ""),
                **self._extract_visual_features(roi, x2 - x1, y2 - y1),
                **self._extract_ocr_features(roi),
                **self._extract_structural_features(roi, image, bbox),
            }
            features_list.append(features)

        logger.info(f"特征提取完成: {len(features_list)} 个区域")
        return features_list

    # ================================================================
    # 视觉特征
    # ================================================================

    def _extract_visual_features(
        self, roi: np.ndarray, w: int, h: int
    ) -> dict:
        area = w * h
        aspect = w / h if h > 0 else 0

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, black_bin = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY_INV)
        black_density = cv2.countNonZero(black_bin) / area if area > 0 else 0

        # 白色空白率
        white_pixels = (gray > 240).sum()
        blank_ratio = white_pixels / area if area > 0 else 0

        # 粉色密度
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        pink_mask = cv2.inRange(hsv, (140, 20, 180), (170, 255, 255))
        pink_density = cv2.countNonZero(pink_mask) / area if area > 0 else 0

        # 横线/竖线检测
        h_lines = self._count_horizontal_lines(black_bin, w)
        v_lines = self._count_vertical_lines(black_bin, h)

        # 小矩形数量（选项框）
        small_rects = self._count_small_rects(black_bin, w, h)

        # 网格密度
        grid_density = self._estimate_grid_density(gray, w, h)

        return {
            "area": area,
            "width": w,
            "height": h,
            "aspect_ratio": round(aspect, 4),
            "black_density": round(black_density, 4),
            "pink_density": round(pink_density, 4),
            "blank_ratio": round(blank_ratio, 4),
            "horizontal_lines": h_lines,
            "vertical_lines": v_lines,
            "small_rect_count": small_rects,
            "grid_density": round(grid_density, 4),
        }

    def _count_horizontal_lines(self, binary: np.ndarray, w: int) -> int:
        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(10, w // 10), 1))
        h_opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel)
        contours, _ = cv2.findContours(h_opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return sum(1 for c in contours if cv2.boundingRect(c)[2] > w * 0.2)

    def _count_vertical_lines(self, binary: np.ndarray, h: int) -> int:
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(10, h // 10)))
        v_opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel)
        contours, _ = cv2.findContours(v_opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return sum(1 for c in contours if cv2.boundingRect(c)[3] > h * 0.2)

    def _count_small_rects(self, binary: np.ndarray, w: int, h: int) -> int:
        inverted = cv2.bitwise_not(binary)
        contours, _ = cv2.findContours(inverted, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        count = 0
        for cnt in contours:
            rx, ry, rw, rh = cv2.boundingRect(cnt)
            if 5 < rw < w * 0.15 and 5 < rh < h * 0.15:
                peri = cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
                if len(approx) == 4:
                    count += 1
        return count

    def _estimate_grid_density(self, gray: np.ndarray, w: int, h: int) -> float:
        """估算网格密度：横线和竖线交点密度。"""
        edges = cv2.Canny(gray, 50, 150)
        # 统计有边缘的像素比例
        edge_density = cv2.countNonZero(edges) / (w * h) if w * h > 0 else 0
        return edge_density * 2  # 缩放以便区分

    # ================================================================
    # OCR 特征
    # ================================================================

    def _extract_ocr_features(self, roi: np.ndarray) -> dict:
        features = {
            "has_class_label": False,
            "has_name_label": False,
            "has_seat_label": False,
            "has_admission_label": False,
            "has_exam_room_label": False,
            "has_choice_title": False,
            "has_fill_blank_title": False,
            "has_subjective_title": False,
            "has_barcode_text": False,
            "question_numbers": [],
            "question_number_count": 0,
            "consecutive_question_count": 0,
            "option_letters_found": [],
            "option_density": 0.0,
            "score_mentions": [],
            "has_score_text": False,
            "ocr_text_snippet": "",
        }

        if self.ocr is None:
            return features

        try:
            results = self.ocr.ocr_image(roi)
        except Exception:
            return features

        if not results:
            return features

        all_texts = []
        q_numbers = []
        opts_found = set()

        for item in results:
            if len(item) < 2:
                continue
            text_info = item[1]
            text = text_info[0] if isinstance(text_info, (list, tuple)) else str(text_info)
            all_texts.append(text)

            # 学生信息关键词
            if "班级" in text:
                features["has_class_label"] = True
            if "姓名" in text:
                features["has_name_label"] = True
            if "座位号" in text:
                features["has_seat_label"] = True
            if "准考证号" in text or "考生号" in text:
                features["has_admission_label"] = True
            if "考场号" in text:
                features["has_exam_room_label"] = True

            # 标题
            if any(t in text for t in ["选择题", "单选题", "多选题"]):
                features["has_choice_title"] = True
            if "填空题" in text:
                features["has_fill_blank_title"] = True
            if "解答题" in text or "非选择题" in text:
                features["has_subjective_title"] = True

            # 条形码
            if "贴条形码区" in text:
                features["has_barcode_text"] = True

            # 题号
            m = re.match(r'^(\d{1,2})\b', text.strip())
            if m:
                num = int(m.group(1))
                if 1 <= num <= 60:
                    q_numbers.append(num)

            # 选项字母
            for c in text:
                if c.upper() in self.option_letters:
                    opts_found.add(c.upper())

            # 分数
            sm = self.score_pattern.search(text)
            if sm:
                score_val = sm.group(1) or sm.group(2)
                features["score_mentions"].append(int(score_val))

        features["ocr_text_snippet"] = " | ".join(all_texts[:30])
        features["has_score_text"] = len(features["score_mentions"]) > 0
        features["question_numbers"] = sorted(set(q_numbers))
        features["question_number_count"] = len(q_numbers)
        features["option_letters_found"] = sorted(opts_found)
        features["option_density"] = round(len(opts_found) / max(1, len(all_texts)), 4)
        features["consecutive_question_count"] = self._max_consecutive(q_numbers)

        return features

    @staticmethod
    def _max_consecutive(nums: List[int]) -> int:
        if not nums:
            return 0
        nums = sorted(set(nums))
        best = cur = 1
        for i in range(1, len(nums)):
            if nums[i] == nums[i - 1] + 1:
                cur += 1
                best = max(best, cur)
            else:
                cur = 1
        return best

    # ================================================================
    # 结构特征
    # ================================================================

    def _extract_structural_features(
        self, roi: np.ndarray, full_image: np.ndarray, bbox: List[int],
    ) -> dict:
        h, w = roi.shape[:2]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        # 检测连续数字格
        digit_cell_count = self._detect_contiguous_digit_cells(gray, w, h)

        # 作文格行列估算
        grid_rows, grid_cols = self._detect_grid_structure(gray, w, h)

        # 大矩形框
        large_boxes = self._detect_large_boxes(roi, w, h)

        # 大面积空白
        is_large_blank = (gray > 240).sum() / (w * h) > 0.7 if w * h > 0 else False

        return {
            "digit_cell_count": digit_cell_count,
            "composition_grid_rows": grid_rows,
            "composition_grid_cols": grid_cols,
            "large_box_count": large_boxes,
            "is_large_blank": is_large_blank,
            "has_score_text": False,  # 会在 OCR 中覆盖
        }

    def _detect_contiguous_digit_cells(
        self, gray: np.ndarray, w: int, h: int
    ) -> int:
        """检测同行等间距小矩形（数字格）。"""
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        cells = []
        for cnt in contours:
            rx, ry, rw, rh = cv2.boundingRect(cnt)
            # 小矩形：宽高比接近 1，大小适中
            if 5 < rw < w * 0.1 and 5 < rh < h * 0.3:
                ar = rw / rh if rh > 0 else 0
                if 0.5 < ar < 2.0:
                    cells.append((rx, ry, rw, rh))

        # 检测同 y 行上等间距的 cell
        if len(cells) < 3:
            return 0

        # 按 y 聚类
        cells.sort(key=lambda c: c[1])
        clusters = []
        cur_cluster = [cells[0]]
        for c in cells[1:]:
            if abs(c[1] - cur_cluster[0][1]) < 15:
                cur_cluster.append(c)
            else:
                if len(cur_cluster) >= 3:
                    clusters.append(cur_cluster)
                cur_cluster = [c]
        if len(cur_cluster) >= 3:
            clusters.append(cur_cluster)

        return max((len(c) for c in clusters), default=0)

    def _detect_grid_structure(self, gray: np.ndarray, w: int, h: int) -> Tuple[int, int]:
        """估算作文格的行列数。"""
        edges = cv2.Canny(gray, 50, 150)

        # 水平线投影找行
        h_proj = np.sum(edges, axis=1)
        h_thresh = np.mean(h_proj) * 1.5
        row_peaks = np.where(h_proj > h_thresh)[0]
        rows = len(self._cluster_1d(row_peaks, min_gap=5))

        # 垂直线投影找列
        v_proj = np.sum(edges, axis=0)
        v_thresh = np.mean(v_proj) * 1.5
        col_peaks = np.where(v_proj > v_thresh)[0]
        cols = len(self._cluster_1d(col_peaks, min_gap=5))

        return rows, cols

    @staticmethod
    def _cluster_1d(points: np.ndarray, min_gap: int = 5) -> list:
        if len(points) == 0:
            return []
        points = sorted(set(points))
        clusters = [[points[0]]]
        for p in points[1:]:
            if p - clusters[-1][-1] <= min_gap:
                clusters[-1].append(p)
            else:
                clusters.append([p])
        return clusters

    def _detect_large_boxes(self, roi: np.ndarray, w: int, h: int) -> int:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        count = 0
        for cnt in contours:
            rx, ry, rw, rh = cv2.boundingRect(cnt)
            if rw > w * 0.3 and rh > h * 0.3:
                peri = cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
                if len(approx) >= 4:
                    count += 1
        return count
