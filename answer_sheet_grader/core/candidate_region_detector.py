"""候选区域检测器。

提取粉色/黑色/线条层，检测候选矩形区域。
候选区域不判断题型，只输出 bbox + area + source。
"""

import cv2
import numpy as np
from typing import List, Optional, Tuple
from loguru import logger
from utils.debug_manager import DebugManager


class CandidateRegionDetector:

    def __init__(
        self,
        min_region_area: int = 5000,
        min_rect_aspect: float = 0.3,
        max_rect_aspect: float = 3.0,
        pink_hsv_lower: Tuple[int, int, int] = (140, 20, 180),
        pink_hsv_upper: Tuple[int, int, int] = (170, 255, 255),
        black_v_threshold: int = 80,
        line_min_length_ratio: float = 0.30,
    ):
        self.min_region_area = min_region_area
        self.min_rect_aspect = min_rect_aspect
        self.max_rect_aspect = max_rect_aspect
        self.pink_hsv_lower = pink_hsv_lower
        self.pink_hsv_upper = pink_hsv_upper
        self.black_v_threshold = black_v_threshold
        self.line_min_length_ratio = line_min_length_ratio

    # ================================================================
    # 主入口
    # ================================================================

    def detect(
        self,
        image: np.ndarray,
        debug: Optional[DebugManager] = None,
    ) -> dict:
        """检测归一化图片的候选区域。

        Returns:
            {"regions": [...], "masks": {"pink": ..., "black": ..., "line": ...}}
        """
        h, w = image.shape[:2]
        logger.info(f"候选区域检测: {w}x{h}")

        # 提取三层 mask
        masks = {}
        masks["pink"] = self._extract_pink_mask(image)
        masks["black"] = self._extract_black_mask(image)
        masks["line"] = self._extract_line_mask(image)

        if debug:
            for name, m in masks.items():
                mask_bgr = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
                debug.save_image(f"masks/{name}_mask.png", mask_bgr)

        regions = []

        # 1. 粉色矩形区域
        pink_rects = self._detect_rect_regions(masks["pink"], w, h, "pink_rect")
        regions.extend(pink_rects)

        # 2. 黑色矩形区域
        black_rects = self._detect_rect_regions(masks["black"], w, h, "black_rect")
        regions.extend(black_rects)

        # 3. 大面积空白区域包围的矩形区域
        layout_regions = self._detect_layout_regions(image, w, h)
        regions.extend(layout_regions)

        # 4. 水平分割线
        h_lines = self._detect_horizontal_lines(masks["line"], w, h)
        for i, (x1, y1, x2, y2) in enumerate(h_lines):
            regions.append({
                "region_id": f"p0_r_h_line_{i:03d}",
                "bbox": [x1, y1, x2, y2],
                "area": (x2 - x1) * (y2 - y1),
                "source": "h_line",
            })

        # 去重与合并
        regions = self._deduplicate_regions(regions, w, h)

        # 5. 基于内容的区域分割：用水平线将大区域切分为子区域
        regions = self._split_by_horizontal_lines(regions, masks["line"], w, h)

        # 6. 如果区域太少（<3），尝试基于投影分割
        if len(regions) < 3:
            content_regions = self._detect_content_bands(image, w, h)
            regions.extend(content_regions)
            regions = self._deduplicate_regions(regions, w, h)

        # 统一分配 region_id
        for i, r in enumerate(regions):
            r["region_id"] = f"p0_r{i+1:03d}"

        logger.info(f"检测到 {len(regions)} 个候选区域")

        return {"regions": regions, "masks": masks}

    # ================================================================
    # 三层 mask 提取
    # ================================================================

    def _extract_pink_mask(self, image: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.pink_hsv_lower, self.pink_hsv_upper)
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        return mask

    def _extract_black_mask(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, self.black_v_threshold, 255, cv2.THRESH_BINARY_INV)
        kernel = np.ones((2, 2), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        return mask

    def _extract_line_mask(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY_INV)

        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (50, 1))
        h_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel)

        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 30))
        v_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel)

        return cv2.bitwise_or(h_lines, v_lines)

    # ================================================================
    # 候选区域检测
    # ================================================================

    def _detect_rect_regions(
        self, mask: np.ndarray, w: int, h: int, source: str
    ) -> List[dict]:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        regions = []
        for cnt in contours:
            x, y, rw, rh = cv2.boundingRect(cnt)
            area = rw * rh
            if area < self.min_region_area:
                continue
            aspect = rw / rh if rh > 0 else 0
            if aspect < self.min_rect_aspect or aspect > self.max_rect_aspect:
                continue
            # 排除边缘区域（可能是边缘噪声）
            if x <= 2 or y <= 2 or x + rw >= w - 2 or y + rh >= h - 2:
                continue
            regions.append({
                "region_id": "",
                "bbox": [x, y, x + rw, y + rh],
                "area": area,
                "source": source,
            })
        return regions

    def _detect_layout_regions(
        self, image: np.ndarray, w: int, h: int
    ) -> List[dict]:
        """通过反向思维检测大面积空白包围的区域。"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        regions = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            page_area = w * h
            if area < page_area * 0.05:
                continue
            x, y, rw, rh = cv2.boundingRect(cnt)
            aspect = rw / rh if rh > 0 else 0
            if aspect < 0.2 or aspect > 5.0:
                continue
            regions.append({
                "region_id": "",
                "bbox": [x, y, x + rw, y + rh],
                "area": area,
                "source": "layout",
            })
        return regions

    def _detect_horizontal_lines(
        self, line_mask: np.ndarray, w: int, h: int
    ) -> List[List[int]]:
        min_length = int(w * self.line_min_length_ratio)
        contours, _ = cv2.findContours(line_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        lines = []
        for cnt in contours:
            x, y, rw, rh = cv2.boundingRect(cnt)
            if rw >= min_length and rh <= 5:
                lines.append([x, y, x + rw, y + rh])
        return lines

    # ================================================================
    # 基于水平线的区域分割
    # ================================================================

    def _split_by_horizontal_lines(
        self, regions: List[dict], line_mask: np.ndarray, w: int, h: int,
    ) -> List[dict]:
        """用检测到的水平线将大区域切分为子区域。"""
        # 找水平线的 y 坐标
        contours, _ = cv2.findContours(line_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h_lines_y = []
        for cnt in contours:
            x, y, rw, rh = cv2.boundingRect(cnt)
            if rw > w * 0.3:  # 跨度 > 30% 页面宽
                h_lines_y.append(y + rh // 2)

        if len(h_lines_y) < 1:
            return regions

        h_lines_y = sorted(set(h_lines_y))
        # 合并相近的线
        merged = [h_lines_y[0]]
        for ly in h_lines_y[1:]:
            if ly - merged[-1] > 20:
                merged.append(ly)
            else:
                merged[-1] = (merged[-1] + ly) // 2

        new_regions = []
        for r in regions:
            x1, y1, x2, y2 = r["bbox"]
            region_height = y2 - y1
            if region_height < h * 0.15:
                new_regions.append(r)
                continue

            # 找到穿过此区域的水平线
            cuts = [ly for ly in merged if y1 + 20 < ly < y2 - 20]
            if len(cuts) < 1:
                new_regions.append(r)
                continue

            # 切分
            prev_y = y1
            for ly in cuts:
                if ly - prev_y > 30:
                    new_regions.append({
                        "region_id": "",
                        "bbox": [x1, prev_y, x2, ly],
                        "area": (x2 - x1) * (ly - prev_y),
                        "source": r.get("source", "h_split"),
                    })
                prev_y = ly
            if y2 - prev_y > 30:
                new_regions.append({
                    "region_id": "",
                    "bbox": [x1, prev_y, x2, y2],
                    "area": (x2 - x1) * (y2 - prev_y),
                    "source": r.get("source", "h_split"),
                })

        return new_regions

    def _detect_content_bands(
        self, image: np.ndarray, w: int, h: int,
    ) -> List[dict]:
        """基于水平投影的黑色像素密度，检测内容带。

        在垂直方向上寻找黑色像素密度高的水平带，
        用低谷（空白）作为分割点。
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY_INV)

        # 水平投影（每行的黑色像素密度）
        h_proj = np.sum(binary, axis=1) / 255
        h_mean = np.mean(h_proj)

        # 找到内容带：连续的行其密度 > mean
        in_band = False
        band_start = 0
        bands = []
        min_band_height = h * 0.05  # 最小高度 5%

        for y in range(h):
            if h_proj[y] > h_mean * 0.3 and not in_band:
                in_band = True
                band_start = y
            elif h_proj[y] <= h_mean * 0.3 and in_band:
                in_band = False
                if y - band_start >= min_band_height:
                    bands.append((band_start, y))
        if in_band and h - band_start >= min_band_height:
            bands.append((band_start, h))

        if len(bands) < 2:
            return []

        # 合并相邻的带（间距 < 3% 页面高度）
        merged = [bands[0]]
        for b in bands[1:]:
            gap = b[0] - merged[-1][1]
            if gap < h * 0.03:
                merged[-1] = (merged[-1][0], b[1])
            else:
                merged.append(b)

        if len(merged) < 2:
            return []

        regions = []
        for y1, y2 in merged:
            # 左右留一些 margin
            margin_x = int(w * 0.02)
            regions.append({
                "region_id": "",
                "bbox": [margin_x, max(0, y1 - 3), w - margin_x, min(h, y2 + 3)],
                "area": (w - 2 * margin_x) * (y2 - y1),
                "source": "content_band",
            })

        logger.info(f"基于内容投影检测到 {len(regions)} 个水平带")
        return regions

    # ================================================================
    # 去重与合并
    # ================================================================

    def _deduplicate_regions(
        self, regions: List[dict], w: int, h: int
    ) -> List[dict]:
        """合并高度重叠的候选区域。"""
        if len(regions) <= 1:
            return regions

        # 按面积降序
        regions.sort(key=lambda r: r["area"], reverse=True)
        kept = []

        for r in regions:
            is_dup = False
            for k in kept:
                iou = self._iou(r["bbox"], k["bbox"])
                if iou > 0.7:
                    is_dup = True
                    break
            if not is_dup:
                kept.append(r)

        return kept

    @staticmethod
    def _iou(a: list, b: list) -> float:
        x1 = max(a[0], b[0])
        y1 = max(a[1], b[1])
        x2 = min(a[2], b[2])
        y2 = min(a[3], b[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area_a = (a[2] - a[0]) * (a[3] - a[1])
        area_b = (b[2] - b[0]) * (b[3] - b[1])
        return inter / (area_a + area_b - inter) if (area_a + area_b - inter) > 0 else 0
