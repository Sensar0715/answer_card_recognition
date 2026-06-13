"""作文格区域解析器。

检测网格、数行列、保存作文区信息。
"""

import cv2
import numpy as np
from typing import Optional, List, Dict, Tuple
from loguru import logger
from utils.debug_manager import DebugManager
from utils.image_utils import crop_by_bbox, draw_bbox


class CompositionGridParser:

    def __init__(self):
        pass

    # ================================================================
    # 主入口
    # ================================================================

    def parse(
        self,
        image: np.ndarray,
        classified_regions: List[dict],
        grammar_matches: List[dict],
        debug: Optional[DebugManager] = None,
    ) -> List[dict]:
        """解析所有 type=composition_grid 的区域。"""
        logger.info("开始解析作文格区域")
        all_results = []

        cg_regions = [r for r in classified_regions if r["type"] == "composition_grid"]
        if not cg_regions:
            logger.info("未找到作文格区域")
            return all_results

        match_map = {m["region_id"]: m for m in grammar_matches}

        for region in cg_regions:
            rid = region["region_id"]
            bbox = region["bbox"]
            match = match_map.get(rid, {})
            scores_detail = match.get("scores", {}).get("composition_grid", {})

            logger.info(f"  作文格区域 {rid}: bbox={bbox}")

            try:
                roi = crop_by_bbox(image, tuple(bbox), margin=0)
            except Exception:
                logger.warning(f"  无法裁剪区域 {rid}")
                continue

            grid_info = self._analyze_grid(roi)

            if debug:
                overlay = self._draw_grid_overlay(image, region, grid_info, bbox, roi)
                debug.save_image(f"overlays/composition_grid_overlay.png", overlay)

            all_results.append({
                "region_id": rid,
                "bbox": bbox,
                "type": "composition_grid",
                "grid_info": grid_info,
                "grammar_details": scores_detail,
            })

        logger.info(f"作文格解析完成: {len(all_results)} 个区域")
        return all_results

    # ================================================================
    # 网格分析
    # ================================================================

    def _analyze_grid(self, roi: np.ndarray) -> dict:
        """分析作文格网格。"""
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        # 二值化
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # 检测水平线
        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (50, 1))
        h_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel)
        h_contours, _ = cv2.findContours(h_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # 检测竖直线
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 50))
        v_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel)
        v_contours, _ = cv2.findContours(v_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # 统计有效横线和竖线
        h_count = sum(1 for c in h_contours
                      if cv2.boundingRect(c)[2] > roi.shape[1] * 0.3)
        v_count = sum(1 for c in v_contours
                      if cv2.boundingRect(c)[3] > roi.shape[0] * 0.3)

        # 网格密度
        grid_density = 0.0
        if roi.shape[0] > 0 and roi.shape[1] > 0:
            total = roi.shape[0] * roi.shape[1]
            grid_pixels = cv2.countNonZero(binary)
            grid_density = grid_pixels / total if total > 0 else 0.0

        # 估算格子大小
        cell_size = self._estimate_cell_size(roi, h_contours, v_contours)

        return {
            "rows": h_count,
            "cols": v_count,
            "grid_density": round(grid_density, 4),
            "estimated_cell_size": cell_size,
            "total_cells": h_count * v_count,
        }

    def _estimate_cell_size(
        self, roi: np.ndarray, h_contours: list, v_contours: list,
    ) -> Tuple[int, int]:
        """估算格子大小。"""
        h_heights = []
        for cnt in h_contours:
            _, _, _, ch = cv2.boundingRect(cnt)
            if 1 <= ch <= 5:
                h_heights.append(ch)
        v_widths = []
        for cnt in v_contours:
            _, _, cw, _ = cv2.boundingRect(cnt)
            if 1 <= cw <= 5:
                v_widths.append(cw)

        # 用间距估算
        avg_h = 0
        avg_w = 0
        if h_contours:
            h_ys = sorted([cv2.boundingRect(c)[1] for c in h_contours])
            if len(h_ys) >= 2:
                gaps = [h_ys[i + 1] - h_ys[i] for i in range(len(h_ys) - 1)]
                avg_h = int(np.median(gaps)) if gaps else 0
        if v_contours:
            v_xs = sorted([cv2.boundingRect(c)[0] for c in v_contours])
            if len(v_xs) >= 2:
                gaps = [v_xs[i + 1] - v_xs[i] for i in range(len(v_xs) - 1)]
                avg_w = int(np.median(gaps)) if gaps else 0

        return (avg_w, avg_h)

    def _draw_grid_overlay(
        self, image: np.ndarray, region: dict, grid_info: dict,
        r_bbox: List[int], roi: np.ndarray,
    ) -> np.ndarray:
        vis = image.copy()
        draw_bbox(vis, tuple(r_bbox), color=(255, 0, 255), thickness=2, label="COMPOSITION_GRID")

        rx1, ry1 = r_bbox[0], r_bbox[1]
        info = grid_info
        cv2.putText(vis,
                    f"Grid: {info['rows']}r x {info['cols']}c, density={info['grid_density']:.3f}",
                    (rx1, ry1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 0, 255), 1)
        return vis
