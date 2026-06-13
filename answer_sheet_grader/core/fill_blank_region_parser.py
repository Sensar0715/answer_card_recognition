"""填空题区域解析器。

检测题号+横线，按"题号+横线"分组，切割每题。
"""

import cv2
import numpy as np
from typing import Optional, List, Dict, Tuple
from loguru import logger
from utils.debug_manager import DebugManager
from utils.image_utils import crop_by_bbox, draw_bbox


class FillBlankRegionParser:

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
        """解析所有 type=fill_blank 的区域。"""
        logger.info("开始解析填空题区域")
        all_results = []

        fb_regions = [r for r in classified_regions if r["type"] == "fill_blank"]
        if not fb_regions:
            logger.info("未找到填空题区域")
            return all_results

        match_map = {m["region_id"]: m for m in grammar_matches}

        for region in fb_regions:
            rid = region["region_id"]
            bbox = region["bbox"]
            match = match_map.get(rid, {})
            scores_detail = match.get("scores", {}).get("fill_blank", {})

            logger.info(f"  填空题区域 {rid}: bbox={bbox}")

            try:
                roi = crop_by_bbox(image, tuple(bbox), margin=0)
            except Exception:
                logger.warning(f"  无法裁剪区域 {rid}")
                continue

            # 在区域内检测题号和横线
            questions = self._detect_fill_blank_questions(roi, bbox[0], bbox[1])

            if debug and questions:
                overlay = self._draw_fill_blank_overlay(image, region, questions, bbox)
                debug.save_image(f"overlays/fill_blank_overlay.png", overlay)
                for q in questions:
                    if q.get("crop_path"):
                        crop_img = cv2.imread(q["crop_path"])
                        if crop_img is not None:
                            debug.save_image(
                                f"cropped/fill_blank/Q{q['question_number']}.png",
                                crop_img,
                            )

            all_results.append({
                "region_id": rid,
                "bbox": bbox,
                "type": "fill_blank",
                "questions": questions,
                "grammar_details": scores_detail,
            })

        total_q = sum(len(r["questions"]) for r in all_results)
        logger.info(f"填空题解析完成: {len(all_results)} 个区域, {total_q} 道题")
        return all_results

    # ================================================================
    # 题号 + 横线检测
    # ================================================================

    def _detect_fill_blank_questions(
        self, roi: np.ndarray, offset_x: int, offset_y: int,
    ) -> List[dict]:
        """在 ROI 内检测题号与对应横线。"""
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]

        # 检测横线
        edges = cv2.Canny(gray, 50, 150)
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
        h_lines = cv2.morphologyEx(edges, cv2.MORPH_OPEN, horizontal_kernel)

        # 找到横线 contours
        line_contours, _ = cv2.findContours(h_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        lines = []
        for cnt in line_contours:
            x, y, lw, lh = cv2.boundingRect(cnt)
            if lw > 30 and lh < 5:
                lines.append((x, y, x + lw, y + lh))

        if not lines:
            return []

        # OCR 检测题号（简化：寻找行首的数字标记）
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # 找到可能的题号区域（靠左的小矩形）
        question_spots = []
        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            if x < w * 0.3 and 10 < cw < 80 and 8 < ch < 40:
                ar = cw / ch if ch > 0 else 0
                if 0.3 < ar < 3.0:
                    question_spots.append((x, y, cw, ch))

        # 按 y 聚类题号和横线
        lines_sorted = sorted(lines, key=lambda l: l[1])
        spots_sorted = sorted(question_spots, key=lambda s: s[1])

        # 配对：每个横线组配最近的题号
        questions = []
        q_num = 1
        line_clusters = self._cluster_by_y(lines_sorted, 25)

        for cluster in line_clusters:
            cy = sum(l[1] for l in cluster) / len(cluster)
            # 找最近的题号
            best_spot = None
            for spot in spots_sorted:
                sy = spot[1] + spot[3] / 2
                if abs(sy - cy) < 30:
                    best_spot = spot
                    break

            qn_text = f"Q{q_num}" if best_spot is None else ""
            q_num += 1

            # 计算该题区域 bbox
            min_x = min(l[0] for l in cluster)
            min_y = min(l[1] for l in cluster) - 10
            max_x = max(l[2] for l in cluster)
            max_y = max(l[3] for l in cluster) + 10

            if best_spot:
                min_y = min(min_y, best_spot[1] - 4)
                min_x = min(min_x, best_spot[0])

            questions.append({
                "question_number": qn_text,
                "question_bbox": [min_x + offset_x, min_y + offset_y,
                                  max_x + offset_x, max_y + offset_y],
                "lines": [[l[0] + offset_x, l[1] + offset_y,
                           l[2] + offset_x, l[3] + offset_y] for l in cluster],
                "line_count": len(cluster),
            })

        return questions

    # ================================================================
    # 辅助
    # ================================================================

    @staticmethod
    def _cluster_by_y(items, threshold):
        if not items:
            return []
        items_sorted = sorted(items, key=lambda x: x[1])
        clusters = [[items_sorted[0]]]
        for item in items_sorted[1:]:
            if abs(item[1] - clusters[-1][0][1]) < threshold:
                clusters[-1].append(item)
            else:
                clusters.append([item])
        return clusters

    def _draw_fill_blank_overlay(
        self, image: np.ndarray, region: dict, questions: List[dict], r_bbox: List[int],
    ) -> np.ndarray:
        vis = image.copy()
        x1, y1, x2, y2 = r_bbox
        draw_bbox(vis, tuple(r_bbox), color=(255, 255, 0), thickness=2, label="FILL_BLANK")
        for q in questions:
            qb = q.get("question_bbox")
            if qb:
                draw_bbox(vis, tuple(qb), color=(0, 255, 0), thickness=1,
                          label=f"Q{q['question_number']}")
            for line_bbox in q.get("lines", []):
                draw_bbox(vis, tuple(line_bbox), color=(0, 165, 255), thickness=1)
        return vis
