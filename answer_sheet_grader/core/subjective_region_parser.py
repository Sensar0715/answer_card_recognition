"""解答题区域解析器。

检测大题号、分数标注、分割线，切割每道解答题区域。
支持跨页。
"""

import cv2
import numpy as np
from typing import Optional, List, Dict, Tuple
from loguru import logger
from utils.debug_manager import DebugManager
from utils.image_utils import crop_by_bbox, draw_bbox


class SubjectiveRegionParser:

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
        """解析所有 type=subjective 的区域。"""
        logger.info("开始解析解答题区域")
        all_results = []

        subj_regions = [r for r in classified_regions if r["type"] == "subjective"]
        if not subj_regions:
            logger.info("未找到解答题区域")
            return all_results

        match_map = {m["region_id"]: m for m in grammar_matches}

        for region in subj_regions:
            rid = region["region_id"]
            bbox = region["bbox"]
            match = match_map.get(rid, {})
            scores_detail = match.get("scores", {}).get("subjective", {})

            logger.info(f"  解答题区域 {rid}: bbox={bbox}")

            try:
                roi = crop_by_bbox(image, tuple(bbox), margin=0)
            except Exception:
                logger.warning(f"  无法裁剪区域 {rid}")
                continue

            questions = self._segment_questions(roi, bbox[0], bbox[1])

            if debug and questions:
                overlay = self._draw_subjective_overlay(image, region, questions, bbox)
                debug.save_image(f"overlays/subjective_overlay.png", overlay)
                for q in questions:
                    if q.get("crop_path"):
                        crop_img = cv2.imread(q["crop_path"])
                        if crop_img is not None:
                            qn = q.get("question_number", "?")
                            debug.save_image(
                                f"cropped/subjective/Q{qn}.png", crop_img,
                            )

            all_results.append({
                "region_id": rid,
                "bbox": bbox,
                "type": "subjective",
                "questions": questions,
                "grammar_details": scores_detail,
            })

        total_q = sum(len(r["questions"]) for r in all_results)
        logger.info(f"解答题解析完成: {len(all_results)} 个区域, {total_q} 道题")
        return all_results

    # ================================================================
    # 题目分割
    # ================================================================

    def _segment_questions(
        self, roi: np.ndarray, offset_x: int, offset_y: int,
    ) -> List[dict]:
        """在 ROI 内检测大题并分割。"""
        h, w = roi.shape[:2]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        # 检测水平分割线
        edges = cv2.Canny(gray, 50, 150)
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (int(w * 0.3), 1))
        h_lines = cv2.morphologyEx(edges, cv2.MORPH_OPEN, horizontal_kernel)

        line_contours, _ = cv2.findContours(h_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        separators = []
        for cnt in line_contours:
            x, y, lw, lh = cv2.boundingRect(cnt)
            if lw > w * 0.25:
                separators.append((0, y, w, y + lh))

        # 按 y 排序
        separators.sort(key=lambda s: s[1])

        # 检测题号标记
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        number_spots = []
        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            if x < w * 0.2 and cw > 15 and ch > 15 and cw < 120 and ch < 80:
                number_spots.append((x, y, cw, ch))
        number_spots.sort(key=lambda s: s[1])

        # 使用分割线或题号来分段
        if len(separators) >= 1:
            questions = self._segment_by_lines(roi, separators, number_spots,
                                               offset_x, offset_y)
        elif len(number_spots) >= 1:
            questions = self._segment_by_numbers(roi, number_spots,
                                                 offset_x, offset_y, h, w)
        else:
            questions = [{
                "question_number": "?",
                "question_bbox": [offset_x, offset_y, offset_x + w, offset_y + h],
            }]

        return questions

    def _segment_by_lines(
        self, roi, separators, number_spots, offset_x, offset_y,
    ) -> List[dict]:
        h, w = roi.shape[:2]
        questions = []
        prev_y = 0
        q_idx = 0

        for sep in separators:
            sy = sep[1]
            if sy - prev_y < 30:
                prev_y = sep[3]
                continue

            # 这段内找题号
            qn = self._find_number_in_range(number_spots, prev_y, sy)
            questions.append({
                "question_number": qn or f"Q{len(questions) + 1}",
                "question_bbox": [offset_x, offset_y + prev_y,
                                  offset_x + w, offset_y + sy],
            })
            prev_y = sep[3]

        if h - prev_y > 30:
            qn = self._find_number_in_range(number_spots, prev_y, h)
            questions.append({
                "question_number": qn or f"Q{len(questions) + 1}",
                "question_bbox": [offset_x, offset_y + prev_y,
                                  offset_x + w, offset_y + h],
            })

        return questions

    def _segment_by_numbers(
        self, roi, number_spots, offset_x, offset_y, h, w,
    ) -> List[dict]:
        if len(number_spots) <= 1:
            return [{
                "question_number": f"Q{len(number_spots)}" if number_spots else "?",
                "question_bbox": [offset_x, offset_y, offset_x + w, offset_y + h],
            }]

        questions = []
        for i, spot in enumerate(number_spots):
            y1 = spot[1] - 5
            if i + 1 < len(number_spots):
                y2 = (number_spots[i + 1][1] + spot[1]) // 2
            else:
                y2 = h

            questions.append({
                "question_number": f"Q{i + 1}",
                "question_bbox": [offset_x, offset_y + max(0, y1),
                                  offset_x + w, offset_y + min(h, y2)],
            })

        return questions

    @staticmethod
    def _find_number_in_range(spots, y1, y2):
        for spot in spots:
            sy = spot[1] + spot[3] / 2
            if y1 <= sy <= y2:
                return f"Q{len([s for s in spots if s[1] <= sy])}"
        return None

    def _draw_subjective_overlay(
        self, image: np.ndarray, region: dict, questions: List[dict], r_bbox: List[int],
    ) -> np.ndarray:
        vis = image.copy()
        draw_bbox(vis, tuple(r_bbox), color=(255, 255, 0), thickness=2, label="SUBJECTIVE")
        colors = [(0, 255, 0), (0, 200, 200), (200, 0, 200), (200, 200, 0)]
        for i, q in enumerate(questions):
            color = colors[i % len(colors)]
            qb = q.get("question_bbox")
            if qb:
                draw_bbox(vis, tuple(qb), color=color, thickness=2,
                          label=str(q.get("question_number", "")))
        return vis
