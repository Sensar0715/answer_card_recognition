"""基于模板坐标的 OMR 判读器 — 增强版。

新增状态: 正常, 空答, 多填, 疑似, 疑似填涂过浅
"""

import json
import cv2
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict, Tuple
from loguru import logger

from utils.image_utils import crop_by_bbox, draw_bbox
from utils.debug_manager import DebugManager


class TemplateOMRGrader:

    def __init__(
        self,
        mark_threshold: float = 0.18,
        gap_threshold: float = 0.08,
        weak_threshold: float = 0.10,
        black_v_threshold: int = 90,
        max_single_marked: int = 1,
    ):
        self.mark_threshold = mark_threshold
        self.gap_threshold = gap_threshold
        self.weak_threshold = weak_threshold
        self.black_v_threshold = black_v_threshold
        self.max_single_marked = max_single_marked

    # ================================================================
    # 主入口
    # ================================================================

    def grade(
        self,
        image: np.ndarray,
        template,
        debug: Optional[DebugManager] = None,
    ) -> Tuple[Dict[int, str], List[dict], dict]:
        """执行 OMR 判读。"""
        answers: Dict[int, str] = {}
        details: List[dict] = []
        omr_scores: dict = {}

        logger.info(f"OMR 开始 | mark={self.mark_threshold} gap={self.gap_threshold} weak={self.weak_threshold}")

        for q_num in sorted(template.questions.keys()):
            q_info = template.questions[q_num]
            q_type = q_info.get("type", "single")
            opts = q_info.get("options", {})

            # 计算每个选项 black_score
            scores = {}
            for label, bbox in opts.items():
                scores[label] = round(self._black_score(image, bbox), 4)

            # 分类
            marked = {k: v for k, v in scores.items() if v >= self.mark_threshold}
            weak = {k: v for k, v in scores.items() if self.weak_threshold <= v < self.mark_threshold}

            # 排序
            sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            top_score = sorted_items[0][1]
            second_score = sorted_items[1][1] if len(sorted_items) > 1 else 0.0

            # ======== 判断 ========
            answer, status = self._judge(q_type, marked, weak, top_score, second_score)

            answers[q_num] = answer

            detail = {
                "question_number": q_num,
                "answer": answer,
                "status": status,
                "scores": scores,
                "marked_options": sorted(marked.keys()),
                "weak_options": sorted(weak.keys()),
                "top_score": round(top_score, 4),
                "second_score": round(second_score, 4),
                "confidence": round(top_score - second_score, 4),
            }
            details.append(detail)

            omr_scores[str(q_num)] = detail

            logger.info(
                f"  Q{q_num}: answer={answer or '(空)'} [{status}] "
                f"scores={{{','.join(f'{k}:{v:.3f}' for k,v in scores.items())}}}"
            )

        # debug 输出
        if debug:
            # OMR scores JSON
            debug.save_json("04_omr/omr_scores.json", omr_scores)

            # OMR result slim JSON
            result_data = {
                "total_questions": len(details),
                "questions": [
                    {
                        "question": str(d["question_number"]),
                        "answer": d["answer"],
                        "status": d["status"],
                        "scores": d["scores"],
                        "marked_options": d["marked_options"],
                        "weak_options": d["weak_options"],
                        "top_score": d["top_score"],
                        "second_score": d["second_score"],
                        "confidence": d["confidence"],
                    }
                    for d in details
                ],
            }
            debug.save_json("04_omr/omr_result.json", result_data)

            # 选择题区域裁剪图
            if template.choice_area_bbox:
                try:
                    choice_img = crop_by_bbox(image, template.choice_area_bbox, margin=0)
                    debug.save_image("04_choice_area.png", choice_img)
                except Exception as e:
                    logger.warning(f"裁剪选择题区域失败: {e}")

            # 选项框标注图
            overlay = self._draw_choice_overlay(image, template, answers, details)
            debug.save_image("03_choice_overlay.png", overlay)

        return answers, details, omr_scores

    # ================================================================
    # 判断逻辑
    # ================================================================

    def _judge(
        self,
        q_type: str,
        marked: Dict[str, float],
        weak: Dict[str, float],
        top_score: float,
        second_score: float,
    ) -> Tuple[str, str]:
        """判断单选题/多选题的答案和状态。

        Returns:
            (answer, status)
            status ∈ {"正常", "空答", "多填", "疑似", "疑似填涂过浅"}
        """
        n_marked = len(marked)
        n_weak = len(weak)

        # --- 无标记 ---
        if n_marked == 0:
            if n_weak == 0:
                # 完全空答
                return "", "空答"
            else:
                # 有弱标记 → 疑似填涂太浅
                best_weak = max(weak.items(), key=lambda x: x[1])[0]
                return best_weak, "疑似填涂过浅"

        # --- 多填 ---
        if q_type == "single" and n_marked > self.max_single_marked:
            answer = "".join(sorted(marked.keys()))
            return answer, "多填"

        # --- 单标记 ---
        if n_marked == 1:
            answer = list(marked.keys())[0]

            # 如果距离第二高分太近 → 疑似
            if (top_score - second_score) < self.gap_threshold:
                return answer, "疑似"

            return answer, "正常"

        # --- 多选类型 ---
        answer = "".join(sorted(marked.keys()))
        return answer, "正常"

    # ================================================================
    # 分数计算
    # ================================================================

    def _black_score(self, image: np.ndarray, bbox: Tuple[int, int, int, int]) -> float:
        """计算 ROI 黑色像素比例。"""
        x1, y1, x2, y2 = [int(v) for v in bbox]
        h, w = image.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        if x1 >= x2 or y1 >= y2:
            return 0.0

        roi = image[y1:y2, x1:x2]
        if roi.size == 0:
            return 0.0

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        v = hsv[:, :, 2]
        _, mask = cv2.threshold(v, self.black_v_threshold, 255, cv2.THRESH_BINARY_INV)

        total = mask.size
        black = cv2.countNonZero(mask)
        return black / total if total > 0 else 0.0

    # ================================================================
    # 可视化
    # ================================================================

    def _draw_choice_overlay(
        self,
        image: np.ndarray,
        template,
        answers: Dict[int, str],
        details: List[dict],
    ) -> np.ndarray:
        """在图片上标注选项框和识别结果。"""
        vis = image.copy()

        # 选择题大框
        if template.choice_area_bbox:
            draw_bbox(vis, template.choice_area_bbox, color=(255, 255, 0), thickness=2, label="CHOICE_AREA")

        # 每道题的选项
        status_colors = {
            "正常": (0, 255, 0),       # 绿
            "空答": (128, 128, 128),   # 灰
            "多填": (0, 0, 255),       # 红
            "疑似": (0, 255, 255),     # 黄
            "疑似填涂过浅": (255, 165, 0),  # 橙
        }

        for q_num, q_info in sorted(template.questions.items()):
            correct_answer = answers.get(q_num, "")
            detail = next((d for d in details if d["question_number"] == q_num), {})
            status = detail.get("status", "未知")

            status_color = status_colors.get(status, (128, 128, 128))

            for label, bbox in q_info.get("options", {}).items():
                is_filled = label in correct_answer
                color = (0, 0, 255) if is_filled else (0, 255, 0)
                thickness = 2 if is_filled else 1
                draw_bbox(vis, bbox, color=color, thickness=thickness,
                          label=f"Q{q_num}{label}")

            # 在题目旁标注状态
            first_opt = list(q_info.get("options", {}).values())
            if first_opt:
                bx, by = first_opt[0][0], first_opt[0][1]
                cv2.putText(vis, f"Q{q_num}:{status}", (bx, by - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.30, status_color, 1)

        # 学生信息框
        for field_name, bbox in [
            ("class", template.class_name_bbox),
            ("name", template.name_bbox),
            ("seat", template.seat_no_bbox),
            ("admission", template.admission_bbox),
        ]:
            if bbox:
                draw_bbox(vis, bbox, color=(255, 0, 0), thickness=1, label=field_name)

        return vis
