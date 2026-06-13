"""题型语法规则。

7 种语法规则的匹配函数，每个返回 (score, details) 元组。
纯规则实现，不依赖 ML。
"""

import re
import numpy as np
from typing import List, Dict, Tuple
from loguru import logger


class MatchResult:
    """语法匹配结果。"""
    def __init__(self, rule_name: str = "", score: float = 0.0):
        self.rule_name = rule_name
        self.score = score
        self.details: dict = {}
        self.matched_questions: List[dict] = []

    def to_dict(self) -> dict:
        return {
            "rule_name": self.rule_name,
            "score": round(self.score, 4),
            "details": self.details,
            "matched_questions": self.matched_questions,
        }


class QuestionTypeGrammar:

    def __init__(self):
        self.field_label_names = {"class_name", "name", "seat_no", "admission_number", "exam_room"}

    # ================================================================
    # Grammar 1: StudentInfoGrammar
    # ================================================================

    def match_student_info(
        self,
        tokens: List[dict],
        region_features: dict,
        region_id: str = "",
    ) -> MatchResult:
        """匹配规则: field_label + write_line/digit_cells"""
        result = MatchResult("student_info", score=0.0)

        # 统计 region 内的 field_label token
        region_tokens = self._tokens_in_region(tokens, region_id)
        label_tokens = [t for t in region_tokens if t["type"] == "field_label"]
        unique_fields = set(t.get("field_name", "") for t in label_tokens)

        feats = region_features

        # 得分因素
        label_score = min(1.0, len(unique_fields) * 0.25)  # 4 labels = 1.0
        digit_score = 0.0
        if feats.get("digit_cell_count", 0) >= 5:
            digit_score = 0.8
        elif feats.get("digit_cell_count", 0) >= 3:
            digit_score = 0.4

        # OCR 标签检测
        ocr_labels = sum([
            feats.get("has_class_label", False),
            feats.get("has_name_label", False),
            feats.get("has_seat_label", False),
            feats.get("has_admission_label", False),
            feats.get("has_exam_room_label", False),
        ])
        ocr_label_score = min(1.0, ocr_labels * 0.25)

        result.score = (label_score * 0.25 + digit_score * 0.35 + ocr_label_score * 0.40)
        result.details = {
            "unique_field_labels": list(unique_fields),
            "digit_cell_count": feats.get("digit_cell_count", 0),
            "ocr_labels_detected": ocr_labels,
        }
        return result

    # ================================================================
    # Grammar 2: ChoiceQuestionGrammar (单题)
    # ================================================================

    def match_choice_question(
        self,
        tokens: List[dict],
        region_id: str = "",
    ) -> List[dict]:
        """匹配单道选择题: question_number + option_group(2-8个选项)

        Returns:
            List of {"question_number": int, "options": {label: bbox}, ...}
        """
        region_tokens = self._tokens_in_region(tokens, region_id)
        q_nums = [t for t in region_tokens if t["type"] == "question_number"]
        option_labels = [t for t in region_tokens if t["type"] == "option_label"]
        option_slots = [t for t in region_tokens if t["type"] == "option_slot"]

        if len(q_nums) == 0 or len(option_labels) == 0:
            return []

        # 按 y 坐标聚类选项成行
        rows = self._cluster_by_y(
            option_labels if option_labels else option_slots,
            y_threshold=20,
        )

        # 为每个题号匹配选项
        questions = []
        for qn in sorted(q_nums, key=lambda t: t["number"]):
            qn_bbox = qn.get("bbox", [])
            if not qn_bbox:
                continue

            qn_cx = (qn_bbox[0] + qn_bbox[2]) / 2
            qn_cy = (qn_bbox[1] + qn_bbox[3]) / 2

            # 找到与题号同行且在其右侧的选项
            best_row = None
            for row in rows:
                if row:
                    row_y = row[0].get("bbox", [0, 0, 0, 0])[1] if isinstance(row[0], dict) else row[0][1]
                    if abs(row_y - qn_cy) < 30:
                        best_row = row
                        break

            if not best_row:
                continue

            # 找到该题覆盖的选项范围（到下一题号之前）
            next_qn = next((t for t in q_nums if t["number"] > qn["number"] and
                            abs(self._t_cy(t) - qn_cy) < 30), None)
            right_bound = (next_qn["bbox"][0] + next_qn["bbox"][2]) / 2 \
                if next_qn else 9999

            question_opts = {}
            for opt in sorted(best_row, key=lambda t: self._t_cx(t)):
                if self._t_cx(opt) < qn_cx:
                    continue
                if self._t_cx(opt) > right_bound:
                    break
                letter = opt.get("letter", "") or opt.get("text", "")
                question_opts[letter] = opt.get("bbox", [])

            if 2 <= len(question_opts) <= 8:
                questions.append({
                    "question_number": qn["number"],
                    "question_bbox": qn_bbox,
                    "options": question_opts,
                    "option_count": len(question_opts),
                })

        return questions

    # ================================================================
    # Grammar 3: ChoiceRegionGrammar
    # ================================================================

    def match_choice_region(
        self,
        tokens: List[dict],
        region_features: dict,
        region_id: str = "",
    ) -> MatchResult:
        """匹配规则: choice_question >= 3, option 密度高"""
        result = MatchResult("choice_region", score=0.0)

        choice_questions = self.match_choice_question(tokens, region_id)
        result.matched_questions = choice_questions
        n_q = len(choice_questions)

        feats = region_features

        # 得分因素
        count_score = min(1.0, n_q / 5.0)  # 5 题以上满分
        option_density = feats.get("option_density", 0)
        density_score = min(1.0, option_density / 0.3)

        # 选项多样性
        option_letters = feats.get("option_letters_found", [])
        letter_score = min(1.0, len(option_letters) / 4.0)

        # 连续题号
        consecutive = feats.get("consecutive_question_count", 0)
        consecutive_score = min(1.0, consecutive / 4.0)

        # 不应该是填空特征
        h_lines = feats.get("horizontal_lines", 0)
        anti_fill_score = 1.0 if h_lines < 5 else max(0, 1.0 - h_lines / 20)

        # 不应该有大量网格
        grid_density = feats.get("grid_density", 0)
        anti_grid_score = 1.0 if grid_density < 0.05 else max(0, 1.0 - grid_density / 0.1)

        result.score = (
            count_score * 0.35 +
            density_score * 0.20 +
            letter_score * 0.15 +
            consecutive_score * 0.15 +
            anti_fill_score * 0.10 +
            anti_grid_score * 0.05
        )
        result.details = {
            "choice_question_count": n_q,
            "option_density": option_density,
            "option_letters": option_letters,
            "consecutive_questions": consecutive,
        }
        return result

    # ================================================================
    # Grammar 4: FillBlankGrammar
    # ================================================================

    def match_fill_blank(
        self,
        tokens: List[dict],
        region_features: dict,
        region_id: str = "",
    ) -> MatchResult:
        """匹配规则: question_number + answer_line, option 密度低"""
        result = MatchResult("fill_blank", score=0.0)

        region_tokens = self._tokens_in_region(tokens, region_id)
        q_nums = [t for t in region_tokens if t["type"] == "question_number"]
        lines = [t for t in region_tokens if t["type"] == "answer_line"]

        feats = region_features

        n_q = len(q_nums)
        n_lines = len(lines)
        option_density = feats.get("option_density", 0)

        # 得分因素
        q_score = min(1.0, n_q / 4.0)
        line_score = min(1.0, n_lines / 6.0)
        # option 密度应该低
        anti_option_score = max(0, 1.0 - option_density / 0.15)
        # 横线多
        h_lines = feats.get("horizontal_lines", 0)
        h_line_score = min(1.0, h_lines / 8.0)

        # 没有题号或横线时不给分
        has_signal = (n_q > 0 or n_lines > 0)
        signal_boost = 0.25 if has_signal else 0.0

        result.score = signal_boost + (
            q_score * 0.20 +
            line_score * 0.35 +
            anti_option_score * 0.25 +
            h_line_score * 0.20
        ) * 0.75
        result.details = {
            "question_count": n_q,
            "answer_lines": n_lines,
            "option_density": option_density,
            "horizontal_lines": h_lines,
        }
        return result

    # ================================================================
    # Grammar 5: SubjectiveGrammar
    # ================================================================

    def match_subjective(
        self,
        tokens: List[dict],
        region_features: dict,
        region_id: str = "",
    ) -> MatchResult:
        """匹配规则: question_number + score + large_box, 空白率高"""
        result = MatchResult("subjective", score=0.0)

        region_tokens = self._tokens_in_region(tokens, region_id)
        q_nums = [t for t in region_tokens if t["type"] == "question_number"]
        scores = [t for t in region_tokens if t["type"] == "score"]
        large_boxes = [t for t in region_tokens if t["type"] == "large_answer_box"]

        feats = region_features

        n_q = len(q_nums)
        q_score = min(1.0, n_q / 3.0)
        score_token_score = min(1.0, len(scores) / 1.0)
        box_score = min(1.0, len(large_boxes) / 1.0)
        blank_score = feats.get("blank_ratio", 0)
        is_large = 1.0 if feats.get("is_large_blank", False) else 0.3
        area_score = min(1.0, feats.get("area", 0) / 50000)

        # 没有 token 信号时不给分
        has_any_signal = (n_q > 0 or len(scores) > 0 or len(large_boxes) > 0)
        signal_boost = 0.30 if has_any_signal else 0.0

        # option 密度应该低
        option_density = feats.get("option_density", 0)
        anti_option_score = max(0, 1.0 - option_density / 0.1)

        result.score = signal_boost + (
            q_score * 0.15 +
            score_token_score * 0.15 +
            box_score * 0.15 +
            blank_score * 0.15 +
            is_large * 0.10 +
            area_score * 0.10 +
            anti_option_score * 0.10
        ) * 0.70
        result.details = {
            "question_count": len(q_nums),
            "score_tokens": len(scores),
            "large_boxes": len(large_boxes),
            "blank_ratio": blank_score,
        }
        return result

    # ================================================================
    # Grammar 6: CompositionGridGrammar
    # ================================================================

    def match_composition_grid(
        self,
        tokens: List[dict],
        region_features: dict,
        region_id: str = "",
    ) -> MatchResult:
        """匹配规则: grid_token, grid 密度极高"""
        result = MatchResult("composition_grid", score=0.0)

        region_tokens = self._tokens_in_region(tokens, region_id)
        grids = [t for t in region_tokens if t["type"] == "composition_grid"]

        feats = region_features
        grid_density = feats.get("grid_density", 0)
        rows = feats.get("composition_grid_rows", 0)
        cols = feats.get("composition_grid_cols", 0)
        small_rects = feats.get("small_rect_count", 0)

        grid_token_score = 1.0 if grids else 0.0
        density_score = min(1.0, grid_density / 0.15)
        row_score = min(1.0, rows / 20.0)
        col_score = min(1.0, cols / 15.0)
        rect_score = min(1.0, small_rects / 100.0)

        result.score = (
            grid_token_score * 0.25 +
            density_score * 0.30 +
            row_score * 0.20 +
            col_score * 0.15 +
            rect_score * 0.10
        )
        result.details = {
            "grid_tokens": len(grids),
            "grid_density": grid_density,
            "grid_rows": rows,
            "grid_cols": cols,
            "small_rects": small_rects,
        }
        return result

    # ================================================================
    # Grammar 7: BarcodeGrammar
    # ================================================================

    def match_barcode(
        self,
        tokens: List[dict],
        region_features: dict,
        region_id: str = "",
    ) -> MatchResult:
        """匹配规则: '贴条形码区' 文本或竖向虚线框"""
        result = MatchResult("barcode", score=0.0)

        region_tokens = self._tokens_in_region(tokens, region_id)
        barcode_tokens = [t for t in region_tokens if t["type"] == "barcode_area"]

        feats = region_features
        has_text = feats.get("has_barcode_text", False)

        text_score = 0.7 if has_text else 0.0
        token_score = 1.0 if barcode_tokens else 0.0

        result.score = text_score * 0.5 + token_score * 0.5
        result.details = {
            "has_barcode_text": has_text,
            "barcode_tokens": len(barcode_tokens),
        }
        return result

    # ================================================================
    # 辅助方法
    # ================================================================

    @staticmethod
    def _tokens_in_region(tokens: List[dict], region_id: str) -> List[dict]:
        if not region_id:
            return tokens
        return [t for t in tokens if t.get("region_id") == region_id]

    @staticmethod
    def _cluster_by_y(tokens: List[dict], y_threshold: float = 20) -> List[List[dict]]:
        if not tokens:
            return []
        sorted_tokens = sorted(tokens, key=lambda t: (t["bbox"][1] if t.get("bbox") else 0))
        clusters = [[sorted_tokens[0]]]
        for t in sorted_tokens[1:]:
            y = t["bbox"][1] if t.get("bbox") else 0
            last_y = clusters[-1][-1]["bbox"][1] if clusters[-1][-1].get("bbox") else 0
            if abs(y - last_y) < y_threshold:
                clusters[-1].append(t)
            else:
                clusters.append([t])
        return clusters

    @staticmethod
    def _t_cx(token: dict) -> float:
        bbox = token.get("bbox", [0, 0, 0, 0])
        return (bbox[0] + bbox[2]) / 2 if bbox else 0

    @staticmethod
    def _t_cy(token: dict) -> float:
        bbox = token.get("bbox", [0, 0, 0, 0])
        return (bbox[1] + bbox[3]) / 2 if bbox else 0
