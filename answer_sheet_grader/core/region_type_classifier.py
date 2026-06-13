"""区域题型分类器。

融合特征 + 语法匹配结果，对每个区域做最终分类。
"""

from typing import List, Optional
from loguru import logger
from utils.debug_manager import DebugManager


class RegionTypeClassifier:

    # 分类颜色映射（用于 overlay）
    TYPE_COLORS = {
        "student_info": (255, 0, 0),       # 蓝色
        "choice": (0, 255, 0),             # 绿色
        "fill_blank": (0, 255, 255),       # 黄色
        "subjective": (0, 165, 255),       # 橙色
        "composition_grid": (255, 0, 255),  # 紫色
        "barcode_area": (128, 128, 128),   # 灰色
        "unknown": (128, 128, 128),        # 灰色
    }

    def __init__(self):
        self.type_priority = [
            "student_info",
            "choice",
            "fill_blank",
            "subjective",
            "composition_grid",
            "barcode_area",
        ]

    # ================================================================
    # 主入口
    # ================================================================

    def classify(
        self,
        grammar_matches: List[dict],
        region_features_list: List[dict],
        debug: Optional[DebugManager] = None,
    ) -> List[dict]:
        """分类每个区域。

        Returns:
            List of classified regions with type, confidence, and scores
        """
        logger.info(f"分类 {len(grammar_matches)} 个区域")

        feat_map = {f["region_id"]: f for f in region_features_list}
        classified = []

        for match in grammar_matches:
            rid = match["region_id"]
            feats = feat_map.get(rid, {})
            scores = match.get("scores", {})

            region_type, confidence = self._decide_type(match, feats)

            classified.append({
                "region_id": rid,
                "bbox": match["bbox"],
                "type": region_type,
                "confidence": round(confidence, 4),
                "scores": {k: v.get("score", 0) for k, v in scores.items()},
                "matched_questions": match.get("matched_questions", []),
            })

        # 统计
        type_counts = {}
        for c in classified:
            t = c["type"]
            type_counts[t] = type_counts.get(t, 0) + 1
        logger.info(f"分类完成: {type_counts}")

        return classified

    # ================================================================
    # 决策逻辑
    # ================================================================

    def _decide_type(self, match: dict, feats: dict) -> tuple:
        """综合决策区域类型 — 以 grammar matched_type 为主，特征信号为辅。"""
        scores = match.get("scores", {})
        matched_type = match.get("matched_type", "unknown")

        # 提取各题型得分
        si_score = scores.get("student_info", {}).get("score", 0)
        ch_score = scores.get("choice", {}).get("score", 0)
        fb_score = scores.get("fill_blank", {}).get("score", 0)
        subj_score = scores.get("subjective", {}).get("score", 0)
        comp_score = scores.get("composition_grid", {}).get("score", 0)
        bar_score = scores.get("barcode", {}).get("score", 0)

        digit_cells = feats.get("digit_cell_count", 0)
        q_count = feats.get("question_number_count", 0)
        opt_density = feats.get("option_density", 0)
        h_lines = feats.get("horizontal_lines", 0)
        grid_density = feats.get("grid_density", 0)
        is_large = feats.get("is_large_blank", False)
        if isinstance(is_large, str):
            is_large = is_large.lower() == "true"

        # 映射 grammar matched_type → 输出 type
        type_map = {
            "student_info": "student_info",
            "choice_region": "choice",
            "choice": "choice",
            "fill_blank": "fill_blank",
            "subjective": "subjective",
            "composition_grid": "composition_grid",
            "barcode": "barcode_area",
        }

        # Grammar matched_type 的得分阈值
        grammar_type = type_map.get(matched_type, "unknown")
        grammar_score = scores.get(matched_type if matched_type in scores else
                                   (matched_type.replace("_region", "") if "_region" in matched_type else matched_type),
                                   {}).get("score", 0)

        # 1. 强信号优先
        if matched_type == "student_info" and digit_cells >= 3:
            return "student_info", max(si_score, grammar_score)
        if matched_type == "composition_grid" and grid_density > 0.10:
            return "composition_grid", max(comp_score, grammar_score)
        if matched_type == "barcode" and bar_score > 0.4:
            return "barcode_area", bar_score

        # 2. 按 grammar matched_type + 特征确认
        if matched_type == "choice" or matched_type == "choice_region":
            if q_count >= 3 or opt_density > 0.05:
                return "choice", ch_score
            if ch_score > 0.30:
                return "choice", ch_score
        if matched_type == "fill_blank":
            if h_lines >= 2 and opt_density < 0.15:
                return "fill_blank", fb_score
            if fb_score > 0.35:
                return "fill_blank", fb_score
        if matched_type == "subjective":
            if is_large:
                return "subjective", subj_score
            if subj_score > 0.40:
                return "subjective", subj_score
        if matched_type == "student_info":
            if si_score > 0.25:
                return "student_info", si_score

        # 3. 最高原始分兜底
        all_raw = {
            "student_info": si_score,
            "choice": ch_score,
            "fill_blank": fb_score,
            "subjective": subj_score,
            "composition_grid": comp_score,
            "barcode_area": bar_score,
        }
        best = max(all_raw, key=all_raw.get)
        best_score = all_raw[best]
        if best_score >= 0.30:
            return best, best_score

        # 4. grammar_type fallback
        if grammar_score >= 0.20:
            return grammar_type, grammar_score

        # 5. 未知
        return "unknown", 0.0
