"""语法匹配器。

对每个候选区域运行所有 Grammar Rule，计算各题型得分。
"""

from typing import List, Optional
from loguru import logger
from utils.debug_manager import DebugManager

from core.question_type_grammar import QuestionTypeGrammar


class GrammarMatcher:

    def __init__(self):
        self.grammar = QuestionTypeGrammar()
        self.rule_names = [
            "student_info", "choice_region", "fill_blank",
            "subjective", "composition_grid", "barcode",
        ]

    # ================================================================
    # 主入口
    # ================================================================

    def match(
        self,
        tokens: List[dict],
        regions: List[dict],
        region_features_list: List[dict],
        debug: Optional[DebugManager] = None,
    ) -> List[dict]:
        """对每个区域执行所有 Grammar Rule。

        Returns:
            List of grammar match results per region
        """
        logger.info(f"语法匹配: {len(regions)} 个区域, {len(tokens)} 个 token")

        # 建立 features dict by region_id
        feat_map = {f["region_id"]: f for f in region_features_list}

        matches = []
        for region in regions:
            rid = region["region_id"]
            feats = feat_map.get(rid, {})

            match_entry = {
                "region_id": rid,
                "bbox": region["bbox"],
                "scores": {},
                "matched_type": "unknown",
                "matched_questions": [],
            }

            all_scores = {}

            # 学生信息
            r = self.grammar.match_student_info(tokens, feats, rid)
            all_scores["student_info"] = r.score
            match_entry["scores"]["student_info"] = r.to_dict()

            # 选择题区域
            r = self.grammar.match_choice_region(tokens, feats, rid)
            all_scores["choice"] = r.score
            match_entry["scores"]["choice"] = r.to_dict()
            if r.matched_questions:
                match_entry["matched_questions"] = r.matched_questions

            # 填空题
            r = self.grammar.match_fill_blank(tokens, feats, rid)
            all_scores["fill_blank"] = r.score
            match_entry["scores"]["fill_blank"] = r.to_dict()

            # 解答题
            r = self.grammar.match_subjective(tokens, feats, rid)
            all_scores["subjective"] = r.score
            match_entry["scores"]["subjective"] = r.to_dict()

            # 作文格
            r = self.grammar.match_composition_grid(tokens, feats, rid)
            all_scores["composition_grid"] = r.score
            match_entry["scores"]["composition_grid"] = r.to_dict()

            # 条形码
            r = self.grammar.match_barcode(tokens, feats, rid)
            all_scores["barcode"] = r.score
            match_entry["scores"]["barcode"] = r.to_dict()

            # 最高分题型
            best_type = max(all_scores, key=all_scores.get)
            best_score = all_scores[best_type]
            if best_score >= 0.30:
                match_entry["matched_type"] = best_type

            matches.append(match_entry)

        # 统计
        type_counts = {}
        for m in matches:
            t = m["matched_type"]
            type_counts[t] = type_counts.get(t, 0) + 1
        logger.info(f"匹配完成: {type_counts}")

        return matches
