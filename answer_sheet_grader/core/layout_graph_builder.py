"""布局图生成器。

融合所有解析结果，生成页面布局图 JSON。
"""

import json
from typing import Optional, List, Dict
from loguru import logger
from utils.debug_manager import DebugManager


class LayoutGraphBuilder:

    def __init__(self):
        pass

    # ================================================================
    # 主入口
    # ================================================================

    def build(
        self,
        page_info: dict,
        classified_regions: List[dict],
        student_info_result: dict,
        choice_results: List[dict],
        fill_blank_results: List[dict],
        subjective_results: List[dict],
        composition_results: List[dict],
        debug: Optional[DebugManager] = None,
        page_num: int = 1,
    ) -> dict:
        """构建页面布局图。

        Args:
            page_info: 页面元信息 {page_number, width, height, image_path}
            classified_regions: 分类后的区域列表
            student_info_result: 学生信息解析结果
            choice_results: 选择题解析结果
            fill_blank_results: 填空题解析结果
            subjective_results: 解答题解析结果
            composition_results: 作文格解析结果

        Returns:
            layout_graph dict
        """
        logger.info("构建布局图")

        graph = {
            "version": "1.0",
            "page": {
                "number": page_info.get("page_number", 1),
                "width": page_info.get("width", 0),
                "height": page_info.get("height", 0),
                "image_path": page_info.get("image_path", ""),
            },
            "regions": [],
            "summary": {},
        }

        # 按 y 坐标排序所有区域
        all_regions_data = []

        # 学生信息
        if student_info_result:
            r = self._build_student_info_node(student_info_result)
            all_regions_data.append(r)

        # 选择题
        for cr in choice_results:
            r = self._build_choice_node(cr)
            all_regions_data.append(r)

        # 填空题
        for fb in fill_blank_results:
            r = self._build_fill_blank_node(fb)
            all_regions_data.append(r)

        # 解答题
        for sj in subjective_results:
            r = self._build_subjective_node(sj)
            all_regions_data.append(r)

        # 作文格
        for cg in composition_results:
            r = self._build_composition_node(cg)
            all_regions_data.append(r)

        # 按 y 排序
        all_regions_data.sort(key=lambda r: r.get("bbox", [0, 0, 0, 0])[1])
        for i, r in enumerate(all_regions_data):
            r["order"] = i

        graph["regions"] = all_regions_data

        # 汇总
        graph["summary"] = {
            "total_regions": len(all_regions_data),
            "type_counts": self._count_types(all_regions_data),
            "total_choice_questions": sum(
                r.get("question_count", 0) for r in all_regions_data
                if r["type"] == "choice"
            ),
            "total_fill_blank_questions": sum(
                r.get("question_count", 0) for r in all_regions_data
                if r["type"] == "fill_blank"
            ),
            "total_subjective_questions": sum(
                r.get("question_count", 0) for r in all_regions_data
                if r["type"] == "subjective"
            ),
            "total_composition_grids": sum(
                1 for r in all_regions_data if r["type"] == "composition_grid"
            ),
        }

        if debug:
            graph_path = debug.save_json(f"layout_graph_p{page_num}.json", graph)
            logger.info(f"布局图已保存: {graph_path}")

        logger.info(
            f"布局图构建完成: {graph['summary']['total_regions']} 个区域, "
            f"{graph['summary']['total_choice_questions']} 道选择题, "
            f"{graph['summary']['total_fill_blank_questions']} 道填空题, "
            f"{graph['summary']['total_subjective_questions']} 道解答题"
        )
        return graph

    # ================================================================
    # 节点构建
    # ================================================================

    def _build_student_info_node(self, result: dict) -> dict:
        fields = result.get("fields", {})
        return {
            "type": "student_info",
            "bbox": result.get("bbox", []),
            "region_id": result.get("region_id", ""),
            "field_count": len(fields),
            "fields": {
                k: v.get("value", "") if isinstance(v, dict) else str(v)
                for k, v in fields.items()
            },
        }

    def _build_choice_node(self, result: dict) -> dict:
        questions = result.get("questions", [])
        return {
            "type": "choice",
            "bbox": result.get("bbox", []),
            "region_id": result.get("region_id", ""),
            "question_count": len(questions),
            "questions": [
                {
                    "number": q.get("question_number"),
                    "answer": q.get("answer", ""),
                    "status": q.get("status", ""),
                    "option_count": q.get("option_count", 0),
                }
                for q in questions
            ],
        }

    def _build_fill_blank_node(self, result: dict) -> dict:
        questions = result.get("questions", [])
        return {
            "type": "fill_blank",
            "bbox": result.get("bbox", []),
            "region_id": result.get("region_id", ""),
            "question_count": len(questions),
            "questions": [
                {"number": q.get("question_number"), "line_count": q.get("line_count", 0)}
                for q in questions
            ],
        }

    def _build_subjective_node(self, result: dict) -> dict:
        questions = result.get("questions", [])
        return {
            "type": "subjective",
            "bbox": result.get("bbox", []),
            "region_id": result.get("region_id", ""),
            "question_count": len(questions),
            "questions": [
                {"number": q.get("question_number")} for q in questions
            ],
        }

    def _build_composition_node(self, result: dict) -> dict:
        grid_info = result.get("grid_info", {})
        return {
            "type": "composition_grid",
            "bbox": result.get("bbox", []),
            "region_id": result.get("region_id", ""),
            "grid_info": grid_info,
        }

    @staticmethod
    def _count_types(regions: List[dict]) -> dict:
        counts = {}
        for r in regions:
            t = r["type"]
            counts[t] = counts.get(t, 0) + 1
        return counts
