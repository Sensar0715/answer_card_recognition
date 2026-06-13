"""动态模板生成器。

从 layout_graph 生成可复用 YAML 模板。
"""

import os
import yaml
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict
from loguru import logger
from utils.debug_manager import DebugManager


class DynamicTemplateBuilder:

    def __init__(self, output_dir: str = None):
        self.output_dir = output_dir or str(Path(__file__).parent.parent / "templates" / "auto_generated")

    # ================================================================
    # 主入口
    # ================================================================

    def build(
        self,
        layout_graph: dict,
        page_info: dict,
        debug: Optional[DebugManager] = None,
        page_num: int = 1,
    ) -> dict:
        """从布局图生成模板。

        Returns:
            template dict with metadata and region definitions
        """
        logger.info("生成动态模板")

        regions = layout_graph.get("regions", [])

        template = {
            "template_id": f"auto_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            "version": "1.0",
            "generator": "dynamic_template_builder",
            "grammar_version": layout_graph.get("version", "1.0"),
            "generated_at": datetime.now().isoformat(),
            "page": layout_graph.get("page", {}),
            "regions": {},
        }

        # 为每种题型构建模板段
        for i, region in enumerate(regions):
            region_type = region["type"]
            section_key = f"{region_type}_{i}"
            section = self._build_region_section(region)
            if section:
                template["regions"][section_key] = section

        # 汇总
        summary = layout_graph.get("summary", {})
        template["summary"] = summary

        # 保存
        os.makedirs(self.output_dir, exist_ok=True)
        template_path = os.path.join(
            self.output_dir, f"{template['template_id']}.yaml"
        )
        with open(template_path, "w", encoding="utf-8") as f:
            yaml.dump(template, f, allow_unicode=True, default_flow_style=False, sort_keys=False)

        logger.info(f"模板已保存: {template_path}")

        if debug:
            debug.save_output(f"auto_template_p{page_num}.yaml", yaml.dump(
                template, allow_unicode=True, default_flow_style=False, sort_keys=False))

        return template

    # ================================================================
    # 区域模板段
    # ================================================================

    def _build_region_section(self, region: dict) -> Optional[dict]:
        """为单个区域生成模板段。"""
        region_type = region["type"]
        bbox = region.get("bbox", [])

        section = {
            "type": region_type,
            "bbox": bbox,
        }

        if region_type == "student_info":
            section["fields"] = region.get("fields", {})

        elif region_type == "choice":
            questions = region.get("questions", [])
            section["question_count"] = len(questions)
            section["questions"] = []
            for q in questions:
                section["questions"].append({
                    "number": q.get("number"),
                    "option_count": q.get("option_count", 4),
                })

        elif region_type == "fill_blank":
            questions = region.get("questions", [])
            section["question_count"] = len(questions)
            section["questions"] = [
                {"number": q.get("number"), "line_count": q.get("line_count", 1)}
                for q in questions
            ]

        elif region_type == "subjective":
            questions = region.get("questions", [])
            section["question_count"] = len(questions)
            section["questions"] = [{"number": q.get("number")} for q in questions]

        elif region_type == "composition_grid":
            section["grid_info"] = region.get("grid_info", {})

        else:
            return None

        return section
