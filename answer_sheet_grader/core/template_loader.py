"""模板加载器。

读取 templates/*.yaml，返回标准化 TemplateConfig。
"""

import yaml
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple
from loguru import logger


@dataclass
class TemplateConfig:
    template_id: str
    template_name: str
    version: str
    width: int
    height: int

    # 匹配
    title_roi: Optional[Tuple[int, int, int, int]] = None
    expected_keywords: List[str] = field(default_factory=list)

    # 学生信息区域
    class_name_bbox: Optional[Tuple[int, int, int, int]] = None
    name_bbox: Optional[Tuple[int, int, int, int]] = None
    seat_no_bbox: Optional[Tuple[int, int, int, int]] = None
    admission_bbox: Optional[Tuple[int, int, int, int]] = None
    admission_cells: List[Tuple[int, int, int, int]] = field(default_factory=list)

    # 选择题
    choice_area_bbox: Optional[Tuple[int, int, int, int]] = None
    questions: Dict[int, dict] = field(default_factory=dict)


class TemplateLoader:

    def __init__(self, layout_dir: str = None):
        if layout_dir is None:
            layout_dir = str(Path(__file__).parent.parent / "templates")
        self.layout_dir = Path(layout_dir).resolve()
        if not self.layout_dir.exists():
            logger.warning(f"模板目录不存在: {self.layout_dir}")

    def load(self, template_id: str) -> TemplateConfig:
        yaml_path = self.layout_dir / f"{template_id}.yaml"
        if not yaml_path.exists():
            # 也尝试在旧目录找
            old_path = Path("layout") / f"{template_id}.yaml"
            if old_path.exists():
                yaml_path = old_path
            else:
                raise FileNotFoundError(f"模板文件不存在: {yaml_path}")

        logger.info(f"加载模板: {yaml_path}")

        with open(yaml_path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        if raw is None:
            raise ValueError(f"模板文件为空: {yaml_path}")

        norm = raw.get("normalized_size", {})
        match_cfg = raw.get("match", {})
        regions = raw.get("regions", {})

        def _bbox(key: str) -> Optional[tuple]:
            v = regions.get(key, {}).get("bbox")
            return tuple(int(x) for x in v) if v else None

        template = TemplateConfig(
            template_id=raw.get("template_id", template_id),
            template_name=raw.get("template_name", ""),
            version=raw.get("version", "1.0"),
            width=int(norm.get("width", 1500)),
            height=int(norm.get("height", 1049)),
            title_roi=self._to_tuple(match_cfg.get("title_roi")),
            expected_keywords=match_cfg.get("expected_keywords", []),
            class_name_bbox=_bbox("class_name"),
            name_bbox=_bbox("name"),
            seat_no_bbox=_bbox("seat_no"),
            admission_bbox=_bbox("admission_number"),
            admission_cells=self._parse_cells(regions.get("admission_number", {}).get("cells", [])),
            choice_area_bbox=self._to_tuple(raw.get("choice_area", {}).get("bbox")),
            questions=self._parse_questions(raw.get("questions", {})),
        )

        errors = self._validate(template)
        if errors:
            for e in errors:
                logger.error(e)
            raise ValueError(f"模板校验失败: {errors[0]}")

        logger.info(
            f"模板加载成功: {template.template_id} "
            f"({template.width}x{template.height}, "
            f"{len(template.questions)} 道选择题, "
            f"{len(template.admission_cells)} 位准考证号)"
        )
        return template

    def _parse_questions(self, raw_qs: dict) -> dict:
        parsed = {}
        for q_key, q_info in raw_qs.items():
            q_num = int(q_key)
            opts = {}
            for label, coords in q_info.get("options", {}).items():
                opts[label] = self._to_tuple(coords)
            parsed[q_num] = {"type": q_info.get("type", "single"), "options": opts}
        return parsed

    def _parse_cells(self, cells: list) -> list:
        return [self._to_tuple(c) for c in cells if c]

    @staticmethod
    def _to_tuple(v) -> Optional[tuple]:
        if v is None:
            return None
        if isinstance(v, (list, tuple)) and len(v) == 4:
            return tuple(int(x) for x in v)
        return None

    def _validate(self, t: TemplateConfig) -> list:
        errors = []
        if not t.questions:
            errors.append("模板未定义选择题")
        if not t.class_name_bbox:
            errors.append("缺少 class_name bbox")
        if not t.name_bbox:
            errors.append("缺少 name bbox")
        for q_num, q_info in t.questions.items():
            for opt_label, opt_bbox in q_info.get("options", {}).items():
                if opt_bbox is None:
                    errors.append(f"Q{q_num} 选项 {opt_label}: bbox 缺失")
                else:
                    x1, y1, x2, y2 = opt_bbox
                    if x1 >= x2 or y1 >= y2:
                        errors.append(f"Q{q_num} 选项 {opt_label}: bbox 坐标无效")
        return errors
