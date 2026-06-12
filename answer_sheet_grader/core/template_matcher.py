"""模板匹配器。

通过 OCR 识别标题区域文字，匹配 expected_keywords 来确认模板。
如果 OCR 不可用或匹配失败，返回默认模板。
"""

import re
from typing import Optional, List
from loguru import logger

from core.template_loader import TemplateConfig


class TemplateMatcher:
    """模板匹配器。"""

    def __init__(self, ocr_recognizer=None):
        self.ocr = ocr_recognizer

    def match(
        self,
        image,
        candidates: List[TemplateConfig],
    ) -> Optional[TemplateConfig]:
        """在候选模板中匹配最佳模板。

        Args:
            image: 已矫正的图片 (numpy array)
            candidates: 候选模板列表

        Returns:
            匹配的模板，无匹配返回 candidates[0]（默认）
        """
        if not candidates:
            return None
        if len(candidates) == 1:
            logger.info(f"仅一个模板候选: {candidates[0].template_id}")
            return candidates[0]

        best = None
        best_score = 0

        for tmpl in candidates:
            score = self._score_template(image, tmpl)
            logger.debug(f"模板 {tmpl.template_id}: 匹配得分 {score}")
            if score > best_score:
                best_score = score
                best = tmpl

        if best and best_score > 0:
            logger.info(f"最佳匹配: {best.template_id} (score={best_score})")
            return best

        logger.info(f"无模板完全匹配，使用默认: {candidates[0].template_id}")
        return candidates[0]

    def _score_template(self, image, tmpl: TemplateConfig) -> int:
        """计算模板匹配得分。

        策略: 对 title_roi 做 OCR，检查是否包含 expected_keywords。
        """
        if tmpl.title_roi is None or not tmpl.expected_keywords:
            return 1  # 无标题匹配条件，默认通过

        if self.ocr is None:
            logger.debug("OCR 不可用，跳过标题匹配")
            return 1

        try:
            from utils.image_utils import crop_by_bbox
            roi = crop_by_bbox(image, tmpl.title_roi)
            ocr_results = self.ocr.ocr_image(roi)
            full_text = "".join(
                item[1][0] if isinstance(item[1], (list, tuple)) else str(item[1])
                for item in ocr_results if len(item) >= 2
            )
            logger.debug(f"标题 OCR 文本: '{full_text}'")

            matched = sum(1 for kw in tmpl.expected_keywords if kw in full_text)
            return matched
        except Exception as e:
            logger.warning(f"模板匹配异常: {e}")
            return 1
