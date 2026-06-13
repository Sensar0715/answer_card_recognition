"""选择题区域解析器。

不依赖固定坐标。自动检测题号、选项、计算填涂分数。
支持一行一题、一行多题、多列排列、A-D 和 A-G 选项。
"""

import re
import cv2
import numpy as np
from typing import Optional, List, Dict, Tuple
from loguru import logger
from utils.debug_manager import DebugManager
from utils.image_utils import crop_by_bbox, draw_bbox


class ChoiceRegionParser:

    def __init__(
        self,
        mark_threshold: float = 0.18,
        gap_threshold: float = 0.08,
        weak_threshold: float = 0.10,
        black_v_threshold: int = 90,
    ):
        self.mark_threshold = mark_threshold
        self.gap_threshold = gap_threshold
        self.weak_threshold = weak_threshold
        self.black_v_threshold = black_v_threshold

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
        """解析所有 type=choice 的区域。"""
        logger.info("开始解析选择题区域")
        all_results = []

        choice_regions = [r for r in classified_regions if r["type"] == "choice"]
        if not choice_regions:
            logger.warning("未找到 choice 类型区域")
            return all_results

        match_map = {m["region_id"]: m for m in grammar_matches}

        for region in choice_regions:
            rid = region["region_id"]
            match = match_map.get(rid, {})
            questions = match.get("matched_questions", [])
            bbox = region["bbox"]

            logger.info(f"  选择题区域 {rid}: bbox={bbox}, "
                        f"pre-matched {len(questions)} 题")

            try:
                roi = crop_by_bbox(image, tuple(bbox), margin=0)
            except Exception:
                logger.warning(f"  无法裁剪区域 {rid}")
                continue

            # 如果有 grammar 预匹配的题目，直接做 OMR
            if questions:
                parsed = self._grade_questions(roi, questions, bbox[0], bbox[1])
            else:
                # 在区域内重新检测题号和选项
                logger.info(f"    区域内无预匹配题，进行自由检测")
                parsed = self._free_detect_and_grade(roi, bbox[0], bbox[1])

            if debug:
                overlay = self._draw_choice_overlay(image, region, parsed, bbox)
                debug.save_image(f"overlays/choice_parse_overlay.png", overlay)

            all_results.append({
                "region_id": rid,
                "bbox": bbox,
                "type": "choice",
                "questions": parsed,
            })

        total_q = sum(len(r["questions"]) for r in all_results)
        logger.info(f"选择题解析完成: {len(all_results)} 个区域, {total_q} 道题")
        return all_results

    # ================================================================
    # OMR 判读
    # ================================================================

    def _grade_questions(
        self,
        roi: np.ndarray,
        questions: List[dict],
        offset_x: int = 0,
        offset_y: int = 0,
    ) -> List[dict]:
        """对每道题的选项计算 black_score 并判读。"""
        results = []
        for q in questions:
            q_num = q["question_number"]
            options = q.get("options", {})

            scores = {}
            for label, opt_bbox in options.items():
                x1, y1, x2, y2 = opt_bbox
                # 调整为 ROI 坐标
                local_bbox = (x1 - offset_x, y1 - offset_y, x2 - offset_x, y2 - offset_y)
                scores[label] = round(self._black_score(roi, local_bbox), 4)

            answer, status = self._judge(scores, q.get("option_count", 4))
            results.append({
                "question_number": q_num,
                "option_count": len(options),
                "options": options,
                "answer": answer,
                "status": status,
                "scores": scores,
                "confidence": round(max(scores.values()) - sorted(scores.values(), reverse=True)[1] if len(scores) >= 2 else 0, 4),
            })

        return results

    def _judge(self, scores: Dict[str, float], opt_count: int) -> Tuple[str, str]:
        """判断答案和状态。"""
        marked = {k: v for k, v in scores.items() if v >= self.mark_threshold}
        weak = {k: v for k, v in scores.items() if self.weak_threshold <= v < self.mark_threshold}
        sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        top_score = sorted_items[0][1] if sorted_items else 0.0
        second_score = sorted_items[1][1] if len(sorted_items) > 1 else 0.0

        n_marked = len(marked)
        n_weak = len(weak)

        if n_marked == 0:
            if n_weak == 0:
                return "", "空答"
            else:
                best_weak = max(weak.items(), key=lambda x: x[1])[0]
                return best_weak, "疑似填涂过浅"

        # 标准选择题（≤6选项）单选用
        if opt_count <= 6 and n_marked > 1:
            return "".join(sorted(marked.keys())), "多填"
        # 多选（7-8选项）允许2个填涂
        if opt_count > 6 and n_marked > 2:
            return "".join(sorted(marked.keys())), "多填"

        if n_marked == 1:
            answer = list(marked.keys())[0]
            if (top_score - second_score) < self.gap_threshold:
                return answer, "疑似"
            return answer, "正常"

        # 多选类型
        answer = "".join(sorted(marked.keys()))
        return answer, "正常"

    # ================================================================
    # 自由检测与判读
    # ================================================================

    def _free_detect_and_grade(
        self, roi: np.ndarray, offset_x: int, offset_y: int,
    ) -> List[dict]:
        """在 ROI 内自由检测题号和选项并判读。"""
        import re
        from core.question_type_grammar import QuestionTypeGrammar

        grammar = QuestionTypeGrammar()
        h, w = roi.shape[:2]

        # 1. 生成 region-local tokens（模拟 grammar tokenizer）
        tokens = self._make_local_tokens(roi)

        # 给所有 token 设置同一个 region_id
        region_id = "__free__"
        for t in tokens:
            t["region_id"] = region_id

        # 2. 使用 grammar 匹配题号+选项
        questions = grammar.match_choice_question(tokens, region_id)

        if not questions:
            # 尝试直接用视觉检测选项框 + 猜测题号
            questions = self._detect_from_visual_only(roi)

        if not questions:
            return []

        # 3. OMR 判读
        return self._grade_questions(roi, questions, offset_x, offset_y)

    def _make_local_tokens(self, roi: np.ndarray) -> List[dict]:
        """对 ROI 生成局部 tokens。"""
        tokens = []
        h, w = roi.shape[:2]

        # OCR tokens
        ocr_results = []
        local_ocr = self._get_ocr()
        if local_ocr:
            try:
                ocr_results = local_ocr.ocr_image(roi)
            except Exception:
                pass

        option_letters = "ABCDEFGH"
        qnumber_pattern = re.compile(r'^(\d{1,2})\b')

        for item in (ocr_results or []):
            if len(item) < 2:
                continue
            bbox_poly = item[0]
            text_info = item[1]
            text = text_info[0] if isinstance(text_info, (list, tuple)) else str(text_info)
            conf = float(text_info[1]) if isinstance(text_info, (list, tuple)) and len(text_info) >= 2 else 0.5
            text_clean = text.strip()

            # poly → rect
            if bbox_poly and len(bbox_poly) >= 4:
                xs = [p[0] for p in bbox_poly]
                ys = [p[1] for p in bbox_poly]
                rect_bbox = [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]
            else:
                rect_bbox = [0, 0, 0, 0]

            # question_number
            m = qnumber_pattern.match(text_clean)
            if m:
                num = int(m.group(1))
                if 1 <= num <= 60:
                    tokens.append({"type": "question_number", "text": text_clean,
                                   "bbox": rect_bbox, "number": num, "confidence": conf})

            # option_label
            if len(text_clean) == 1 and text_clean.upper() in option_letters:
                tokens.append({"type": "option_label", "text": text_clean.upper(),
                               "bbox": rect_bbox, "letter": text_clean.upper(), "confidence": conf})

        # Visual option_slot detection
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            rx, ry, rw, rh = cv2.boundingRect(cnt)
            if not (6 < rw < 35 and 6 < rh < 35):
                continue
            ar = rw / rh if rh > 0 else 0
            if not (0.5 < ar < 2.0):
                continue
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
            if 3 <= len(approx) <= 6:
                tokens.append({"type": "option_slot", "text": "",
                               "bbox": [rx, ry, rx + rw, ry + rh], "letter": ""})

        return tokens

    @staticmethod
    def _get_ocr():
        """获取全局 OCR 实例（懒加载）。"""
        if not hasattr(ChoiceRegionParser, "_ocr_instance"):
            try:
                from core.ocr_recognizer import OCRRecognizer
                ChoiceRegionParser._ocr_instance = OCRRecognizer(
                    {"engine": "paddleocr", "lang": "ch", "use_gpu": False,
                     "use_textline_orientation": True}, {}
                )
            except Exception:
                ChoiceRegionParser._ocr_instance = None
        return ChoiceRegionParser._ocr_instance

    def _detect_from_visual_only(self, roi: np.ndarray) -> List[dict]:
        """纯视觉检测：找选项行并猜测题号。"""
        h, w = roi.shape[:2]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        cells = []
        for cnt in contours:
            rx, ry, rw, rh = cv2.boundingRect(cnt)
            if 6 < rw < 35 and 6 < rh < 35:
                ar = rw / rh if rh > 0 else 0
                if 0.5 < ar < 2.0:
                    peri = cv2.arcLength(cnt, True)
                    approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
                    if 3 <= len(approx) <= 6:
                        cells.append({"bbox": [rx, ry, rx + rw, ry + rh],
                                      "cx": rx + rw / 2, "cy": ry + rh / 2})

        if len(cells) < 4:
            return []

        # 按 y 聚类
        cells.sort(key=lambda c: c["cy"])
        clusters = [[cells[0]]]
        for c in cells[1:]:
            if abs(c["cy"] - clusters[-1][0]["cy"]) < 20:
                clusters[-1].append(c)
            else:
                clusters.append([c])

        # 每行按 x 排序，标注字母
        questions = []
        option_letters = "ABCDEFGH"
        for row_idx, cluster in enumerate(clusters):
            if len(cluster) < 2:
                continue
            cluster.sort(key=lambda c: c["cx"])
            opts = {}
            for i, cell in enumerate(cluster):
                if i < len(option_letters):
                    opts[option_letters[i]] = cell["bbox"]

            qn = row_idx + 1
            min_x = min(c["bbox"][0] for c in cluster)
            max_x = max(c["bbox"][2] for c in cluster)
            min_y = min(c["bbox"][1] for c in cluster)
            max_y = max(c["bbox"][3] for c in cluster)

            questions.append({
                "question_number": qn,
                "question_bbox": [min_x - 40, min_y, max_x, max_y],
                "options": opts,
                "option_count": len(opts),
            })

        return questions

    # ================================================================
    # 黑色分数
    # ================================================================

    def _black_score(self, image: np.ndarray, bbox: Tuple[int, int, int, int]) -> float:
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
        self, image: np.ndarray, region: dict, questions: List[dict], r_bbox: List[int],
    ) -> np.ndarray:
        vis = image.copy()
        status_colors = {
            "正常": (0, 255, 0), "空答": (128, 128, 128), "多填": (0, 0, 255),
            "疑似": (0, 255, 255), "疑似填涂过浅": (255, 165, 0),
        }
        x1, y1, x2, y2 = r_bbox
        draw_bbox(vis, tuple(r_bbox), color=(255, 255, 0), thickness=2, label="CHOICE")
        for q in questions:
            for label, obox in q.get("options", {}).items():
                is_filled = label in q.get("answer", "")
                color = (0, 0, 255) if is_filled else (0, 255, 0)
                thick = 2 if is_filled else 1
                draw_bbox(vis, obox, color=color, thickness=thick, label=f"Q{q['question_number']}{label}")
            status = q.get("status", "")
            sc = status_colors.get(status, (128, 128, 128))
            cv2.putText(vis, f"Q{q['question_number']}:{status}", (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.30, sc, 1)
        return vis
