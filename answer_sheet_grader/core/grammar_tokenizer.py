"""语法分词器。

将 OCR 和 OpenCV 检测结果转换为统一的 Grammar Token。
Token 类型: field_label, question_number, option_label, option_slot,
            answer_line, score, large_answer_box, composition_grid,
            digit_cell, barcode_area
"""

import re
import cv2
import numpy as np
from typing import Optional, List, Dict, Tuple
from loguru import logger
from utils.debug_manager import DebugManager


# ================================================================
# Token 数据类（使用 dict 保持序列化简单）
# ================================================================

def make_token(token_type: str, text: str = "", bbox: Tuple[int, int, int, int] = None,
               **kwargs) -> dict:
    t = {"type": token_type, "text": text, "bbox": list(bbox) if bbox else []}
    t.update(kwargs)
    return t


class GrammarTokenizer:

    def __init__(self, ocr_recognizer=None):
        self.ocr = ocr_recognizer
        self.field_label_map = {
            "班级": "class_name", "姓名": "name", "座位号": "seat_no",
            "准考证号": "admission_number", "考生号": "admission_number",
            "考场号": "exam_room", "学校": "school",
        }
        self.option_letters = list("ABCDEFGH")
        self.score_pattern = re.compile(r'(\d+)\s*分|满分\s*(\d+)')
        self.qnumber_pattern = re.compile(r'^(\d{1,2})\b')

    # ================================================================
    # 主入口
    # ================================================================

    def tokenize(
        self,
        image: np.ndarray,
        regions: List[dict],
        region_features: List[dict],
        debug: Optional[DebugManager] = None,
    ) -> List[dict]:
        """对整张图片生成 grammar tokens。

        Returns:
            List of token dicts
        """
        logger.info("开始语法分词")
        tokens = []

        # 1. OCR tokens
        ocr_tokens = self._tokenize_from_ocr(image)
        tokens.extend(ocr_tokens)

        # 2. Visual tokens
        visual_tokens = self._tokenize_from_visual(image, regions)
        tokens.extend(visual_tokens)

        # 3. 关联 region_id
        self._assign_regions(tokens, regions)

        type_counts = {}
        for tk in tokens:
            t = tk["type"]
            type_counts[t] = type_counts.get(t, 0) + 1
        logger.info(f"生成 {len(tokens)} 个 token: {type_counts}")

        return tokens

    # ================================================================
    # OCR → Token
    # ================================================================

    def _tokenize_from_ocr(self, image: np.ndarray) -> List[dict]:
        tokens = []
        if self.ocr is None:
            return tokens

        try:
            results = self.ocr.ocr_image(image)
        except Exception as e:
            logger.warning(f"OCR tokenize 失败: {e}")
            return tokens

        if not results:
            return tokens

        for item in results:
            if len(item) < 2:
                continue
            bbox_poly = item[0]
            text_info = item[1]
            text = text_info[0] if isinstance(text_info, (list, tuple)) else str(text_info)
            conf = float(text_info[1]) if isinstance(text_info, (list, tuple)) and len(text_info) >= 2 else 0.5
            text_clean = text.strip()

            # 将 polygon bbox 转为 rect bbox
            if bbox_poly and len(bbox_poly) >= 4:
                rect_bbox = self._poly_to_rect(bbox_poly)
            else:
                rect_bbox = [0, 0, 0, 0]

            # --- FieldLabelToken ---
            for label_text, field_name in self.field_label_map.items():
                if label_text in text_clean:
                    tokens.append(make_token("field_label", text=text_clean,
                                             bbox=rect_bbox,
                                             field_name=field_name,
                                             confidence=conf))
                    break

            # --- QuestionNumberToken ---
            m = self.qnumber_pattern.match(text_clean)
            if m:
                num = int(m.group(1))
                if 1 <= num <= 60:
                    tokens.append(make_token("question_number", text=text_clean,
                                             bbox=rect_bbox, number=num, confidence=conf))

            # --- OptionLabelToken ---
            if len(text_clean) == 1 and text_clean.upper() in self.option_letters:
                tokens.append(make_token("option_label", text=text_clean,
                                         bbox=rect_bbox,
                                         letter=text_clean.upper(),
                                         confidence=conf))

            # --- ScoreToken ---
            sm = self.score_pattern.search(text_clean)
            if sm:
                val = int(sm.group(1) or sm.group(2))
                tokens.append(make_token("score", text=text_clean,
                                         bbox=rect_bbox, score=val, confidence=conf))

            # --- BarcodeToken ---
            if "贴条形码区" in text_clean:
                tokens.append(make_token("barcode_area", text=text_clean,
                                         bbox=rect_bbox, confidence=conf))

        return tokens

    # ================================================================
    # Visual → Token
    # ================================================================

    def _tokenize_from_visual(self, image: np.ndarray,
                              regions: List[dict]) -> List[dict]:
        tokens = []
        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # --- OptionSlotToken: 检测小矩形框（选项填涂框） ---
        _, binary = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            rx, ry, rw, rh = cv2.boundingRect(cnt)
            # 选项框特征：小矩形，宽高比接近 1
            if not (6 < rw < 35 and 6 < rh < 35):
                continue
            ar = rw / rh if rh > 0 else 0
            if not (0.5 < ar < 2.0):
                continue
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
            if 3 <= len(approx) <= 6:
                tokens.append(make_token("option_slot",
                                         bbox=(rx, ry, rx + rw, ry + rh),
                                         letter=""))

        # --- AnswerLineToken: 检测横线 ---
        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 1))
        h_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel)
        line_contours, _ = cv2.findContours(h_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in line_contours:
            rx, ry, rw, rh = cv2.boundingRect(cnt)
            if rw > 30 and rh <= 4:
                tokens.append(make_token("answer_line",
                                         bbox=(rx, ry - 3, rx + rw, ry + rh + 6),
                                         length=rw))

        # --- LargeBoxToken: 大矩形框 ---
        large_contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in large_contours:
            rx, ry, rw, rh = cv2.boundingRect(cnt)
            if rw > w * 0.25 and rh > h * 0.15:
                peri = cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
                if len(approx) >= 4:
                    tokens.append(make_token("large_answer_box",
                                             bbox=(rx, ry, rx + rw, ry + rh)))

        # --- DigitCellToken: 连续数字格 ---
        digit_cells = self._detect_digit_cell_tokens(binary, w, h)
        tokens.extend(digit_cells)

        # --- GridToken: 作文格 ---
        grid_tokens = self._detect_grid_tokens(gray, w, h)
        tokens.extend(grid_tokens)

        return tokens

    def _detect_digit_cell_tokens(self, binary: np.ndarray, w: int, h: int) -> List[dict]:
        tokens = []
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cells = []
        for cnt in contours:
            rx, ry, rw, rh = cv2.boundingRect(cnt)
            if 8 < rw < 30 and 10 < rh < 35:
                ar = rw / rh if rh > 0 else 0
                if 0.5 < ar < 2.0:
                    cells.append((rx, ry, rw, rh))

        if len(cells) < 3:
            return tokens

        # 按 y 聚类找同行 cell
        cells.sort(key=lambda c: c[1])
        clusters = []
        cur = [cells[0]]
        for c in cells[1:]:
            if abs(c[1] - cur[0][1]) < 10:
                cur.append(c)
            else:
                if len(cur) >= 3:
                    clusters.append(cur)
                cur = [c]
        if len(cur) >= 3:
            clusters.append(cur)

        # 只取最大的一个 cluster
        if clusters:
            best = max(clusters, key=len)
            for rx, ry, rw, rh in best:
                tokens.append(make_token("digit_cell",
                                         bbox=(rx, ry, rx + rw, ry + rh)))
        return tokens

    def _detect_grid_tokens(self, gray: np.ndarray, w: int, h: int) -> List[dict]:
        tokens = []
        edges = cv2.Canny(gray, 50, 150)
        edge_density = cv2.countNonZero(edges) / (w * h)

        # 高密度边缘 + 规律网格 → 作文格
        if edge_density > 0.08:
            h_proj = np.sum(edges, axis=1)
            v_proj = np.sum(edges, axis=0)
            h_thresh = np.mean(h_proj) * 1.2
            v_thresh = np.mean(v_proj) * 1.2
            h_peaks = np.where(h_proj > h_thresh)[0]
            v_peaks = np.where(v_proj > v_thresh)[0]
            rows = len(self._cluster_1d(h_peaks, 5))
            cols = len(self._cluster_1d(v_peaks, 5))

            if rows > 8 and cols > 10:
                # 估算网格 bbox
                y1 = max(0, min(h_peaks, default=0) - 5)
                y2 = min(h, max(h_peaks, default=h) + 5)
                x1 = max(0, min(v_peaks, default=0) - 5)
                x2 = min(w, max(v_peaks, default=w) + 5)
                tokens.append(make_token("composition_grid",
                                         bbox=(x1, y1, x2, y2),
                                         rows=rows, cols=cols))
        return tokens

    @staticmethod
    def _cluster_1d(points: np.ndarray, min_gap: int) -> list:
        if len(points) == 0:
            return []
        pts = sorted(set(int(p) for p in points))
        clusters = [[pts[0]]]
        for p in pts[1:]:
            if p - clusters[-1][-1] <= min_gap:
                clusters[-1].append(p)
            else:
                clusters.append([p])
        return clusters

    # ================================================================
    # 辅助
    # ================================================================

    def _assign_regions(self, tokens: List[dict], regions: List[dict]):
        """为每个 token 分配所属 region_id（优先最小包含区域）。"""
        for token in tokens:
            bbox = token.get("bbox")
            if not bbox or len(bbox) < 4:
                continue
            best_rid = ""
            best_overlap = 0.0
            best_area = float("inf")
            tx1, ty1, tx2, ty2 = bbox
            for region in regions:
                rx1, ry1, rx2, ry2 = region["bbox"]
                ox1 = max(tx1, rx1)
                oy1 = max(ty1, ry1)
                ox2 = min(tx2, rx2)
                oy2 = min(ty2, ry2)
                inter = max(0, ox2 - ox1) * max(0, oy2 - oy1)
                t_area = (tx2 - tx1) * (ty2 - ty1)
                overlap = inter / t_area if t_area > 0 else 0
                r_area = (rx2 - rx1) * (ry2 - ry1)
                # 优先 overlap 高的，相同 overlap 时选面积更小的（更具体）
                if overlap > best_overlap or (abs(overlap - best_overlap) < 0.001 and r_area < best_area):
                    best_overlap = overlap
                    best_area = r_area
                    best_rid = region["region_id"]
            token["region_id"] = best_rid

    @staticmethod
    def _poly_to_rect(poly) -> Tuple[int, int, int, int]:
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        return (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))
