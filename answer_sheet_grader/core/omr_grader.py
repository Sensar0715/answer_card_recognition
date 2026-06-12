"""OMR 填涂判断模块。

使用 OpenCV 对选择题选项框进行检测和填涂判断。

图像处理流程:
1. 灰度化
2. CLAHE 对比度增强
3. 高斯滤波
4. Otsu 二值化
5. 形态学闭运算 + 开运算
6. 轮廓检测
7. 按面积/宽高比/圆形度筛选选项框
8. 按 Y 坐标聚类为题目行
9. 按 X 坐标排序为 A/B/C/D/E/F
10. 计算每个选项的 fill_ratio
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple
from dataclasses import dataclass
from loguru import logger

from models.sheet_info import FillStatus
from models.answer import Option, Question
from utils.image_utils import read_image, save_image


@dataclass
class BubbleInfo:
    """检测到的选项框信息。"""
    label: str              # A / B / C / D / E / F
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    fill_ratio: float       # 填涂比例
    status: FillStatus = FillStatus.EMPTY
    confidence: float = 0.0


class OMRGrader:
    """OMR 填涂判别器。"""

    def __init__(self, config: dict):
        """
        Args:
            config: omr 配置（来自 config.yaml）
        """
        # CLAHE 参数
        self.clahe_clip = config.get("clahe_clip_limit", 2.0)
        self.clahe_grid = tuple(config.get("clahe_tile_grid", [8, 8]))
        # 高斯滤波
        self.gaussian_kernel = tuple(config.get("gaussian_kernel", [5, 5]))
        # Otsu
        self.otsu_thresh = config.get("otsu_threshold", 0)
        # 形态学
        self.close_kernel = tuple(config.get("morph_close_kernel", [3, 3]))
        self.open_kernel = tuple(config.get("morph_open_kernel", [3, 3]))
        # 筛选
        self.min_area = config.get("min_area", 50)
        self.max_area = config.get("max_area", 2000)
        self.min_aspect = config.get("min_aspect_ratio", 0.5)
        self.max_aspect = config.get("max_aspect_ratio", 2.0)
        self.min_circ = config.get("min_circularity", 0.3)
        self.max_circ = config.get("max_circularity", 1.5)
        # 阈值
        self.filled_thresh = config.get("filled_threshold", 0.50)
        self.suspicious_thresh = config.get("suspicious_threshold", 0.18)
        # 选项
        self.option_labels = config.get("option_labels", ["A", "B", "C", "D", "E", "F"])
        self.default_options = config.get("default_options_per_question", 4)
        # 聚类
        self.y_tolerance = config.get("row_cluster_y_tolerance", 15)

    # ================================================================
    # 核心方法
    # ================================================================

    def grade(
        self,
        image_path: str,
        choice_bbox: Optional[Tuple[int, int, int, int]] = None,
        num_questions: Optional[int] = None,
        debug_dir: Optional[str] = None,
    ) -> List[Question]:
        """对答题卡进行 OMR 判读。

        Args:
            image_path: 答题卡图片路径（或选择题区域图片路径）
            choice_bbox: 选择题区域的 bbox，为 None 则整图处理
            num_questions: 预期题目数，为 None 则自动推断
            debug_dir: debug 输出目录，保存中间图片

        Returns:
            判读后的 Question 列表
        """
        img = read_image(image_path)

        # 如果提供了 choice_bbox，先裁剪
        if choice_bbox is not None:
            from utils.image_utils import crop_by_bbox
            img = crop_by_bbox(img, choice_bbox, margin=5)
            logger.debug(f"裁剪选择题区域: {choice_bbox} -> shape={img.shape}")

        if img.size == 0:
            logger.error("裁剪后图片为空")
            return []

        # 图像处理流程
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if debug_dir:
            save_image(gray, f"{debug_dir}/01_gray.png")

        # CLAHE 增强
        clahe = cv2.createCLAHE(clipLimit=self.clahe_clip, tileGridSize=self.clahe_grid)
        enhanced = clahe.apply(gray)
        if debug_dir:
            save_image(enhanced, f"{debug_dir}/02_clahe.png")

        # 高斯滤波
        blurred = cv2.GaussianBlur(enhanced, self.gaussian_kernel, 0)
        if debug_dir:
            save_image(blurred, f"{debug_dir}/03_blurred.png")

        # Otsu 二值化
        if self.otsu_thresh > 0:
            _, binary = cv2.threshold(blurred, self.otsu_thresh, 255, cv2.THRESH_BINARY_INV)
        else:
            _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        if debug_dir:
            save_image(binary, f"{debug_dir}/04_binary.png")

        # 形态学闭运算（填充小洞）
        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, self.close_kernel)
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_kernel)
        if debug_dir:
            save_image(closed, f"{debug_dir}/05_closed.png")

        # 形态学开运算（去除噪点）
        open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, self.open_kernel)
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, open_kernel)
        if debug_dir:
            save_image(opened, f"{debug_dir}/06_opened.png")

        # 轮廓检测
        contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        logger.debug(f"检测到 {len(contours)} 个轮廓")

        # 筛选候选选项框
        bubbles = self._filter_bubbles(contours, img.shape)
        logger.info(f"筛选后共 {len(bubbles)} 个候选选项框")

        if not bubbles:
            logger.warning("未检测到有效选项框")
            return self._empty_questions(num_questions or 0)

        # 按 Y 坐标聚类为题目行
        questions = self._cluster_to_questions(
            bubbles, img, gray, num_questions,
        )

        # 可视化
        if debug_dir:
            self._visualize_bubbles(img, bubbles, questions, f"{debug_dir}/07_bubbles.png")

        return questions

    # ================================================================
    # 气泡筛选
    # ================================================================

    def _filter_bubbles(
        self,
        contours: list,
        image_shape: Tuple[int, int],
    ) -> List[BubbleInfo]:
        """根据面积、宽高比、圆形度筛选候选选项框。"""
        bubbles = []
        h, w = image_shape[:2]

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area or area > self.max_area:
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            # 过滤边框附近的噪点
            if x < 5 or y < 5 or x + bw > w - 5 or y + bh > h - 5:
                continue

            aspect = bw / bh if bh > 0 else 0
            if aspect < self.min_aspect or aspect > self.max_aspect:
                continue

            perimeter = cv2.arcLength(cnt, True)
            if perimeter == 0:
                continue
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            if circularity < self.min_circ or circularity > self.max_circ:
                continue

            # 计算 fill_ratio（区域内非零像素比例）
            # 创建该选项框的 mask
            mask = np.zeros((bh, bw), dtype=np.uint8)
            shifted_cnt = cnt - [x, y]
            cv2.drawContours(mask, [shifted_cnt], -1, 255, -1)

            # 从二值图中取对应区域
            # 需要重新生成二值图来计算 fill_ratio
            fill_ratio = 0.0

            bubbles.append(BubbleInfo(
                label="?",
                bbox=(x, y, x + bw, y + bh),
                fill_ratio=fill_ratio,
            ))

        return bubbles

    # ================================================================
    # 聚类 + 判读
    # ================================================================

    def _cluster_to_questions(
        self,
        bubbles: List[BubbleInfo],
        original_img: np.ndarray,
        gray_img: np.ndarray,
        num_questions: Optional[int],
    ) -> List[Question]:
        """将气泡聚类为题目行，分配标签并判断填涂。"""
        if not bubbles:
            return []

        # 1. 按 Y 坐标排序、聚类
        bubbles.sort(key=lambda b: (b.bbox[1], b.bbox[0]))
        rows = self._cluster_rows(bubbles)

        # 2. 每行按 X 坐标排序，分配 A/B/C/D/E/F 标签
        questions = []
        for i, row_bubbles in enumerate(rows):
            if len(row_bubbles) < 2:
                continue

            row_bubbles.sort(key=lambda b: b.bbox[0])

            # 分配选项标签
            options = []
            for j, b in enumerate(row_bubbles):
                label = self.option_labels[j] if j < len(self.option_labels) else f"_{j}"
                b.label = label

                # 计算 fill_ratio
                fill_ratio = self._compute_fill_ratio(b, gray_img, original_img)
                b.fill_ratio = fill_ratio

                # 判断状态
                if fill_ratio >= self.filled_thresh:
                    b.status = FillStatus.FILLED
                    b.confidence = fill_ratio
                elif fill_ratio >= self.suspicious_thresh:
                    b.status = FillStatus.SUSPICIOUS
                    b.confidence = fill_ratio
                else:
                    b.status = FillStatus.EMPTY
                    b.confidence = 1.0 - fill_ratio

                options.append(Option(
                    label=label,
                    fill_ratio=fill_ratio,
                    status=b.status,
                    bbox=b.bbox,
                    confidence=b.confidence,
                ))

            # 计算考生答案
            filled_labels = [o.label for o in options if o.status == FillStatus.FILLED]
            suspicious_labels = [o.label for o in options if o.status == FillStatus.SUSPICIOUS]
            answer = "".join(filled_labels)

            question = Question(
                question_number=i + 1,
                options=options,
                student_answer=answer,
                is_multi=len(filled_labels) > 1,
                is_empty=len(filled_labels) == 0 and len(suspicious_labels) == 0,
                is_suspicious=len(suspicious_labels) > 0,
                confidence=float(np.mean([o.confidence for o in options])) if options else 0.0,
                region_bbox=(
                    min(b.bbox[0] for b in row_bubbles),
                    min(b.bbox[1] for b in row_bubbles),
                    max(b.bbox[2] for b in row_bubbles),
                    max(b.bbox[3] for b in row_bubbles),
                ),
            )
            questions.append(question)

        return questions

    def _cluster_rows(self, bubbles: List[BubbleInfo]) -> List[List[BubbleInfo]]:
        """按 Y 坐标聚类为题目行。"""
        if not bubbles:
            return []

        bubbles.sort(key=lambda b: b.bbox[1])
        rows = []
        current_row = [bubbles[0]]
        prev_y = (bubbles[0].bbox[1] + bubbles[0].bbox[3]) // 2

        for b in bubbles[1:]:
            cur_y = (b.bbox[1] + b.bbox[3]) // 2
            if abs(cur_y - prev_y) <= self.y_tolerance:
                current_row.append(b)
            else:
                rows.append(current_row)
                current_row = [b]
                prev_y = cur_y

        rows.append(current_row)
        return rows

    def _compute_fill_ratio(
        self,
        bubble: BubbleInfo,
        gray_img: np.ndarray,
        original_img: np.ndarray,
    ) -> float:
        """计算选项框的填涂比例。

        使用自适应阈值法计算黑色像素占比。
        """
        x1, y1, x2, y2 = bubble.bbox
        roi = gray_img[y1:y2, x1:x2]
        if roi.size == 0:
            return 0.0

        # 对 ROI 单独做 Otsu 二值化
        _, roi_bin = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        total = roi_bin.size
        filled = cv2.countNonZero(roi_bin)
        return filled / total if total > 0 else 0.0

    # ================================================================
    # 可视化
    # ================================================================

    def _visualize_bubbles(
        self,
        img: np.ndarray,
        bubbles: List[BubbleInfo],
        questions: List[Question],
        output_path: str,
    ):
        """在图片上可视化选项框检测和填涂结果。"""
        vis = img.copy()

        for q in questions:
            for opt in q.options:
                x1, y1, x2, y2 = opt.bbox

                if opt.status == FillStatus.FILLED:
                    color = (0, 0, 255)  # 红 = 已填涂
                elif opt.status == FillStatus.SUSPICIOUS:
                    color = (0, 255, 255)  # 黄 = 疑似
                else:
                    color = (0, 255, 0)  # 绿 = 未填涂

                cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
                label = f"{opt.label}({opt.fill_ratio:.2f})"
                cv2.putText(
                    vis, label, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1,
                )

        save_image(vis, output_path)

    # ================================================================
    # 兜底
    # ================================================================

    def _empty_questions(self, num: int) -> List[Question]:
        """返回空题目列表。"""
        return [
            Question(
                question_number=i + 1,
                options=[],
                student_answer="",
                is_empty=True,
                confidence=0.0,
            )
            for i in range(num)
        ]
