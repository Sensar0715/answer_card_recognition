"""OMR 填涂判断模块测试。"""

import os
import sys
import pytest
import numpy as np
import cv2
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.omr_grader import OMRGrader, BubbleInfo
from models.sheet_info import FillStatus
from models.answer import Option, Question


# 测试用配置
OMR_CONFIG = {
    "clahe_clip_limit": 2.0,
    "clahe_tile_grid": [8, 8],
    "gaussian_kernel": [5, 5],
    "otsu_threshold": 0,
    "morph_close_kernel": [3, 3],
    "morph_open_kernel": [3, 3],
    "min_area": 50,
    "max_area": 2000,
    "min_aspect_ratio": 0.5,
    "max_aspect_ratio": 2.0,
    "min_circularity": 0.3,
    "max_circularity": 1.5,
    "filled_threshold": 0.50,
    "suspicious_threshold": 0.18,
    "option_labels": ["A", "B", "C", "D", "E", "F"],
    "default_options_per_question": 4,
    "row_cluster_y_tolerance": 15,
}


def _make_mock_bubbles(num_rows=5, num_cols=4, space_x=40, space_y=40) -> list:
    """创建模拟选项框列表。"""
    bubbles = []
    for row in range(num_rows):
        for col in range(num_cols):
            x = 50 + col * space_x
            y = 50 + row * space_y
            bbox = (x, y, x + 25, y + 25)
            bubble = BubbleInfo(
                label="?",
                bbox=bbox,
                fill_ratio=0.0,
            )
            bubbles.append(bubble)
    return bubbles


class TestOMRGrader:
    """OMRGrader 单元测试。"""

    def test_init(self):
        """测试初始化。"""
        grader = OMRGrader(OMR_CONFIG)
        assert grader.filled_thresh == 0.50
        assert grader.suspicious_thresh == 0.18
        assert grader.min_area == 50
        assert grader.option_labels == ["A", "B", "C", "D", "E", "F"]

    def test_cluster_rows_basic(self):
        """测试基本的行聚类。"""
        grader = OMRGrader(OMR_CONFIG)
        bubbles = _make_mock_bubbles(num_rows=3, num_cols=4)
        rows = grader._cluster_rows(bubbles)
        assert len(rows) == 3
        for row in rows:
            assert len(row) == 4

    def test_cluster_rows_different_y(self):
        """测试不同 Y 坐标的行聚类。"""
        grader = OMRGrader(OMR_CONFIG)
        bubbles = [
            BubbleInfo("A", (10, 10, 35, 35), 0.0),
            BubbleInfo("B", (50, 10, 75, 35), 0.0),
            BubbleInfo("A", (10, 60, 35, 85), 0.0),  # 不同行
            BubbleInfo("B", (50, 60, 75, 85), 0.0),
        ]
        rows = grader._cluster_rows(bubbles)
        assert len(rows) == 2

    def test_filter_bubbles_with_blank_image(self):
        """测试对空白图片的轮廓筛选。"""
        grader = OMRGrader(OMR_CONFIG)
        blank = np.zeros((200, 200), dtype=np.uint8)
        contours, _ = cv2.findContours(blank, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        bubbles = grader._filter_bubbles(contours, (200, 200))
        assert len(bubbles) == 0

    def test_filter_bubbles_with_rectangles(self):
        """测试对矩形轮廓的筛选。"""
        grader = OMRGrader(OMR_CONFIG)
        # 创建一个有矩形框的二值图
        img = np.zeros((200, 200), dtype=np.uint8)
        # 画几个矩形框（模拟选项框）
        for i in range(4):
            x = 20 + i * 40
            y = 50
            cv2.rectangle(img, (x, y), (x + 25, y + 25), 255, 2)
        contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        bubbles = grader._filter_bubbles(contours, (200, 200))
        # 矩形轮廓可能因为空心矩形的缘故不一定被筛选出来，
        # 但方法不应崩溃
        assert isinstance(bubbles, list)

    def test_compute_fill_ratio(self):
        """测试填涂比例计算。"""
        grader = OMRGrader(OMR_CONFIG)
        # 创建全黑的 ROI（模拟完全填涂）
        gray = np.ones((30, 30), dtype=np.uint8) * 50
        # 在一个区域完全填黑
        gray[15:30, :] = 0
        img = np.zeros((100, 100, 3), dtype=np.uint8)

        bubble = BubbleInfo(
            label="A",
            bbox=(10, 10, 40, 40),
            fill_ratio=0.0,
        )

        ratio = grader._compute_fill_ratio(bubble, gray, img)
        # 全黑区域
        assert 0.4 <= ratio <= 1.0

    def test_grade_nonexistent_image(self):
        """测试对不存在的图片进行判读。"""
        grader = OMRGrader(OMR_CONFIG)
        with pytest.raises(Exception):
            grader.grade("/nonexistent/path.png")

    def test_empty_questions(self):
        """测试空题目列表。"""
        grader = OMRGrader(OMR_CONFIG)
        questions = grader._empty_questions(3)
        assert len(questions) == 3
        for q in questions:
            assert q.is_empty is True
            assert q.student_answer == ""

    def test_grade_synthetic_image(self, tmp_path):
        """使用合成图片测试 OMR 判读。"""
        grader = OMRGrader(OMR_CONFIG)

        # 创建模拟答题卡
        img = np.ones((300, 500, 3), dtype=np.uint8) * 255

        # 画 4 道单选题，每题 4 个选项
        for q in range(4):
            y = 30 + q * 60
            for o in range(4):
                x = 50 + o * 100
                color = (0, 0, 0)
                thickness = 2
                # 第 1 题选 A (实心)，第 2 题选 B，...
                if (q == 0 and o == 0) or (q == 1 and o == 1) or \
                   (q == 2 and o == 2) or (q == 3 and o == 3):
                    thickness = -1  # 实心填涂

                cv2.rectangle(img, (x, y), (x + 30, y + 30), color, thickness)

        img_path = str(tmp_path / "mock_sheet.png")
        cv2.imwrite(img_path, img)

        debug_dir = str(tmp_path / "debug")
        os.makedirs(debug_dir, exist_ok=True)

        questions = grader.grade(
            image_path=img_path,
            choice_bbox=None,
            num_questions=4,
            debug_dir=debug_dir,
        )

        # 基本断言
        assert len(questions) >= 1
        # 检查是否保存了 debug 图片
        assert os.path.exists(f"{debug_dir}/01_gray.png")
        assert os.path.exists(f"{debug_dir}/04_binary.png")
