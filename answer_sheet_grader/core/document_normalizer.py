"""页面归一化器。

PDF→图片、四角定位点检测、透视矫正、去倾斜、统一resize。
如果四角定位检测失败，使用 resize 兜底，不允许崩溃。
"""

import os
import json
import cv2
import numpy as np
from pathlib import Path
from typing import Optional, List, Tuple
from loguru import logger

from core.pdf_converter import PDFConverter
from utils.debug_manager import DebugManager


class DocumentNormalizer:

    def __init__(self, target_size: Tuple[int, int] = (1500, 1049), dpi: int = 200):
        self.target_size = target_size
        self.target_w, self.target_h = target_size
        self.pdf_converter = PDFConverter(dpi=dpi)

    # ================================================================
    # 主入口
    # ================================================================

    def normalize(
        self,
        input_path: str,
        work_dir: str,
        debug: Optional[DebugManager] = None,
    ) -> List[dict]:
        """归一化所有页面。

        Returns:
            [{"page_index": 0, "image": ndarray, "path": str, "corners": [...]}, ...]
        """
        logger.info(f"开始归一化: {input_path}")

        page_images = self.pdf_converter.convert(input_path, work_dir)
        if not page_images:
            logger.error("无图片可归一化")
            return []

        results = []
        norm_dir = Path(work_dir) / "normalized_pages"
        norm_dir.mkdir(parents=True, exist_ok=True)

        for i, img_path in enumerate(page_images):
            img = cv2.imread(img_path)
            if img is None:
                logger.warning(f"无法读取页面图片: {img_path}")
                continue

            logger.info(f"  第 {i+1} 页: 原始尺寸 {img.shape[1]}x{img.shape[0]}")

            # 尝试四角定位 + 透视矫正
            corners = self._detect_corner_blocks(img)
            if corners is not None and len(corners) == 4:
                logger.info(f"    四角定位成功: {corners}")
                normalized = self._perspective_correct(img, corners)
            else:
                logger.info(f"    四角定位失败，使用 resize 兜底")
                corners = None
                normalized = cv2.resize(img, (self.target_w, self.target_h),
                                        interpolation=cv2.INTER_CUBIC)

            out_path = str(norm_dir / f"page_{i+1}.png")
            cv2.imwrite(out_path, normalized)

            if debug:
                debug.save_image(f"normalized_pages/page_{i+1}.png", normalized)
                debug.save_json(
                    f"normalized_pages/corner_points_page_{i+1}.json",
                    {"corners": corners, "page_index": i},
                )

            results.append({
                "page_index": i,
                "image": normalized,
                "path": out_path,
                "corners": corners,
            })

        logger.info(f"归一化完成: {len(results)} 页")
        return results

    # ================================================================
    # 四角定位块检测
    # ================================================================

    def _detect_corner_blocks(self, image: np.ndarray) -> Optional[List[Tuple[int, int]]]:
        """检测四角黑色定位块，返回 [(x,y), ...] 按 TL, TR, BR, BL 排序。"""
        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 60, 255, cv2.THRESH_BINARY_INV)

        # 只在四角区域搜索（各 15% 边距）
        margin_x = int(w * 0.15)
        margin_y = int(h * 0.15)
        masks = [
            ("TL", 0, 0, margin_x, margin_y),
            ("TR", w - margin_x, 0, w, margin_y),
            ("BR", w - margin_x, h - margin_y, w, h),
            ("BL", 0, h - margin_y, margin_x, h),
        ]

        corners = []
        for name, x1, y1, x2, y2 in masks:
            roi = binary[y1:y2, x1:x2]
            contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            best = None
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < 100 or area > (margin_x * margin_y * 0.6):
                    continue
                peri = cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
                if len(approx) == 4:
                    # 偏移回原图坐标
                    M = cv2.moments(cnt)
                    if M["m00"] > 0:
                        cx = int(M["m10"] / M["m00"]) + x1
                        cy = int(M["m01"] / M["m00"]) + y1
                        corners.append((cx, cy))
                        break

        if len(corners) == 4:
            # 确保顺序: TL, TR, BR, BL
            corners.sort(key=lambda p: p[1])  # 按 y 排序
            top = sorted(corners[:2], key=lambda p: p[0])
            bottom = sorted(corners[2:], key=lambda p: p[0])
            return [top[0], top[1], bottom[1], bottom[0]]

        return None

    # ================================================================
    # 透视矫正
    # ================================================================

    def _perspective_correct(
        self,
        image: np.ndarray,
        src_corners: List[Tuple[int, int]],
    ) -> np.ndarray:
        """使用四角定位点做透视矫正。"""
        src = np.array(src_corners, dtype=np.float32)
        dst = np.array([
            [0, 0],
            [self.target_w - 1, 0],
            [self.target_w - 1, self.target_h - 1],
            [0, self.target_h - 1],
        ], dtype=np.float32)

        M = cv2.getPerspectiveTransform(src, dst)
        result = cv2.warpPerspective(image, M, (self.target_w, self.target_h))
        return result
