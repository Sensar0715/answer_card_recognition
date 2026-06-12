"""图像工具函数。"""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple
from loguru import logger


def read_image(image_path: str) -> np.ndarray:
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"图片不存在: {image_path}")
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"无法读取图片: {image_path}")
    return img


def save_image(image: np.ndarray, output_path: str) -> str:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)
    return str(path)


def crop_by_bbox(image: np.ndarray, bbox: tuple, margin: int = 0) -> np.ndarray:
    x1, y1, x2, y2 = [int(v) for v in bbox]
    h, w = image.shape[:2]
    x1, y1 = max(0, x1 - margin), max(0, y1 - margin)
    x2, y2 = min(w, x2 + margin), min(h, y2 + margin)
    if x1 >= x2 or y1 >= y2:
        raise ValueError(f"无效裁剪区域: {bbox}")
    return image[y1:y2, x1:x2]


def draw_bbox(
    image: np.ndarray,
    bbox: tuple,
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
    label: Optional[str] = None,
) -> np.ndarray:
    x1, y1, x2, y2 = [int(v) for v in bbox]
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
    if label:
        font_scale = 0.35
        cv2.putText(image, label, (x1, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 1)
    return image


def normalize_image(image: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    return cv2.resize(image, target_size, interpolation=cv2.INTER_CUBIC)


def draw_student_info_overlay(image: np.ndarray, template) -> np.ndarray:
    """绘制学生信息区域的标注框。

    用于 02_student_info_overlay.png。
    """
    vis = image.copy()

    for field_name, bbox, color in [
        ("班级", template.class_name_bbox, (255, 0, 0)),
        ("姓名", template.name_bbox, (0, 0, 255)),
        ("座位号", template.seat_no_bbox, (0, 255, 0)),
    ]:
        if bbox:
            draw_bbox(vis, bbox, color=color, thickness=2, label=field_name)

    # 准考证号整体框
    if template.admission_bbox:
        draw_bbox(vis, template.admission_bbox, color=(255, 255, 0), thickness=2, label="准考证号")

    # 准考证号逐格
    for i, cell in enumerate(template.admission_cells):
        draw_bbox(vis, cell, color=(200, 100, 0), thickness=1, label=f"{i+1}")

    return vis
