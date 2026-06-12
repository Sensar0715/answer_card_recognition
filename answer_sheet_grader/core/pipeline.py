"""核心处理流程。

模板模式唯一流程:
  上传 → resize → 模板匹配(可选) → 学生信息 OCR → 模板 OMR → 导出 CSV/Excel
"""

import os
from pathlib import Path
from typing import List, Optional
from loguru import logger

from models.sheet_info import SheetInfo
from utils.file_utils import get_task_dir, save_uploaded_file, is_pdf_file
from utils.image_utils import read_image, normalize_image, draw_student_info_overlay
from utils.debug_manager import DebugManager
from utils.logger import setup_logger

from core.pdf_converter import PDFConverter
from core.template_loader import TemplateLoader, TemplateConfig
from core.template_matcher import TemplateMatcher
from core.student_info_reader import StudentInfoReader
from core.template_omr_grader import TemplateOMRGrader
from core.exporter import ResultExporter


def process_answer_sheet(
    input_path: str,
    config: dict,
    task_id: Optional[str] = None,
) -> List[SheetInfo]:
    """处理答题卡 — 固定模板模式。

    流程:
    1. 初始化 task_id、logger、DebugManager
    2. 保存文件，PDF 转图片（仅第 1 页）
    3. Resize 图片到模板尺寸
    4. 加载模板
    5. 学生信息 OCR
    6. 模板 OMR 判读
    7. 导出 CSV + Excel
    """
    # ----------------------------------------------------------------
    # 1. 初始化
    # ----------------------------------------------------------------
    debug_dir = config["paths"].get("debug_dir", "./debug")
    task_id, _ = get_task_dir(debug_dir, task_id)

    dm = DebugManager(task_id, debug_dir)
    dm.init_structure()

    setup_logger(task_id=task_id, log_dir=debug_dir,
                 level=config.get("debug", {}).get("log_level", "DEBUG"))

    output_dir = config["paths"].get("output_dir", "./output")
    os.makedirs(output_dir, exist_ok=True)

    logger.info("=" * 50)
    logger.info(f"开始处理 | task_id={task_id} | file={input_path}")

    # ----------------------------------------------------------------
    # 2. 保存 & PDF 转图片
    # ----------------------------------------------------------------
    upload_dir = config["paths"].get("upload_dir", "./temp/uploads")
    saved_path = save_uploaded_file(input_path, upload_dir)

    pdf_converter = PDFConverter(dpi=config["general"].get("default_dpi", 200))
    page_images = pdf_converter.convert(saved_path, str(dm.task_dir))

    if not page_images:
        logger.error("无图片可用")
        return []

    # 仅处理第 1 页
    image_path = page_images[0]
    logger.info(f"处理第 1 页: {image_path}")

    # ----------------------------------------------------------------
    # 3. 加载图片 & resize
    # ----------------------------------------------------------------
    img = read_image(image_path)
    logger.info(f"原始尺寸: {img.shape[1]}x{img.shape[0]}")

    template_cfg = config.get("template", {})
    template_name = template_cfg.get("template_name", "shanghai_math_2025_page1")

    loader = TemplateLoader()
    template = loader.load(template_name)

    # Resize 到模板尺寸
    normalized = normalize_image(img, (template.width, template.height))
    logger.info(f"已归一化: {template.width}x{template.height}")
    dm.save_image("01_normalized.png", normalized)

    # 保存学生信息区域标注图
    info_overlay = draw_student_info_overlay(normalized, template)
    dm.save_image("02_student_info_overlay.png", info_overlay)

    # ----------------------------------------------------------------
    # 4. 学生信息 OCR
    # ----------------------------------------------------------------
    sheet_info = SheetInfo(
        file_name=os.path.basename(input_path),
        page_number=1,
        task_id=task_id,
        template_id=template.template_id,
    )

    try:
        from core.ocr_recognizer import OCRRecognizer
        ocr_cfg = config.get("ocr", {})
        fields_cfg = config.get("fields", {})
        ocr = OCRRecognizer(ocr_cfg, fields_cfg)

        reader = StudentInfoReader(ocr)
        fields = reader.read(normalized, template, debug=dm)

        sheet_info.class_name = fields.get("class_name")
        sheet_info.name = fields.get("name")
        sheet_info.seat_no = fields.get("seat_no")
        sheet_info.admission_number = fields.get("admission_number")

        logger.info(
            f"学生信息: 班级={sheet_info.class_name.value if sheet_info.class_name else '?'}, "
            f"姓名={sheet_info.name.value if sheet_info.name else '?'}, "
            f"座位号={sheet_info.seat_no.value if sheet_info.seat_no else '?'}, "
            f"准考证号={sheet_info.admission_number.value if sheet_info.admission_number else '?'}"
        )
    except Exception as e:
        logger.error(f"学生信息 OCR 失败: {e}", exc_info=True)
        sheet_info.error_messages.append(f"OCR error: {e}")

    # ----------------------------------------------------------------
    # 5. 模板 OMR 判读
    # ----------------------------------------------------------------
    omr_cfg = config.get("omr", {})
    omr = TemplateOMRGrader(
        mark_threshold=omr_cfg.get("mark_threshold", 0.18),
        gap_threshold=omr_cfg.get("gap_threshold", 0.08),
        weak_threshold=omr_cfg.get("weak_threshold", 0.10),
        black_v_threshold=omr_cfg.get("black_v_threshold", 90),
        max_single_marked=omr_cfg.get("max_single_marked", 1),
    )

    try:
        answers, details, omr_scores = omr.grade(normalized, template, debug=dm)
        sheet_info.choice_answers = answers
        sheet_info.choice_details = details
        sheet_info.parse_success = True

        logger.info(f"OMR 完成: {answers}")
    except Exception as e:
        logger.error(f"OMR 判读失败: {e}", exc_info=True)
        sheet_info.error_messages.append(f"OMR error: {e}")

    # ----------------------------------------------------------------
    # 6. 导出 CSV + Excel
    # ----------------------------------------------------------------
    exporter = ResultExporter()
    try:
        export_paths = exporter.export([sheet_info], output_dir, task_id)
        dm.copy_output("06_result.csv", export_paths["csv"])
        dm.copy_output("07_result.xlsx", export_paths["excel"])
        logger.info(f"导出完成: CSV={export_paths['csv']}, Excel={export_paths['excel']}")
    except Exception as e:
        logger.error(f"导出失败: {e}", exc_info=True)

    logger.info("=" * 50)
    logger.info(f"处理完成 | task_id={task_id}")

    return [sheet_info]
