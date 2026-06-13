"""核心处理流程 — 语法制导自动定位。

流程:
  1. 初始化 task_id / logger / DebugManager
  2. 保存文件，PDF 转图片
  3. document_normalizer: 四角定位、透视矫正
  4. candidate_region_detector: 粉/黑/线层 → 候选区域
  5. region_feature_extractor: 视觉 + OCR + 结构特征
  6. grammar_tokenizer: OCR + CV → 统一 Token
  7. grammar_matcher: 7 种 Grammar Rule 评分
  8. region_type_classifier: 特征 + 语法 → 区域分类
  9. student_info_parser: 学生信息字段 + 准考证号数字格
  10. choice_region_parser: OMR 判读
  11. fill_blank_region_parser: 题号 + 横线切割
  12. subjective_region_parser: 大题分割
  13. composition_grid_parser: 网格分析
  14. layout_graph_builder: 融合 → 布局图
  15. dynamic_template_builder: 生成可复用模板 YAML
  16. export_manager: CSV + Excel 导出
"""

import os
import json
import cv2
from pathlib import Path
from typing import List, Optional
from loguru import logger

from models.sheet_info import SheetInfo, FieldInfo
from utils.file_utils import get_task_dir, save_uploaded_file, is_pdf_file
from utils.image_utils import read_image
from utils.debug_manager import DebugManager
from utils.logger import setup_logger

from core.pdf_converter import PDFConverter
from core.document_normalizer import DocumentNormalizer
from core.candidate_region_detector import CandidateRegionDetector
from core.region_feature_extractor import RegionFeatureExtractor
from core.grammar_tokenizer import GrammarTokenizer
from core.grammar_matcher import GrammarMatcher
from core.region_type_classifier import RegionTypeClassifier
from core.student_info_parser import StudentInfoParser
from core.choice_region_parser import ChoiceRegionParser
from core.fill_blank_region_parser import FillBlankRegionParser
from core.subjective_region_parser import SubjectiveRegionParser
from core.composition_grid_parser import CompositionGridParser
from core.layout_graph_builder import LayoutGraphBuilder
from core.dynamic_template_builder import DynamicTemplateBuilder
from core.export_manager import ExportManager


def process_answer_sheet(
    input_path: str,
    config: dict,
    task_id: Optional[str] = None,
) -> List[SheetInfo]:
    """处理答题卡 — 语法制导自动定位。"""

    # ================================================================
    # 1. 初始化
    # ================================================================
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

    # ================================================================
    # 2. 保存 & PDF 转图片
    # ================================================================
    upload_dir = config["paths"].get("upload_dir", "./temp/uploads")
    saved_path = save_uploaded_file(input_path, upload_dir)

    dpi = config.get("general", {}).get("default_dpi", 200)
    pdf_converter = PDFConverter(dpi=dpi)
    page_images = pdf_converter.convert(saved_path, str(dm.task_dir))

    if not page_images:
        logger.error("无图片可用")
        return []

    logger.info(f"共 {len(page_images)} 页")

    # ================================================================
    # 3-15. 逐页处理
    # ================================================================
    all_sheet_infos = []

    for page_idx, image_path in enumerate(page_images):
        page_num = page_idx + 1
        logger.info(f"--- 处理第 {page_num} 页: {image_path} ---")

        img = read_image(image_path)
        logger.info(f"原始尺寸: {img.shape[1]}x{img.shape[0]}")

        try:
            sheet_info = _process_page(
                img, image_path, page_num, task_id, config, dm,
            )
            all_sheet_infos.append(sheet_info)
        except Exception as e:
            import traceback
            logger.error(f"第 {page_num} 页处理失败: {e}")
            logger.error(traceback.format_exc())

    # ================================================================
    # 16. 导出
    # ================================================================
    try:
        export_mgr = ExportManager()
        export_paths = export_mgr.export(all_sheet_infos, output_dir, task_id)
        dm.copy_output("result.csv", export_paths["csv"])
        dm.copy_output("result.xlsx", export_paths["excel"])
        logger.info(f"导出完成: CSV={export_paths['csv']}, Excel={export_paths['excel']}")
    except Exception as e:
        logger.error(f"导出失败: {e}", exc_info=True)

    logger.info("=" * 50)
    logger.info(f"处理完成 | task_id={task_id} | {len(all_sheet_infos)} 页")
    return all_sheet_infos


def _process_page(
    img, image_path: str, page_num: int, task_id: str,
    config: dict, dm: DebugManager,
) -> SheetInfo:
    """处理单页。"""
    h, w = img.shape[:2]

    # ---- 3. 文档归一化 ----
    normalizer = DocumentNormalizer()
    norm_results = normalizer.normalize(image_path, str(dm.task_dir), debug=dm)
    if norm_results and norm_results[0].get("image") is not None:
        normalized = norm_results[0]["image"]
        logger.info(f"文档归一化: {normalized.shape[1]}x{normalized.shape[0]}")
    else:
        normalized = img
        logger.info("文档归一化跳过（无定位点），使用原始图片")

    dm.save_image(f"normalized_pages/page_{page_num}.png", normalized)

    ocr_cfg = config.get("ocr", {})
    fields_cfg = config.get("fields", {})
    ocr = _init_ocr(ocr_cfg, fields_cfg)

    # ---- 4. 候选区域检测 ----
    region_detector = CandidateRegionDetector()
    candidate_result = region_detector.detect(normalized, debug=dm)
    regions = candidate_result.get("regions", [])
    logger.info(f"候选区域: {len(regions)} 个")
    dm.save_json(f"candidate_regions_p{page_num}.json", candidate_result)

    if not regions:
        logger.warning("未检测到候选区域")
        return _empty_sheet(task_id, page_num, image_path)

    # 过滤: 去掉全页面 layout 容器（source="layout"且覆盖>85%页面）
    img_area = normalized.shape[0] * normalized.shape[1]
    content_regions = [r for r in regions
                       if not (r.get("source") == "layout" and r.get("area", 0) > img_area * 0.85)]
    if not content_regions:
        content_regions = regions  # 兜底
    logger.info(f"过滤后区域: {len(content_regions)} 个 (从 {len(regions)} 个)")

    # ---- 5. 区域特征提取 ----
    feat_extractor = RegionFeatureExtractor(ocr_recognizer=ocr)
    region_features_list = feat_extractor.extract(normalized, content_regions, debug=dm)
    dm.save_json(f"region_features_p{page_num}.json", region_features_list)

    # ---- 6. 语法 Token 化 ----
    tokenizer = GrammarTokenizer(ocr_recognizer=ocr)
    tokens = tokenizer.tokenize(normalized, content_regions, region_features_list, debug=dm)
    dm.save_json(f"grammar_tokens_p{page_num}.json", tokens)

    # ---- 7. 语法匹配 ----
    matcher = GrammarMatcher()
    grammar_matches = matcher.match(tokens, content_regions, region_features_list, debug=dm)
    dm.save_json(f"grammar_matches_p{page_num}.json", grammar_matches)

    # ---- 8. 区域分类 ----
    classifier = RegionTypeClassifier()
    classified_regions = classifier.classify(grammar_matches, region_features_list, debug=dm)
    dm.save_json(f"classified_regions_p{page_num}.json", classified_regions)

    # ---- 9. 学生信息解析 ----
    si_parser = StudentInfoParser(ocr_recognizer=ocr)
    student_info_result = si_parser.parse(
        normalized, classified_regions, grammar_matches, debug=dm,
    )

    # ---- 10. 选择题解析 ----
    omr_cfg = config.get("omr", {})
    choice_parser = ChoiceRegionParser(
        mark_threshold=omr_cfg.get("mark_threshold", 0.18),
        gap_threshold=omr_cfg.get("gap_threshold", 0.08),
        weak_threshold=omr_cfg.get("weak_threshold", 0.10),
        black_v_threshold=omr_cfg.get("black_v_threshold", 90),
    )
    choice_results = choice_parser.parse(
        normalized, classified_regions, grammar_matches, debug=dm,
    )

    # ---- 11. 填空题解析 ----
    fb_parser = FillBlankRegionParser()
    fill_blank_results = fb_parser.parse(
        normalized, classified_regions, grammar_matches, debug=dm,
    )

    # ---- 12. 解答题解析 ----
    subj_parser = SubjectiveRegionParser()
    subjective_results = subj_parser.parse(
        normalized, classified_regions, grammar_matches, debug=dm,
    )

    # ---- 13. 作文格解析 ----
    comp_parser = CompositionGridParser()
    composition_results = comp_parser.parse(
        normalized, classified_regions, grammar_matches, debug=dm,
    )

    # ---- 14. 布局图 ----
    page_info = {
        "page_number": page_num,
        "width": w,
        "height": h,
        "image_path": image_path,
    }
    layout_builder = LayoutGraphBuilder()
    layout_graph = layout_builder.build(
        page_info, classified_regions,
        student_info_result, choice_results,
        fill_blank_results, subjective_results, composition_results,
        debug=dm, page_num=page_num,
    )

    # ---- 15. 动态模板 ----
    template_dir = config.get("template", {}).get(
        "auto_template_dir",
        str(Path(__file__).parent.parent / "templates" / "auto_generated"),
    )
    template_builder = DynamicTemplateBuilder(output_dir=template_dir)
    template = template_builder.build(layout_graph, page_info, debug=dm, page_num=page_num)

    # ---- 构建 SheetInfo ----
    sheet_info = _build_sheet_info(
        task_id, page_num, image_path,
        student_info_result, choice_results, layout_graph,
    )

    return sheet_info


def _init_ocr(ocr_cfg: dict, fields_cfg: dict = None):
    """延迟初始化 OCR（避免模型加载耗时）。"""
    try:
        from core.ocr_recognizer import OCRRecognizer
        return OCRRecognizer(ocr_cfg, fields_cfg or {})
    except Exception as e:
        logger.warning(f"OCR 初始化失败: {e}", exc_info=True)
        return None


def _build_sheet_info(
    task_id: str, page_num: int, image_path: str,
    student_info_result: dict, choice_results: list,
    layout_graph: dict,
) -> SheetInfo:
    """从解析结果构建 SheetInfo。"""
    sheet = SheetInfo(
        file_name=os.path.basename(image_path),
        page_number=page_num,
        task_id=task_id,
        template_id=layout_graph.get("template_id", ""),
    )

    # 学生信息
    fields = student_info_result.get("fields", {})
    for key in ("class_name", "name", "exam_room", "seat_no", "admission_number"):
        f = fields.get(key, {})
        if isinstance(f, dict):
            setattr(sheet, key, FieldInfo(
                field_name=key,
                value=f.get("value", ""),
                confidence=f.get("confidence", 0.0),
            ))

    # 选择题
    all_answers = {}
    all_details = []
    for cr in choice_results:
        for q in cr.get("questions", []):
            qn = q.get("question_number")
            if qn is not None:
                all_answers[qn] = q.get("answer", "")
            all_details.append(q)
    sheet.choice_answers = all_answers
    sheet.choice_details = all_details
    sheet.parse_success = True

    return sheet


def _empty_sheet(task_id: str, page_num: int, image_path: str) -> SheetInfo:
    sheet = SheetInfo(
        file_name=os.path.basename(image_path),
        page_number=page_num,
        task_id=task_id,
        template_id="",
    )
    sheet.error_messages.append("未检测到候选区域")
    return sheet
