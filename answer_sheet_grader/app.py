"""Streamlit Web 界面 — 上海数学答题卡模板识别。"""

import os
import sys
import json
import yaml
from pathlib import Path
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.pipeline import process_answer_sheet
from utils.file_utils import ensure_dir

st.set_page_config(
    page_title="答题卡识别系统",
    page_icon="📝",
    layout="wide",
)


def load_config() -> dict:
    config_path = Path(__file__).parent / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


config = load_config()

# 确保必要 key 存在（防御旧缓存）
config.setdefault("template", {"template_name": "shanghai_math_2025_page1"})
config.setdefault("debug", {"enabled": True, "log_level": "DEBUG"})
config.setdefault("paths", {"upload_dir": "./temp/uploads", "output_dir": "./output", "debug_dir": "./debug"})
config.setdefault("ocr", {"engine": "paddleocr", "lang": "ch", "use_gpu": False, "use_textline_orientation": True})
config.setdefault("fields", {})
config.setdefault("omr", {"mark_threshold": 0.18, "gap_threshold": 0.08, "weak_threshold": 0.10, "black_v_threshold": 90, "max_single_marked": 1})
config.setdefault("general", {"default_dpi": 200})

# ----------------------------------------------------------------
# 侧边栏
# ----------------------------------------------------------------
st.sidebar.title("📝 答题卡识别")
st.sidebar.markdown("---")

uploaded_file = st.sidebar.file_uploader(
    "上传答题卡",
    type=["jpg", "jpeg", "png", "bmp", "tiff", "tif", "pdf"],
)

template_name = st.sidebar.text_input(
    "模板 ID",
    value="shanghai_math_2025_page1",
    help="templates/ 目录下的模板文件名（不含 .yaml）",
)

debug_mode = st.sidebar.checkbox("Debug 模式", value=True)
st.sidebar.caption("模板: shanghai_math_2025_page1")
st.sidebar.caption("选择题: 13-16 | 单选")

# ----------------------------------------------------------------
# 主页面
# ----------------------------------------------------------------
st.title("📝 答题卡识别与自动阅卷系统")
st.markdown("2025 上海数学答题卡 · 固定模板模式 · 选择题 13–16")

if uploaded_file is None:
    st.info("👈 上传答题卡图片或 PDF")
    st.markdown("""
    ### 当前模板

    | 字段 | 说明 |
    |------|------|
    | 模板 | shanghai_math_2025_page1 |
    | 选择题 | Q13, Q14, Q15, Q16（单选题） |
    | 学生信息 | 班级、姓名、座位号、准考证号 |

    ### Debug 输出
    开启后，`debug/{task_id}/` 目录保存：
    - `01_normalized.png` — 归一化图片
    - `02_student_info_overlay.png` — 学生信息区域标注
    - `03_choice_overlay.png` — 选项框标注（**用于微调坐标**）
    - `03_cropped/` — 各字段裁剪图（class_name.png, admission_digit_01.png ...）
    - `04_choice_area.png` — 选择题区域裁剪
    - `04_omr/omr_scores.json` — 每选项得分
    - `04_omr/omr_result.json` — OMR 判读详情
    - `06_result.csv` / `07_result.xlsx` — 结果
    """)
else:
    st.success(f"已上传: {uploaded_file.name}")

    if uploaded_file.name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
        st.image(uploaded_file, caption="原图预览", use_container_width=True)

    upload_dir = config["paths"].get("upload_dir", "./temp/uploads")
    ensure_dir(upload_dir)
    file_path = os.path.join(upload_dir, uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    if st.button("🚀 开始识别", type="primary", use_container_width=True):
        config["template"]["template_name"] = template_name
        config["debug"]["enabled"] = debug_mode

        with st.spinner("处理中...仅处理第 1 页"):
            try:
                results = process_answer_sheet(
                    input_path=file_path,
                    config=config,
                )
                st.session_state["results"] = results
            except Exception as e:
                st.error(f"处理失败: {e}")
                st.exception(e)

    # ----------------------------------------------------------------
    # 展示结果
    # ----------------------------------------------------------------
    if "results" in st.session_state:
        results = st.session_state["results"]

        if not results:
            st.warning("无结果")
        else:
            sheet = results[0]
            st.markdown("---")
            st.header("📋 识别结果")

            # 学生信息表格
            st.subheader("学生信息")
            info_data = {
                "字段": ["班级", "姓名", "座位号", "准考证号"],
                "值": [
                    sheet.class_name.value if sheet.class_name else "",
                    sheet.name.value if sheet.name else "",
                    sheet.seat_no.value if sheet.seat_no else "",
                    sheet.admission_number.value if sheet.admission_number else "",
                ],
                "置信度": [
                    f"{sheet.class_name.confidence:.2f}" if sheet.class_name else "",
                    f"{sheet.name.confidence:.2f}" if sheet.name else "",
                    f"{sheet.seat_no.confidence:.2f}" if sheet.seat_no else "",
                    f"{sheet.admission_number.confidence:.2f}" if sheet.admission_number else "",
                ],
            }
            st.dataframe(info_data, use_container_width=True, hide_index=True)

            # 选择题结果
            st.subheader("选择题答案")
            status_icons = {
                "正常": "✅ 正常",
                "空答": "⬜ 空答",
                "多填": "🔷 多填",
                "疑似": "⚠️ 疑似",
                "疑似填涂过浅": "🔶 填涂过浅",
            }
            choice_data = []
            for q in [13, 14, 15, 16]:
                answer = sheet.choice_answers.get(q, "")
                detail = next((d for d in sheet.choice_details if d.get("question_number") == q), {})
                scores = detail.get("scores", {})
                scores_str = " | ".join(f"{k}:{v:.3f}" for k, v in scores.items())
                status = detail.get("status", "未知")
                confidence = detail.get("confidence", 0)

                choice_data.append({
                    "题号": q,
                    "答案": answer or "—",
                    "状态": status_icons.get(status, status),
                    "置信度": f"{confidence:.4f}",
                    "选项分数": scores_str,
                })

            st.dataframe(choice_data, use_container_width=True, hide_index=True)

            # 异常题目
            abnormal = sheet.get_abnormal_questions()
            if abnormal:
                st.warning(f"⚠️ 异常题目: {', '.join(f'Q{q}' for q in abnormal)}")

            # 识别状态
            if sheet.parse_success and not sheet.error_messages:
                st.success("✅ 识别状态: 成功")
            else:
                st.error(f"❌ 识别状态: {'; '.join(sheet.error_messages) if sheet.error_messages else '失败'}")

            # ----------------------------------------------------------------
            # Debug 图片
            # ----------------------------------------------------------------
            if debug_mode:
                st.markdown("---")
                st.subheader("🔍 Debug 输出")

                task_id = sheet.task_id
                debug_base = Path(config["paths"]["debug_dir"]) / task_id

                if debug_base.exists():
                    c1, c2 = st.columns(2)
                    for col, fname, title in [
                        (c1, "01_normalized.png", "归一化图片"),
                        (c2, "02_student_info_overlay.png", "学生信息区域"),
                        (c1, "03_choice_overlay.png", "选项框标注 (调坐标看这张)"),
                        (c2, "04_choice_area.png", "选择题区域"),
                    ]:
                        fp = debug_base / fname
                        if fp.exists():
                            with col:
                                st.image(str(fp), caption=title, use_container_width=True)

                    # OMR scores
                    scores_file = debug_base / "04_omr" / "omr_scores.json"
                    if scores_file.exists():
                        with open(scores_file, "r", encoding="utf-8") as f:
                            scores_data = json.load(f)
                        with st.expander("OMR 分数详情"):
                            st.json(scores_data)

                    result_file = debug_base / "04_omr" / "omr_result.json"
                    if result_file.exists():
                        with open(result_file, "r", encoding="utf-8") as f:
                            result_data = json.load(f)
                        with st.expander("OMR 判读结果"):
                            st.json(result_data)

                    st.caption(f"Debug 目录: `{debug_base}`")

            # ----------------------------------------------------------------
            # 下载
            # ----------------------------------------------------------------
            st.markdown("---")
            task_id = sheet.task_id
            output_dir = config["paths"].get("output_dir", "./output")

            for fname, label in [
                (f"{task_id}_result.csv", "📥 下载 CSV"),
                (f"{task_id}_result.xlsx", "📥 下载 Excel"),
            ]:
                fp = Path(output_dir) / fname
                if fp.exists():
                    with open(fp, "rb") as f:
                        st.download_button(label, f.read(), file_name=fname,
                                           use_container_width=True)
