"""AutoModel-Factory 轻量对话与训练看板界面（Streamlit）。

启动命令：
  streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import streamlit as st

from agents.workflow import AutoModelWorkflow
from core.state import RunDirectoryManager, RunManifest, TrainingMode, WorkflowStage

st.set_page_config(
    page_title="AutoModel-Factory | 对话式自主模型定制",
    page_icon="🤖",
    layout="wide",
)

RUNS_DIR = Path("runs")
RUNS_DIR.mkdir(exist_ok=True)


def list_manifests() -> List[Path]:
    paths = sorted(RUNS_DIR.glob("*/manifest.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    return paths


st.title("🤖 AutoModel-Factory — 对话式自主模型定制极小闭环")
st.caption("一句话需求 → 自主语料收集与 Judge 过滤 → 双轨训练（LoRA / 从零 Transformer）→ 独立验证集盲测对比")

with st.sidebar:
    st.header("⚙️ 创建新模型定制任务")
    user_prompt = st.text_area(
        "用一句话描述你想定制的模型",
        value="帮我训一个懂金融量化风控术语、严格 JSON 格式输出的助手",
        height=100,
    )
    mode_label = st.selectbox(
        "训练模式",
        options=["自动识别", TrainingMode.FINETUNE_LORA.value, TrainingMode.SCRATCH_TINY_LM.value],
        index=0,
    )
    target_samples = st.slider("目标有效样本数", min_value=10, max_value=100, value=20, step=5)
    base_model = st.text_input(
        "开源基座模型（finetune_lora 模式）",
        value="sshleifer/tiny-gpt2",
        help="可切换为 Qwen/Qwen2.5-0.5B-Instruct 或 3B/7B 模型",
    )
    epochs = st.number_input("训练轮数 (Epochs)", min_value=1, max_value=30, value=3)
    allow_web = st.checkbox("启用自主联网检索（DuckDuckGo）", value=True)
    run_btn = st.button("🚀 启动端到端自主定制闭环", type="primary", use_container_width=True)

    st.divider()
    st.header("📂 历史运行快照")
    manifest_files = list_manifests()
    selected_manifest_path = None
    if manifest_files:
        labels = [p.parent.name for p in manifest_files]
        selected_label = st.selectbox("选择运行记录", options=labels, index=0)
        selected_manifest_path = RUNS_DIR / selected_label / "manifest.json"
    else:
        st.info("暂无运行记录，请先在上方启动一次闭环。")

if run_btn:
    if not user_prompt.strip():
        st.warning("请输入模型定制需求。")
    else:
        status_box = st.status("正在执行多 Agent 自主模型定制闭环...", expanded=True)
        logs: List[str] = []

        def _cb(stage: WorkflowStage, msg: str) -> None:
            line = f"**[{stage.value}]** {msg}"
            logs.append(line)
            status_box.write(line)

        try:
            mode_override = None if mode_label == "自动识别" else TrainingMode(mode_label)
            wf = AutoModelWorkflow(runs_dir=RUNS_DIR, progress_callback=_cb)
            manifest = wf.run(
                user_prompt=user_prompt.strip(),
                mode_override=mode_override,
                target_samples=int(target_samples),
                base_model=base_model.strip() or None,
                allow_web_search=allow_web,
                epochs=int(epochs),
            )
            status_box.update(label=f"✅ 闭环完成：{manifest.run_id}", state="complete")
            selected_manifest_path = Path(manifest.run_dir) / "manifest.json"
        except Exception as exc:
            status_box.update(label=f"❌ 运行失败：{exc}", state="error")
            st.exception(exc)

# 展示选中运行快照的完整看板
if selected_manifest_path and selected_manifest_path.exists():
    manifest: RunManifest = RunDirectoryManager.load_manifest(selected_manifest_path)

    st.divider()
    st.subheader(f"📊 运行看板：`{manifest.run_id}`（状态：{manifest.status.value}）")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("训练模式", manifest.spec.mode.value if manifest.spec else "-")
    col2.metric("有效样本 / 合成样本", f"{manifest.filtered_valid_count} / {manifest.synthesized_count}")
    col3.metric("训练集 / 验证集", f"{manifest.train_count} / {manifest.val_count}")
    if manifest.eval_report:
        col4.metric(
            "综合评分变化",
            f"{manifest.eval_report.after.overall_score:.3f}",
            delta=f"{manifest.eval_report.delta.get('overall_score', 0.0):+.3f}",
        )
    else:
        col4.metric("综合评分变化", "-")

    tab_spec, tab_data, tab_train, tab_eval = st.tabs(
        ["🧠 对话需求拆解", "📚 语料来源追踪", "📉 训练 Loss 曲线", "🧪 微调前后盲测对比"]
    )

    with tab_spec:
        st.markdown(f"**原始用户需求**：{manifest.user_prompt}")
        if manifest.spec:
            st.json(manifest.spec.model_dump(mode="json"))
        st.markdown("**状态机流转日志**")
        st.table(
            [
                {"时间": lg.timestamp, "阶段": lg.stage.value, "摘要": lg.message}
                for lg in manifest.stage_logs
            ]
        )

    with tab_data:
        st.markdown(f"**检索词**：{', '.join(manifest.search_queries) or '无'}")
        if manifest.corpus_sources:
            st.table(
                [
                    {
                        "来源ID": s.source_id,
                        "类型": s.source_type,
                        "标题": s.title,
                        "出处 URL/路径": s.url_or_path,
                        "清洗字数": s.char_count,
                    }
                    for s in manifest.corpus_sources
                ]
            )
        st.caption(f"训练集：`{manifest.train_file_path}` | 验证集：`{manifest.val_file_path}`")

    with tab_train:
        if manifest.train_loss_curve:
            chart_data = {
                "step": [pt.step for pt in manifest.train_loss_curve],
                "loss": [pt.loss for pt in manifest.train_loss_curve],
            }
            st.line_chart(chart_data, x="step", y="loss")
            st.caption(f"模型产物路径：`{manifest.model_artifact_path}`")
        else:
            st.info("暂无训练 Loss 记录。")

    with tab_eval:
        if manifest.eval_report:
            er = manifest.eval_report
            st.success(er.summary)
            compare_rows = [
                {
                    "评测指标": "格式遵循度 (Format Adherence)",
                    "训练前 (Before)": f"{er.before.format_adherence:.2%}",
                    "训练后 (After)": f"{er.after.format_adherence:.2%}",
                    "变化 (Delta)": f"{er.delta.get('format_adherence', 0.0):+.2%}",
                },
                {
                    "评测指标": "关键词命中率 (Keyword Hit Rate)",
                    "训练前 (Before)": f"{er.before.keyword_hit_rate:.2%}",
                    "训练后 (After)": f"{er.after.keyword_hit_rate:.2%}",
                    "变化 (Delta)": f"{er.delta.get('keyword_hit_rate', 0.0):+.2%}",
                },
                {
                    "评测指标": "验证集困惑度 (Perplexity ↓越低越好)",
                    "训练前 (Before)": f"{er.before.perplexity:.4f}",
                    "训练后 (After)": f"{er.after.perplexity:.4f}",
                    "变化 (Delta)": f"{er.delta.get('perplexity_change', 0.0):+.4f}",
                },
                {
                    "评测指标": "拒答边界准确率 (Refusal Accuracy)",
                    "训练前 (Before)": f"{er.before.refusal_accuracy:.2%}",
                    "训练后 (After)": f"{er.after.refusal_accuracy:.2%}",
                    "变化 (Delta)": f"{er.delta.get('refusal_accuracy', 0.0):+.2%}",
                },
                {
                    "评测指标": "综合得分 (Overall Score)",
                    "训练前 (Before)": f"{er.before.overall_score:.4f}",
                    "训练后 (After)": f"{er.after.overall_score:.4f}",
                    "变化 (Delta)": f"{er.delta.get('overall_score', 0.0):+.4f}",
                },
            ]
            st.table(compare_rows)

            col_b, col_a = st.columns(2)
            with col_b:
                st.markdown("**训练前盲测生成样例**")
                st.json(er.before.sample_outputs)
            with col_a:
                st.markdown("**训练后盲测生成样例**")
                st.json(er.after.sample_outputs)
        else:
            st.info("暂无评测报告。")
