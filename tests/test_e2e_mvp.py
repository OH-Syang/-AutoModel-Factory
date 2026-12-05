"""端到端极小闭环实测套件（覆盖 LoRA 微调路径 + 从零训练路径 + 本地语料与防泄露校验）。"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from agents.data_agent import DataAgent
from agents.workflow import AutoModelWorkflow
from core.state import RunDirectoryManager, TrainingMode, WorkflowStage


def test_e2e_pipeline_a_finetune_lora(tmp_path: Path) -> None:
    """闭环测试 A（开源模型微调路径）：需求 -> 20条领域语料 -> 8:2防泄露划分 -> 真实LoRA微调 -> 盲测对比。"""
    # 准备一份本地语料文件，同时验证本地语料导入能力
    local_doc = tmp_path / "finance_notes.md"
    local_doc.write_text(
        "夏普比率：衡量投资组合每单位风险带来的超额收益。\n\n"
        "最大回撤：衡量资产净值从最高点到最低点的最大亏损幅度。\n",
        encoding="utf-8",
    )

    runs_dir = Path("runs")
    workflow = AutoModelWorkflow(runs_dir=runs_dir)
    manifest = workflow.run(
        user_prompt="帮我训一个懂金融量化风控术语、严格 JSON 格式输出的助手",
        mode_override=TrainingMode.FINETUNE_LORA,
        target_samples=20,
        base_model="sshleifer/tiny-gpt2",
        local_corpus_paths=[str(local_doc)],
        allow_web_search=True,
        epochs=3,
        run_id="e2e_test_a_lora",
    )

    assert manifest.status == WorkflowStage.COMPLETED
    assert manifest.spec is not None
    assert manifest.spec.mode == TrainingMode.FINETUNE_LORA
    assert manifest.filtered_valid_count == 20
    assert manifest.train_count + manifest.val_count == 20
    assert manifest.val_count >= 3

    # 验证 8:2 数据集零泄露
    train_samples = RunDirectoryManager.load_jsonl(manifest.train_file_path)
    val_samples = RunDirectoryManager.load_jsonl(manifest.val_file_path)
    train_keys = {(s.instruction.strip(), s.input.strip()) for s in train_samples}
    val_keys = {(s.instruction.strip(), s.input.strip()) for s in val_samples}
    assert train_keys.isdisjoint(val_keys), "检测到训练集与验证集样本泄露！"

    # 验证 LoRA Adapter 权重真实落盘
    assert manifest.model_artifact_path is not None
    artifact_dir = Path(manifest.model_artifact_path)
    assert artifact_dir.exists()
    assert (artifact_dir / "adapter_config.json").exists()
    weight_files = list(artifact_dir.glob("adapter_model.*"))
    assert len(weight_files) >= 1, "未生成 LoRA adapter 权重文件"

    # 验证训练 Loss 与盲测报告真实落盘到 manifest.json
    assert len(manifest.train_loss_curve) >= 3
    assert manifest.eval_report is not None
    assert manifest.eval_report.val_sample_count == len(val_samples)
    manifest_file = Path(manifest.run_dir) / "manifest.json"
    assert manifest_file.exists()
    reloaded = RunDirectoryManager.load_manifest(manifest_file)
    assert reloaded.run_id == "e2e_test_a_lora"
    assert reloaded.eval_report is not None

    print(
        f"\n[E2E-A LoRA PASS] run={manifest.run_id} | valid={manifest.filtered_valid_count} "
        f"| loss: {manifest.train_loss_curve[0].loss:.4f} -> {manifest.train_loss_curve[-1].loss:.4f} "
        f"| ppl: {manifest.eval_report.before.perplexity:.2f} -> {manifest.eval_report.after.perplexity:.2f} "
        f"| artifact={artifact_dir}"
    )


def test_e2e_pipeline_b_scratch_tiny_lm() -> None:
    """闭环测试 B（从零训练路径）：需求 -> 语料合成 -> 从0初始化轻量Transformer -> 多轮训练 -> Loss下降与盲测报告。"""
    runs_dir = Path("runs")
    workflow = AutoModelWorkflow(runs_dir=runs_dir)
    manifest = workflow.run(
        user_prompt="从零训练一个懂云原生 SRE 运维术语并按固定 JSON 格式输出的轻量模型",
        mode_override=TrainingMode.SCRATCH_TINY_LM,
        target_samples=20,
        allow_web_search=False,
        epochs=10,
        run_id="e2e_test_b_scratch",
    )

    assert manifest.status == WorkflowStage.COMPLETED
    assert manifest.spec is not None
    assert manifest.spec.mode == TrainingMode.SCRATCH_TINY_LM
    assert manifest.filtered_valid_count == 20
    assert manifest.train_count > 0 and manifest.val_count > 0

    # 验证从零训练权重与配置真实落盘
    assert manifest.model_artifact_path is not None
    artifact_dir = Path(manifest.model_artifact_path)
    assert (artifact_dir / "model.pt").exists()
    assert (artifact_dir / "config.json").exists()
    assert (artifact_dir / "vocab.json").exists()

    # 验证训练 Loss 显著下降
    assert len(manifest.train_loss_curve) >= 8
    first_loss = manifest.train_loss_curve[0].loss
    last_loss = manifest.train_loss_curve[-1].loss
    assert last_loss < first_loss, f"从零训练 Loss 未下降：{first_loss} -> {last_loss}"

    # 验证盲测困惑度显著改善
    assert manifest.eval_report is not None
    assert manifest.eval_report.after.perplexity < manifest.eval_report.before.perplexity
    manifest_file = Path(manifest.run_dir) / "manifest.json"
    assert manifest_file.exists()

    print(
        f"\n[E2E-B Scratch PASS] run={manifest.run_id} | valid={manifest.filtered_valid_count} "
        f"| loss: {first_loss:.4f} -> {last_loss:.4f} "
        f"| ppl: {manifest.eval_report.before.perplexity:.2f} -> {manifest.eval_report.after.perplexity:.2f} "
        f"| artifact={artifact_dir}"
    )


def test_cli_auto_approve_smoke(tmp_path: Path) -> None:
    """验证 CLI 一键闭环命令 `python cli.py --prompt ... --auto-approve` 可直接跑通。"""
    cmd = [
        sys.executable,
        "cli.py",
        "--prompt",
        "从零训练一个懂人工智能大模型工程术语的 JSON 助手",
        "--mode",
        "scratch_tiny_lm",
        "--samples",
        "15",
        "--no-web",
        "--epochs",
        "8",
        "--runs-dir",
        str(tmp_path / "cli_runs"),
        "--auto-approve",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"CLI 运行失败:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "AutoModel-Factory 运行摘要" in proc.stdout
    manifests = list((tmp_path / "cli_runs").glob("*/manifest.json"))
    assert len(manifests) == 1
    data = json.loads(manifests[0].read_text(encoding="utf-8"))
    assert data["status"] == "completed"


def test_judge_rejects_invalid_json_and_duplicates(tmp_path: Path) -> None:
    """单元测试：验证 DataAgent 的 Judge 过滤能拦截非法 JSON 与重复样本。"""
    from core.state import InstructionSample, TrainingSpec

    mgr = RunDirectoryManager(base_runs_dir=tmp_path)
    agent = DataAgent(run_manager=mgr)
    spec = TrainingSpec(
        task_goal="测试 JSON 校验",
        domain="人工智能与大模型工程",
        output_format="json",
        required_json_keys=["term", "definition", "example"],
        domain_keywords=["LoRA"],
    )
    good = InstructionSample(
        instruction="请解释人工智能术语 LoRA 的定义与案例",
        input="领域：AI",
        output=json.dumps({"term": "LoRA", "definition": "低秩自适应微调技术，冻结基座权重。", "example": "在 7B 模型上微调。"}, ensure_ascii=False),
    )
    dup = good.model_copy()
    bad_json = InstructionSample(
        instruction="请解释另一个术语 Transformer",
        input="领域：AI",
        output="这不是合法的 JSON 格式文本",
    )
    passed, rejected = agent.judge_and_filter(spec, [good, dup, bad_json])
    assert len(passed) == 1
    assert len(rejected) == 2
