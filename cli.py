"""AutoModel-Factory 终端一键闭环 CLI 入口。

示例：
  python cli.py --prompt "帮我训一个懂金融量化风控术语、严格 JSON 格式输出的助手" --auto-approve
  python cli.py --prompt "从零训练一个懂云原生运维术语的轻量模型" --mode scratch_tiny_lm --samples 20 --auto-approve
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from agents.planner import PlannerAgent
from agents.workflow import AutoModelWorkflow
from core.state import TrainingMode, WorkflowStage


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="automodel-factory",
        description="AutoModel-Factory：对话式自主模型定制极小闭环系统",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        required=True,
        help="一句话自然语言定制需求，例如：'帮我训一个懂金融风控术语、输出固定JSON的助手'",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=[m.value for m in TrainingMode],
        default=None,
        help="强制指定训练模式（finetune_lora 或 scratch_tiny_lm），不填则由 Planner 自动推断",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="目标有效样本数（默认 20）",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default=None,
        help="finetune_lora 模式下的 Hugging Face 基座模型（默认 sshleifer/tiny-gpt2，可切 Qwen/Qwen2.5-0.5B-Instruct 等）",
    )
    parser.add_argument(
        "--local-corpus",
        type=str,
        nargs="*",
        default=None,
        help="可选本地语料文件列表（.txt/.md）",
    )
    parser.add_argument(
        "--no-web",
        action="store_true",
        help="禁用联网检索，仅使用本地语料与内置领域知识种子",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="覆盖训练轮数",
    )
    parser.add_argument(
        "--runs-dir",
        type=str,
        default="runs",
        help="运行快照根目录（默认 runs）",
    )
    parser.add_argument(
        "--auto-approve",
        action="store_true",
        help="跳过交互式确认，直接自动执行完整端到端闭环",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    mode_override = TrainingMode(args.mode) if args.mode else None

    if not args.auto_approve:
        preview_spec = PlannerAgent().plan(
            user_prompt=args.prompt,
            mode_override=mode_override,
            target_samples_override=args.samples,
            base_model_override=args.base_model,
            local_corpus_paths=args.local_corpus,
            allow_web_search=not args.no_web,
            epochs_override=args.epochs,
        )
        print("\n=== Planner 需求规划预览 ===")
        print(json.dumps(preview_spec.model_dump(mode="json"), ensure_ascii=False, indent=2))
        confirm = input("\n确认启动全自动训练与盲测闭环？[y/N]: ").strip().lower()
        if confirm not in ("y", "yes"):
            print("已取消运行。")
            return 0

    def _on_progress(stage: WorkflowStage, msg: str) -> None:
        print(f"[{stage.value.upper()}] {msg}", flush=True)

    workflow = AutoModelWorkflow(runs_dir=args.runs_dir, progress_callback=_on_progress)
    manifest = workflow.run(
        user_prompt=args.prompt,
        mode_override=mode_override,
        target_samples=args.samples,
        base_model=args.base_model,
        local_corpus_paths=args.local_corpus,
        allow_web_search=not args.no_web,
        epochs=args.epochs,
    )

    print("\n================ AutoModel-Factory 运行摘要 ================")
    print(f"Run ID          : {manifest.run_id}")
    print(f"最终状态        : {manifest.status.value}")
    print(f"训练模式        : {manifest.spec.mode.value if manifest.spec else '-'}")
    print(f"目标领域        : {manifest.spec.domain if manifest.spec else '-'}")
    print(
        f"样本统计        : 合成={manifest.synthesized_count}, 有效={manifest.filtered_valid_count}, "
        f"训练={manifest.train_count}, 验证={manifest.val_count}"
    )
    if manifest.train_loss_curve:
        print(
            f"训练 Loss 变化  : {manifest.train_loss_curve[0].loss:.4f} -> "
            f"{manifest.train_loss_curve[-1].loss:.4f} (共 {len(manifest.train_loss_curve)} steps)"
        )
    if manifest.eval_report:
        er = manifest.eval_report
        print(f"评测盲测结论    : {er.summary}")
    print(f"模型产物路径    : {manifest.model_artifact_path}")
    print(f"运行快照文件    : {Path(manifest.run_dir) / 'manifest.json'}")
    print("============================================================")
    return 0


if __name__ == "__main__":
    sys.exit(main())
