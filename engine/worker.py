"""独立训练与评测子进程入口：执行完毕后立即退出，由操作系统 100% 瞬间回收全部 PyTorch 内存。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from agents.workflow import AutoModelWorkflow
from core.state import TrainingMode, WorkflowStage


def run_from_payload(payload_path: Path) -> int:
    """读取任务参数 JSON 并执行完整 AutoModelWorkflow 闭环。"""
    data = json.loads(payload_path.read_text(encoding="utf-8"))
    runs_dir = data.get("runs_dir", "runs")
    run_id = data.get("run_id")
    mode_raw = data.get("mode")
    mode_override: Optional[TrainingMode] = TrainingMode(mode_raw) if mode_raw else None

    def _on_progress(stage: WorkflowStage, msg: str) -> None:
        print(f"[{stage.value.upper()}] {msg}", flush=True)

    wf = AutoModelWorkflow(runs_dir=runs_dir, progress_callback=_on_progress)
    wf.run(
        user_prompt=data["user_prompt"],
        mode_override=mode_override,
        target_samples=data.get("target_samples"),
        base_model=data.get("base_model"),
        local_corpus_paths=data.get("local_corpus_paths") or None,
        allow_web_search=bool(data.get("allow_web_search", True)),
        epochs=data.get("epochs"),
        run_id=run_id,
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="AutoModel-Factory 独立子进程训练执行器")
    parser.add_argument("--payload-file", type=str, required=True, help="任务参数 JSON 文件路径")
    args = parser.parse_args()

    payload_file = Path(args.payload_file)
    try:
        return run_from_payload(payload_file)
    except Exception as exc:
        print(f"[WORKER_ERROR] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1
    finally:
        try:
            payload_file.unlink(missing_ok=True)
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())
