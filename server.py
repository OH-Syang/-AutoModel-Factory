"""AutoModel-Factory Web 工作台后端服务（FastAPI + 静态前端托管）。

启动命令：
  python server.py
访问地址：
  http://127.0.0.1:8000
"""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agents.planner import PlannerAgent
from agents.workflow import AutoModelWorkflow
from core.state import RunDirectoryManager, RunManifest, TrainingMode, WorkflowStage

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "frontend"
RUNS_DIR = BASE_DIR / "runs"
UPLOADS_DIR = RUNS_DIR / "_uploads"

RUNS_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{3,80}$")


class PlanRequest(BaseModel):
    """需求预规划请求体。"""

    prompt: str = Field(..., min_length=2, description="自然语言模型定制需求")
    mode: Optional[str] = Field(default=None, description="finetune_lora / scratch_tiny_lm / None")
    samples: Optional[int] = Field(default=20, ge=5, le=500)
    base_model: Optional[str] = Field(default=None)
    allow_web_search: bool = Field(default=True)
    epochs: Optional[int] = Field(default=None, ge=1, le=50)


class ActiveTaskState:
    """记录正在后台执行的单次工作流实时状态，供 SSE 与轮询读取。"""

    def __init__(self, run_id: str, prompt: str) -> None:
        self.run_id = run_id
        self.prompt = prompt
        self.stage: str = WorkflowStage.INIT.value
        self.logs: List[Dict[str, Any]] = []
        self.finished: bool = False
        self.error: Optional[str] = None
        self.lock = threading.Lock()

    def push_log(self, stage: WorkflowStage, message: str) -> None:
        with self.lock:
            self.stage = stage.value
            self.logs.append(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "stage": stage.value,
                    "message": message,
                }
            )
            if stage in (WorkflowStage.COMPLETED, WorkflowStage.FAILED):
                self.finished = True

    def mark_failed(self, err: str) -> None:
        with self.lock:
            self.stage = WorkflowStage.FAILED.value
            self.error = err
            self.finished = True

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "run_id": self.run_id,
                "stage": self.stage,
                "finished": self.finished,
                "error": self.error,
                "logs": list(self.logs),
            }


# 进程内活跃任务表（按 run_id 索引）
_ACTIVE_TASKS: Dict[str, ActiveTaskState] = {}
_TASKS_LOCK = threading.Lock()


def _validate_run_id(run_id: str) -> str:
    if not RUN_ID_PATTERN.match(run_id):
        raise HTTPException(status_code=400, detail="非法的 run_id 格式")
    return run_id


def _parse_mode(mode: Optional[str]) -> Optional[TrainingMode]:
    if not mode or mode == "auto":
        return None
    try:
        return TrainingMode(mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"不支持的训练模式：{mode}") from exc


def _load_manifest_or_404(run_id: str) -> RunManifest:
    _validate_run_id(run_id)
    manifest_path = RUNS_DIR / run_id / "manifest.json"
    if not manifest_path.exists():
        raise HTTPException(status_code=404, detail=f"未找到运行记录：{run_id}")
    return RunDirectoryManager.load_manifest(manifest_path)


def _summarize_manifest(manifest: RunManifest, is_running: bool = False) -> Dict[str, Any]:
    eval_report = manifest.eval_report
    first_loss = manifest.train_loss_curve[0].loss if manifest.train_loss_curve else None
    last_loss = manifest.train_loss_curve[-1].loss if manifest.train_loss_curve else None
    return {
        "run_id": manifest.run_id,
        "created_at": manifest.created_at,
        "updated_at": manifest.updated_at,
        "user_prompt": manifest.user_prompt,
        "status": manifest.status.value,
        "is_running": is_running,
        "mode": manifest.spec.mode.value if manifest.spec else None,
        "domain": manifest.spec.domain if manifest.spec else None,
        "base_model": manifest.spec.base_model if manifest.spec else None,
        "filtered_valid_count": manifest.filtered_valid_count,
        "synthesized_count": manifest.synthesized_count,
        "train_count": manifest.train_count,
        "val_count": manifest.val_count,
        "first_loss": first_loss,
        "last_loss": last_loss,
        "overall_after": eval_report.after.overall_score if eval_report else None,
        "overall_delta": eval_report.delta.get("overall_score") if eval_report else None,
        "ppl_before": eval_report.before.perplexity if eval_report else None,
        "ppl_after": eval_report.after.perplexity if eval_report else None,
    }


def create_app() -> FastAPI:
    app = FastAPI(
        title="AutoModel-Factory Web 工作台",
        description="对话式自主模型定制极小闭环系统可视化控制台",
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if FRONTEND_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        index_file = FRONTEND_DIR / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="前端页面尚未生成")
        return FileResponse(str(index_file))

    @app.get("/api/health")
    def health_check() -> Dict[str, Any]:
        return {
            "status": "ok",
            "runs_dir": str(RUNS_DIR.resolve()),
            "active_tasks": len([t for t in _ACTIVE_TASKS.values() if not t.finished]),
        }

    @app.post("/api/plan")
    def preview_plan(req: PlanRequest) -> Dict[str, Any]:
        """调用 PlannerAgent 预拆解需求，返回强类型 TrainingSpec。"""
        mode_override = _parse_mode(req.mode)
        spec = PlannerAgent().plan(
            user_prompt=req.prompt.strip(),
            mode_override=mode_override,
            target_samples_override=req.samples,
            base_model_override=(req.base_model or "").strip() or None,
            allow_web_search=req.allow_web_search,
            epochs_override=req.epochs,
        )
        return {"spec": spec.model_dump(mode="json")}

    @app.post("/api/runs")
    async def create_run(
        prompt: str = Form(...),
        mode: Optional[str] = Form(default=None),
        samples: int = Form(default=20),
        base_model: Optional[str] = Form(default=None),
        epochs: Optional[int] = Form(default=None),
        allow_web_search: bool = Form(default=True),
        files: Optional[List[UploadFile]] = File(default=None),
    ) -> Dict[str, Any]:
        """提交新的自主模型定制闭环任务并在后台线程异步执行。"""
        clean_prompt = prompt.strip()
        if len(clean_prompt) < 2:
            raise HTTPException(status_code=400, detail="需求描述过短，请输入完整的任务需求。")

        mode_override = _parse_mode(mode)
        samples = max(5, min(int(samples), 500))
        epochs_val = max(1, min(int(epochs), 50)) if epochs is not None else None
        base_model_val = (base_model or "").strip() or None

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_id = f"run_{ts}_{uuid.uuid4().hex[:6]}"

        # 保存上传的本地语料（仅接受 .txt / .md）
        saved_corpus_paths: List[str] = []
        if files:
            batch_dir = UPLOADS_DIR / run_id
            batch_dir.mkdir(parents=True, exist_ok=True)
            for idx, upload in enumerate(files):
                filename = Path(upload.filename or f"corpus_{idx + 1}.md").name
                suffix = Path(filename).suffix.lower()
                if suffix not in (".txt", ".md"):
                    continue
                safe_name = re.sub(r"[^A-Za-z0-9._\-\u4e00-\u9fff]", "_", filename)
                dest = batch_dir / f"{idx + 1}_{safe_name}"
                content = await upload.read()
                dest.write_bytes(content)
                saved_corpus_paths.append(str(dest.resolve()))

        # 先初始化目录与 manifest，确保前端立即可读
        manager = RunDirectoryManager(base_runs_dir=RUNS_DIR, run_id=run_id)
        manager.init_manifest(user_prompt=clean_prompt)

        task_state = ActiveTaskState(run_id=run_id, prompt=clean_prompt)
        task_state.push_log(WorkflowStage.INIT, "已创建运行任务，正在启动多 Agent 状态机...")
        with _TASKS_LOCK:
            _ACTIVE_TASKS[run_id] = task_state

        def _worker() -> None:
            def _on_progress(stage: WorkflowStage, msg: str) -> None:
                task_state.push_log(stage, msg)

            try:
                wf = AutoModelWorkflow(runs_dir=RUNS_DIR, progress_callback=_on_progress)
                wf.run(
                    user_prompt=clean_prompt,
                    mode_override=mode_override,
                    target_samples=samples,
                    base_model=base_model_val,
                    local_corpus_paths=saved_corpus_paths or None,
                    allow_web_search=allow_web_search,
                    epochs=epochs_val,
                    run_id=run_id,
                )
            except Exception as exc:
                task_state.mark_failed(f"{type(exc).__name__}: {exc}")

        thread = threading.Thread(target=_worker, name=f"automodel-{run_id}", daemon=True)
        thread.start()

        return {
            "run_id": run_id,
            "status": WorkflowStage.INIT.value,
            "uploaded_files": len(saved_corpus_paths),
        }

    @app.get("/api/runs")
    def list_runs() -> Dict[str, Any]:
        """扫描 runs/ 目录下的全部历史运行快照（按最新修改时间降序）。"""
        items: List[Dict[str, Any]] = []
        manifest_paths = sorted(
            RUNS_DIR.glob("*/manifest.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        with _TASKS_LOCK:
            running_ids = {rid for rid, t in _ACTIVE_TASKS.items() if not t.finished}

        for mp in manifest_paths:
            if mp.parent.name.startswith("_"):
                continue
            try:
                manifest = RunDirectoryManager.load_manifest(mp)
                items.append(_summarize_manifest(manifest, is_running=manifest.run_id in running_ids))
            except Exception:
                continue

        return {"runs": items}

    @app.get("/api/runs/{run_id}")
    def get_run_detail(run_id: str) -> Dict[str, Any]:
        """获取指定运行的完整 manifest、产物文件列表与活跃状态。"""
        manifest = _load_manifest_or_404(run_id)
        with _TASKS_LOCK:
            task = _ACTIVE_TASKS.get(run_id)
            is_running = bool(task and not task.finished)

        artifact_files: List[Dict[str, Any]] = []
        if manifest.model_artifact_path:
            art_dir = Path(manifest.model_artifact_path)
            if art_dir.exists() and art_dir.is_dir():
                for f in sorted(art_dir.iterdir()):
                    if f.is_file():
                        artifact_files.append({"name": f.name, "size_bytes": f.stat().st_size})

        return {
            "manifest": manifest.model_dump(mode="json"),
            "is_running": is_running,
            "artifact_files": artifact_files,
        }

    @app.get("/api/runs/{run_id}/samples")
    def get_run_samples(run_id: str, limit: int = 30) -> Dict[str, Any]:
        """在线抽检指定运行的 train.jsonl 与 val.jsonl 样本。"""
        manifest = _load_manifest_or_404(run_id)
        limit = max(1, min(limit, 100))
        train_samples = RunDirectoryManager.load_jsonl(manifest.train_file_path)[:limit]
        val_samples = RunDirectoryManager.load_jsonl(manifest.val_file_path)[:limit]
        return {
            "train": [s.model_dump(mode="json") for s in train_samples],
            "val": [s.model_dump(mode="json") for s in val_samples],
        }

    @app.get("/api/runs/{run_id}/stream")
    async def stream_run_progress(run_id: str) -> StreamingResponse:
        """基于 SSE 实时推送状态机流转进度与最新 manifest 快照。"""
        _validate_run_id(run_id)
        manifest_path = RUNS_DIR / run_id / "manifest.json"
        if not manifest_path.exists():
            raise HTTPException(status_code=404, detail=f"未找到运行记录：{run_id}")

        async def _event_gen():
            last_log_count = -1
            last_status = ""
            while True:
                try:
                    manifest = RunDirectoryManager.load_manifest(manifest_path)
                except Exception:
                    await asyncio.sleep(0.5)
                    continue

                with _TASKS_LOCK:
                    task = _ACTIVE_TASKS.get(run_id)
                    is_running = bool(task and not task.finished)

                cur_count = len(manifest.stage_logs)
                cur_status = manifest.status.value
                if cur_count != last_log_count or cur_status != last_status:
                    payload = {
                        "run_id": run_id,
                        "status": cur_status,
                        "is_running": is_running,
                        "manifest": manifest.model_dump(mode="json"),
                    }
                    yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                    last_log_count = cur_count
                    last_status = cur_status

                if cur_status in (WorkflowStage.COMPLETED.value, WorkflowStage.FAILED.value) and not is_running:
                    break
                await asyncio.sleep(0.6)

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
        )

    @app.delete("/api/runs/{run_id}")
    def delete_run(run_id: str) -> Dict[str, Any]:
        """删除指定历史运行目录（运行中禁止删除）。"""
        _validate_run_id(run_id)
        with _TASKS_LOCK:
            task = _ACTIVE_TASKS.get(run_id)
            if task and not task.finished:
                raise HTTPException(status_code=409, detail="任务正在运行中，无法删除。")

        target_dir = RUNS_DIR / run_id
        if not target_dir.exists():
            raise HTTPException(status_code=404, detail="运行目录不存在")
        shutil.rmtree(target_dir)
        upload_dir = UPLOADS_DIR / run_id
        if upload_dir.exists():
            shutil.rmtree(upload_dir)
        return {"deleted": run_id}

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    print("AutoModel-Factory Web 工作台启动中：http://127.0.0.1:8000")
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=False)
