"""AutoModel-Factory Web 工作台后端服务（轻量主进程 + 独立子进程训练隔离）。

启动命令：
  python server.py
访问地址：
  http://127.0.0.1:8000

内存架构要点：
1. 本主进程顶层不导入 torch / transformers / peft，空闲常驻仅 ~50~100 MB。
2. 每次训练与盲测在独立子进程 (python -m engine.worker) 中串行执行，结束后由 OS 100% 瞬间回收全部内存。
3. 在线试聊采用单槽按需延迟加载与空闲自动卸载，且启动新训练前自动清空推理缓存。
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agents.planner import PlannerAgent
from core.memory_guard import get_system_memory_info
from core.state import RunDirectoryManager, RunManifest, TrainingMode, WorkflowStage
from engine.inference import ModelInferenceService, inspect_model_source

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


class ChatRequest(BaseModel):
    """在线模型试聊请求体。"""

    message: str = Field(..., min_length=1, max_length=2000, description="用户提问指令")
    context_input: str = Field(default="", max_length=2000, description="可选补充输入上下文")
    compare: bool = Field(default=True, description="是否同时返回训练前与训练后回答以便直观对比")
    max_new_tokens: int = Field(default=180, ge=8, le=512)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)


class ModelCheckRequest(BaseModel):
    """本地或在线基座模型路径校验请求体。"""

    model_source: str = Field(..., description="Hugging Face 模型名或本地文件夹路径")


# 单槽按需推理服务（顶层零 PyTorch 导入；5 分钟空闲自动卸载；训练前自动清空）
_INFERENCE_SERVICE = ModelInferenceService(max_cached_runs=1, idle_ttl_seconds=300)

# 单任务训练互斥信号量：确保同一时刻最多只有 1 个训练子进程占用内存，防止多任务并发 OOM
_TRAINING_SEMAPHORE = threading.Semaphore(1)


class ActiveTaskState:
    """记录正在后台执行的单次工作流实时状态，供 SSE 与轮询读取。"""

    def __init__(self, run_id: str, prompt: str) -> None:
        self.run_id = run_id
        self.prompt = prompt
        self.stage: str = WorkflowStage.INIT.value
        self.logs: List[Dict[str, Any]] = []
        self.finished: bool = False
        self.error: Optional[str] = None
        self.pid: Optional[int] = None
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

    def mark_finished(self, stage: WorkflowStage, err: Optional[str] = None) -> None:
        with self.lock:
            self.stage = stage.value
            self.error = err
            self.finished = True

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "run_id": self.run_id,
                "stage": self.stage,
                "finished": self.finished,
                "error": self.error,
                "pid": self.pid,
                "logs": list(self.logs),
            }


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
        description="对话式自主模型定制极小闭环系统可视化控制台（低内存子进程隔离版）",
        version="1.1.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def disable_static_cache(request, call_next):
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
            response.headers["Pragma"] = "no-cache"
        return response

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
        _INFERENCE_SERVICE.evict_idle()
        return {
            "status": "ok",
            "runs_dir": str(RUNS_DIR.resolve()),
            "active_tasks": len([t for t in _ACTIVE_TASKS.values() if not t.finished]),
            "cached_models": _INFERENCE_SERVICE.cached_count(),
            "memory": get_system_memory_info(include_cuda=False),
        }

    @app.post("/api/memory/release")
    def release_inference_memory() -> Dict[str, Any]:
        """手动清空在线试聊常驻模型缓存，释放系统内存。"""
        released = _INFERENCE_SERVICE.evict_all()
        return {
            "released_models": released,
            "memory": get_system_memory_info(include_cuda=False),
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
        """提交新的自主模型定制闭环任务并在独立隔离子进程中串行执行。"""
        clean_prompt = prompt.strip()
        if len(clean_prompt) < 2:
            raise HTTPException(status_code=400, detail="需求描述过短，请输入完整的任务需求。")

        mode_override = _parse_mode(mode)
        samples = max(5, min(int(samples), 500))
        epochs_val = max(1, min(int(epochs), 50)) if epochs is not None else None
        base_model_val = (base_model or "").strip() or None

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_id = f"run_{ts}_{uuid.uuid4().hex[:6]}"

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

        manager = RunDirectoryManager(base_runs_dir=RUNS_DIR, run_id=run_id)
        manager.init_manifest(user_prompt=clean_prompt)

        payload_path = manager.run_dir / ".worker_payload.json"
        payload = {
            "runs_dir": str(RUNS_DIR.resolve()),
            "run_id": run_id,
            "user_prompt": clean_prompt,
            "mode": mode_override.value if mode_override else None,
            "target_samples": samples,
            "base_model": base_model_val,
            "local_corpus_paths": saved_corpus_paths,
            "allow_web_search": allow_web_search,
            "epochs": epochs_val,
        }
        payload_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        task_state = ActiveTaskState(run_id=run_id, prompt=clean_prompt)
        task_state.push_log(WorkflowStage.INIT, "已创建运行任务，正在分配独立低内存训练子进程...")
        with _TASKS_LOCK:
            _ACTIVE_TASKS[run_id] = task_state

        def _worker_supervisor() -> None:
            with _TRAINING_SEMAPHORE:
                # 启动训练子进程前先卸载试聊缓存，把完整可用内存让给训练子进程
                _INFERENCE_SERVICE.evict_all()
                env = os.environ.copy()
                env["PYTHONUTF8"] = "1"
                cmd = [
                    sys.executable,
                    "-m",
                    "engine.worker",
                    "--payload-file",
                    str(payload_path),
                ]
                try:
                    proc = subprocess.Popen(
                        cmd,
                        cwd=str(BASE_DIR),
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        env=env,
                    )
                    with task_state.lock:
                        task_state.pid = proc.pid
                    _, stderr_out = proc.communicate()
                    rc = proc.returncode
                except Exception as exc:
                    rc = 1
                    stderr_out = f"{type(exc).__name__}: {exc}"

                # 校验子进程落盘状态；若子进程被系统强制杀死（如 OOM）未及写盘，则补写明确失败记录
                manifest_path = RUNS_DIR / run_id / "manifest.json"
                final_stage = WorkflowStage.COMPLETED if rc == 0 else WorkflowStage.FAILED
                err_msg: Optional[str] = None
                try:
                    if manifest_path.exists():
                        m = RunDirectoryManager.load_manifest(manifest_path)
                        if rc != 0 and m.status != WorkflowStage.FAILED:
                            detail = (stderr_out or "").strip().splitlines()[-1:] or [f"训练子进程异常退出（exit={rc}）"]
                            err_msg = detail[0]
                            m.error_message = err_msg
                            m.add_log(WorkflowStage.FAILED, f"子进程异常中止：{err_msg}")
                            manager.save_manifest(m)
                        else:
                            final_stage = m.status
                            err_msg = m.error_message
                except Exception as exc:
                    final_stage = WorkflowStage.FAILED
                    err_msg = f"读取运行结果失败：{exc}"

                task_state.mark_finished(final_stage, err=err_msg)

        thread = threading.Thread(target=_worker_supervisor, name=f"automodel-sup-{run_id}", daemon=True)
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

    @app.post("/api/models/check")
    def check_model_source(req: ModelCheckRequest) -> Dict[str, Any]:
        """校验用户提供的本地模型文件夹路径或 Hugging Face 模型 ID 是否可用。"""
        return inspect_model_source(req.model_source)

    @app.post("/api/runs/{run_id}/chat")
    def chat_with_run_model(run_id: str, req: ChatRequest) -> Dict[str, Any]:
        """与指定运行训练出的模型在线对话，可选开启训练前 vs 训练后同题对比。"""
        manifest = _load_manifest_or_404(run_id)
        if manifest.status != WorkflowStage.COMPLETED or not manifest.model_artifact_path:
            raise HTTPException(status_code=400, detail="该任务尚未训练完成，暂无法对话。")
        try:
            return _INFERENCE_SERVICE.chat(
                manifest=manifest,
                message=req.message,
                context_input=req.context_input,
                compare=req.compare,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"模型推理失败：{exc}") from exc

    @app.get("/api/runs/{run_id}/export")
    def export_run_model(run_id: str) -> StreamingResponse:
        """将训练好的模型权重文件及调用示例代码打包为 ZIP 下载。"""
        manifest = _load_manifest_or_404(run_id)
        if manifest.status != WorkflowStage.COMPLETED or not manifest.model_artifact_path:
            raise HTTPException(status_code=400, detail="该任务尚未完成训练，暂无可导出的模型产物。")
        art_dir = Path(manifest.model_artifact_path)
        if not art_dir.exists() or not art_dir.is_dir():
            raise HTTPException(status_code=404, detail="模型产物目录不存在。")

        mode = manifest.spec.mode if manifest.spec else TrainingMode.FINETUNE_LORA
        base_model = manifest.spec.base_model if manifest.spec else "Qwen/Qwen2.5-0.5B-Instruct"

        if mode == TrainingMode.FINETUNE_LORA:
            usage_code = (
                '"""AutoModel-Factory LoRA 微调模型调用示例（低内存 bfloat16 版）"""\n'
                "import torch\n"
                "from transformers import AutoModelForCausalLM, AutoTokenizer\n"
                "from peft import PeftModel\n\n"
                f'BASE_MODEL = r"{base_model}"\n'
                'ADAPTER_DIR = "./model"\n\n'
                "tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)\n"
                "base = AutoModelForCausalLM.from_pretrained(\n"
                "    BASE_MODEL, dtype=torch.bfloat16, low_cpu_mem_usage=True\n"
                ")\n"
                "model = PeftModel.from_pretrained(base, ADAPTER_DIR)\n"
                "model.eval()\n\n"
                '# 如需合并为一个独立完整模型目录：\n'
                '# merged = model.merge_and_unload()\n'
                '# merged.save_pretrained("./merged_model")\n'
                '# tokenizer.save_pretrained("./merged_model")\n\n'
                'prompt = "### Instruction:\\n请按指定格式回答问题。\\n### Response:\\n"\n'
                'inputs = tokenizer(prompt, return_tensors="pt")\n'
                "with torch.inference_mode():\n"
                "    outputs = model.generate(**inputs, max_new_tokens=64)\n"
                "print(tokenizer.decode(outputs[0], skip_special_tokens=True))\n"
            )
        else:
            usage_code = (
                '"""AutoModel-Factory 从零训练模型 (TinyCausalTransformerLM) 调用示例"""\n'
                "from pathlib import Path\n"
                "from engine.tiny_lm import TinyCausalTransformerLM\n\n"
                'model, tokenizer = TinyCausalTransformerLM.load_pretrained(Path("./model"))\n'
                'prompt = "### Instruction:\\n请解释核心术语。\\n### Response:\\n"\n'
                "prompt_ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)\n"
                "out_ids = model.generate(prompt_ids, max_new_tokens=64, eos_id=tokenizer.eos_id, temperature=0.2)\n"
                "print(tokenizer.decode(out_ids, skip_special_tokens=True))\n"
            )

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for file_path in sorted(art_dir.rglob("*")):
                if file_path.is_file():
                    rel = file_path.relative_to(art_dir).as_posix()
                    zf.write(file_path, arcname=f"model/{rel}")
            manifest_file = Path(manifest.run_dir) / "manifest.json"
            if manifest_file.exists():
                zf.write(manifest_file, arcname="manifest.json")
            zf.writestr("USAGE_EXAMPLE.py", usage_code.encode("utf-8"))

        buf.seek(0)
        filename = f"{run_id}_{mode.value}_model.zip"
        return StreamingResponse(
            buf,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.delete("/api/runs/{run_id}")
    def delete_run(run_id: str) -> Dict[str, Any]:
        """删除指定历史运行目录（运行中禁止删除）。"""
        _validate_run_id(run_id)
        with _TASKS_LOCK:
            task = _ACTIVE_TASKS.get(run_id)
            if task and not task.finished:
                raise HTTPException(status_code=409, detail="任务正在运行中，无法删除。")

        _INFERENCE_SERVICE.evict(run_id)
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

    print("AutoModel-Factory Web 工作台启动中（低内存子进程隔离模式）：http://127.0.0.1:8000")
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=False)
