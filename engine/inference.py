"""统一模型推理引擎（零主进程顶层 PyTorch 依赖 + 单槽低内存缓存 + 空闲自动卸载）。"""

from __future__ import annotations

import re
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Optional

from core.memory_guard import (
    choose_low_mem_dtype,
    estimate_hf_model_memory_mb,
    get_system_memory_info,
    release_memory,
)
from core.state import InstructionSample, RunManifest, TrainingMode


def _format_prompt_light(sample: InstructionSample) -> str:
    """无 PyTorch 依赖的统一提示模板（与 engine.trainer.format_prompt 保持完全一致）。"""
    if sample.input.strip():
        return f"### Instruction:\n{sample.instruction.strip()}\n### Input:\n{sample.input.strip()}\n### Response:\n"
    return f"### Instruction:\n{sample.instruction.strip()}\n### Response:\n"


def _sanitize_reply(text: str) -> str:
    """清理不完整 UTF-8 字节截断产生的替换字符与异常控制符，防止界面出现乱码符号。"""
    cleaned = (text or "").replace("\ufffd", "")
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", cleaned)
    return cleaned.strip()


def _detect_model_warning(manifest: RunManifest) -> Optional[str]:
    """检测当前模型是否属于仅用于流程测试的随机基座，向前端输出坦诚提示。"""
    spec = manifest.spec
    if not spec:
        return None
    base_lower = (spec.base_model or "").lower()
    if spec.mode == TrainingMode.FINETUNE_LORA and "tiny-gpt2" in base_lower:
        return (
            "当前记录使用的是极轻流程测试基座「sshleifer/tiny-gpt2」（2 维随机权重，不含中英文语言能力），"
            "因此生成随机英文词属于正常现象。如需真实中文对话效果，请新建任务并在「设置 → 基座模型」中使用 "
            "Qwen/Qwen2.5-0.5B-Instruct 或本地中文模型目录。"
        )
    if manifest.eval_report and manifest.eval_report.after.perplexity > 1000:
        return (
            f"当前模型训练后验证集困惑度仍较高（PPL={manifest.eval_report.after.perplexity:.1f}），"
            "回复可能不稳定；建议使用预训练中文基座模型或增加训练轮数重新训练。"
        )
    return None


class _CachedRunner:
    """封装单个已加载运行的推理上下文与最近访问时间。"""

    def __init__(self, mode: TrainingMode, device: str, payload: Dict[str, Any]) -> None:
        self.mode = mode
        self.device = device
        self.payload = payload
        self.last_used = time.monotonic()


class ModelInferenceService:
    """极低内存单槽 LRU 推理服务：按需延迟导入 PyTorch，支持主动清仓与空闲自动卸载。"""

    def __init__(self, max_cached_runs: int = 1, idle_ttl_seconds: int = 300) -> None:
        self.max_cached_runs = max(1, max_cached_runs)
        self.idle_ttl_seconds = max(30, int(idle_ttl_seconds))
        self._cache: "OrderedDict[str, _CachedRunner]" = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def _detect_device() -> str:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"

    def cached_count(self) -> int:
        with self._lock:
            return len(self._cache)

    def evict(self, run_id: str) -> None:
        """从缓存中移除指定运行，释放权重内存与文件句柄。"""
        removed = None
        with self._lock:
            removed = self._cache.pop(run_id, None)
        if removed is not None:
            removed.payload.clear()
            del removed
            release_memory()

    def evict_all(self) -> int:
        """立即释放全部已缓存推理模型（例如启动新训练子进程前腾空 2GB 内存预算）。"""
        with self._lock:
            count = len(self._cache)
            items = list(self._cache.values())
            self._cache.clear()
        for item in items:
            item.payload.clear()
        items.clear()
        if count > 0:
            release_memory()
        return count

    def evict_idle(self) -> int:
        """卸载超过空闲阈值的常驻推理模型。"""
        now = time.monotonic()
        expired_items = []
        with self._lock:
            expired_ids = [
                rid for rid, r in self._cache.items() if (now - r.last_used) >= self.idle_ttl_seconds
            ]
            for rid in expired_ids:
                expired_items.append(self._cache.pop(rid))
        for item in expired_items:
            item.payload.clear()
        count = len(expired_items)
        expired_items.clear()
        if count > 0:
            release_memory()
        return count

    def _get_or_load(self, manifest: RunManifest) -> _CachedRunner:
        if not manifest.spec or not manifest.model_artifact_path:
            raise ValueError("该运行尚未完成训练或缺少模型产物路径。")

        artifact_dir = Path(manifest.model_artifact_path)
        if not artifact_dir.exists():
            raise FileNotFoundError(f"模型产物目录不存在：{artifact_dir}")

        self.evict_idle()

        with self._lock:
            cached = self._cache.get(manifest.run_id)
            if cached is not None:
                cached.last_used = time.monotonic()
                self._cache.move_to_end(manifest.run_id)
                return cached
            # 加载新模型前先清掉超出槽位的旧模型，避免新旧两份大模型同时驻留内存！
            evicted = []
            while len(self._cache) >= self.max_cached_runs:
                _, old_runner = self._cache.popitem(last=False)
                evicted.append(old_runner)

        if evicted:
            for item in evicted:
                item.payload.clear()
            evicted.clear()
            release_memory()

        mode = manifest.spec.mode
        if mode == TrainingMode.FINETUNE_LORA:
            runner = self._load_lora_runner(manifest, artifact_dir)
        else:
            runner = self._load_scratch_runner(artifact_dir)

        with self._lock:
            self._cache[manifest.run_id] = runner
            self._cache.move_to_end(manifest.run_id)
            while len(self._cache) > self.max_cached_runs:
                _, old_runner = self._cache.popitem(last=False)
                old_runner.payload.clear()
        return runner

    def _load_lora_runner(self, manifest: RunManifest, adapter_dir: Path) -> _CachedRunner:
        from peft import PeftModel
        from transformers import AutoTokenizer

        from engine.trainer import load_hf_causal_lm_low_mem, resolve_base_model_reference

        device = self._detect_device()
        base_ref_dir = adapter_dir.parent / "base_model_ref"
        base_source, _ = resolve_base_model_reference(base_ref_dir, manifest.spec.base_model)

        tok_source = str(adapter_dir) if (adapter_dir / "tokenizer_config.json").exists() else base_source
        tokenizer = AutoTokenizer.from_pretrained(tok_source)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token or "<|endoftext|>"

        est = estimate_hf_model_memory_mb(base_source, target_dtype_bytes=2, device=device)
        load_dtype = choose_low_mem_dtype(device, estimated_params=int(est.get("estimated_params") or 0))
        base_model = load_hf_causal_lm_low_mem(base_source, dtype=load_dtype)
        if device != "cpu":
            base_model.to(device)
        peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
        if device != "cpu":
            peft_model.to(device)
        peft_model.eval()

        return _CachedRunner(
            mode=TrainingMode.FINETUNE_LORA,
            device=device,
            payload={"model": peft_model, "tokenizer": tokenizer},
        )

    def _load_scratch_runner(self, trained_dir: Path) -> _CachedRunner:
        from engine.tiny_lm import TinyCausalTransformerLM

        device = self._detect_device()
        after_model, after_tok = TinyCausalTransformerLM.load_pretrained(trained_dir, device=device)
        after_model.eval()

        init_dir = trained_dir.parent / "scratch_init_ref"
        before_model = None
        before_tok = None
        if init_dir.exists() and (init_dir / "model.pt").exists():
            before_model, before_tok = TinyCausalTransformerLM.load_pretrained(init_dir, device=device)
            before_model.eval()

        return _CachedRunner(
            mode=TrainingMode.SCRATCH_TINY_LM,
            device=device,
            payload={
                "after_model": after_model,
                "after_tokenizer": after_tok,
                "before_model": before_model,
                "before_tokenizer": before_tok,
            },
        )

    def chat(
        self,
        manifest: RunManifest,
        message: str,
        context_input: str = "",
        compare: bool = True,
        max_new_tokens: int = 96,
        temperature: float = 0.2,
    ) -> Dict[str, Any]:
        """对指定运行的模型执行推理；compare=True 时同时返回训练前与训练后的回答。"""
        clean_msg = message.strip()
        if not clean_msg:
            raise ValueError("请输入对话内容。")

        max_new_tokens = max(8, min(int(max_new_tokens), 512))
        temperature = max(0.0, min(float(temperature), 2.0))

        runner = self._get_or_load(manifest)
        sample = InstructionSample(instruction=clean_msg, input=context_input.strip(), output="")
        prompt = _format_prompt_light(sample)

        t0 = time.perf_counter()
        if runner.mode == TrainingMode.FINETUNE_LORA:
            after_text = self._generate_hf(
                runner.payload["model"],
                runner.payload["tokenizer"],
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                disable_adapter=False,
                device=runner.device,
            )
            before_text = None
            if compare:
                before_text = self._generate_hf(
                    runner.payload["model"],
                    runner.payload["tokenizer"],
                    prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    disable_adapter=True,
                    device=runner.device,
                )
        else:
            after_text = self._generate_scratch(
                runner.payload["after_model"],
                runner.payload["after_tokenizer"],
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                device=runner.device,
            )
            before_text = None
            if compare and runner.payload["before_model"] is not None:
                before_text = self._generate_scratch(
                    runner.payload["before_model"],
                    runner.payload["before_tokenizer"],
                    prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    device=runner.device,
                )

        latency_ms = int((time.perf_counter() - t0) * 1000)
        return {
            "run_id": manifest.run_id,
            "mode": runner.mode.value,
            "device": runner.device,
            "prompt_used": prompt,
            "after_reply": _sanitize_reply(after_text),
            "before_reply": _sanitize_reply(before_text) if before_text is not None else None,
            "latency_ms": latency_ms,
            "warning": _detect_model_warning(manifest),
        }

    def _generate_hf(
        self,
        peft_model: Any,
        tokenizer: Any,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
        disable_adapter: bool,
        device: str,
    ) -> str:
        import torch

        with torch.inference_mode():
            max_pos = getattr(peft_model.config, "n_positions", None) or getattr(
                peft_model.config, "max_position_embeddings", 256
            )
            max_pos = int(max_pos)
            safe_new = min(max_new_tokens, max(8, max_pos // 2))
            max_prompt_len = max(16, max_pos - safe_new)

            enc = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=max_prompt_len,
            ).to(device)

            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": safe_new,
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": tokenizer.eos_token_id,
            }
            if temperature <= 1e-4:
                gen_kwargs["do_sample"] = False
            else:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = 0.9

            if disable_adapter and hasattr(peft_model, "disable_adapter"):
                with peft_model.disable_adapter():
                    out_ids = peft_model.generate(**enc, **gen_kwargs)
            else:
                out_ids = peft_model.generate(**enc, **gen_kwargs)

            new_tokens = out_ids[0][enc["input_ids"].shape[1] :]
            return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def _generate_scratch(
        self,
        model: Any,
        tokenizer: Any,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
        device: str,
    ) -> str:
        import torch

        with torch.inference_mode():
            prompt_ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
            out_ids = model.generate(
                prompt_ids,
                max_new_tokens=max_new_tokens,
                eos_id=tokenizer.eos_id,
                temperature=temperature,
                device=device,
            )
            decoded = tokenizer.decode(out_ids, skip_special=True).strip()
            if decoded.startswith("{"):
                depth = 0
                for idx, ch in enumerate(decoded):
                    if ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                        if depth == 0:
                            return decoded[: idx + 1]
            return decoded


def inspect_model_source(model_path_or_id: str) -> Dict[str, Any]:
    """检测用户输入的基座模型是有效本地 HF 目录还是 HF Hub 模型 ID，并附带低内存估算提示。"""
    raw = (model_path_or_id or "").strip().strip('"').strip("'")
    if not raw:
        return {"ok": False, "kind": "empty", "message": "请输入 Hugging Face 模型名或本地模型文件夹路径。"}

    p = Path(raw)
    looks_local = (
        p.exists()
        or raw.startswith((".", "/", "\\"))
        or (len(raw) >= 2 and raw[1] == ":")
        or "\\" in raw
    )

    if looks_local:
        if not p.exists():
            return {
                "ok": False,
                "kind": "local_missing",
                "message": f"未找到该本地路径：{raw}，请检查文件夹路径是否正确。",
            }
        if p.is_file():
            if p.suffix.lower() == ".gguf":
                return {
                    "ok": False,
                    "kind": "gguf_unsupported",
                    "message": "检测到 .gguf 量化单文件。PyTorch LoRA 微调需要 Hugging Face 原始权重文件夹（含 config.json 与 .safetensors/.bin），暂不支持直接微调 .gguf。",
                }
            return {
                "ok": False,
                "kind": "local_file",
                "message": "请填写包含模型文件的「文件夹路径」，而不是单个文件。",
            }

        has_config = (p / "config.json").exists()
        weight_files = list(p.glob("*.safetensors")) + list(p.glob("*.bin"))
        tok_files = (
            list(p.glob("tokenizer*.json"))
            + list(p.glob("vocab.*"))
            + list(p.glob("*.model"))
        )
        if not has_config or not weight_files:
            missing = []
            if not has_config:
                missing.append("config.json")
            if not weight_files:
                missing.append("权重文件(.safetensors/.bin)")
            return {
                "ok": False,
                "kind": "local_incomplete",
                "message": f"目录存在，但缺少标准 Hugging Face 必需文件：{', '.join(missing)}。",
            }

        est = estimate_hf_model_memory_mb(str(p.resolve()), target_dtype_bytes=2, device="cpu")
        sys_mem = get_system_memory_info(include_cuda=False)
        avail_mb = float(sys_mem.get("available_ram_mb") or 0.0)
        est_ram = float(est.get("estimated_peak_ram_mb") or 0.0)
        mem_tip = f"预计低内存模式峰值约 {est_ram:.0f} MB" if est.get("weight_mb", 0) > 0 else ""
        if avail_mb > 0 and est.get("weight_mb", 0) > 0 and est_ram > max(1200.0, avail_mb - 256.0):
            mem_tip += f"（警告：超出当前可用内存 {avail_mb:.0f} MB，CPU 模式可能被预检拦截）"

        tok_tip = "含分词器" if tok_files else "未检测到标准分词器文件（加载时可能报错）"
        extra = f"；{mem_tip}" if mem_tip else ""
        return {
            "ok": True,
            "kind": "local_hf",
            "resolved_path": str(p.resolve()),
            "memory_estimate": est,
            "message": f"本地 Hugging Face 模型目录有效（发现 {len(weight_files)} 个权重文件，{tok_tip}{extra}）。",
        }

    if "/" in raw and not raw.startswith("/") and not raw.endswith("/"):
        est = estimate_hf_model_memory_mb(raw, target_dtype_bytes=2, device="cpu")
        mem_tip = (
            f"，低内存模式预计峰值约 {est['estimated_peak_ram_mb']:.0f} MB"
            if est.get("weight_mb", 0) > 0
            else ""
        )
        return {
            "ok": True,
            "kind": "hf_hub",
            "memory_estimate": est,
            "message": f"识别为 Hugging Face 在线模型 ID「{raw}」{mem_tip}，启动训练时将自动加载。",
        }

    return {
        "ok": False,
        "kind": "unknown",
        "message": "未识别该模型格式。请输入标准 Hugging Face 模型名（如 Qwen/Qwen2.5-0.5B-Instruct）或本地模型目录绝对路径。",
    }
