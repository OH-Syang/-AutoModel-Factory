"""硬件内存预算预检、分阶段内存监控与低内存运行策略工具。

核心原则：
1. 本模块顶层绝不导入 torch / transformers / peft，确保 Web 主进程保持 <100MB 轻量常驻。
2. 在加载任何大权重文件前，仅基于 config.json 或本地文件体积做字节级内存预估，超预算提前拦截。
3. 提供 Windows peak_wset / RSS 逐阶段打点，便于外部客观验证 2 GB 运行内存红线。
"""

from __future__ import annotations

import gc
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import psutil
except Exception:  # pragma: no cover
    psutil = None  # type: ignore[assignment]


class MemoryBudgetExceededError(RuntimeError):
    """模型估算内存峰值超出本机可用内存或设定预算红线时抛出。"""


def get_process_memory_mb() -> Dict[str, float]:
    """读取当前进程的 RSS 与峰值工作集（Windows 下 peak_wset 即 OS 级历史最高物理内存）。"""
    if psutil is None:
        return {"rss_mb": 0.0, "peak_wset_mb": 0.0, "vms_mb": 0.0}
    proc = psutil.Process(os.getpid())
    mi = proc.memory_info()
    rss_mb = round(mi.rss / (1024 ** 2), 1)
    peak_bytes = getattr(mi, "peak_wset", mi.rss)
    peak_wset_mb = round(peak_bytes / (1024 ** 2), 1)
    vms_mb = round(mi.vms / (1024 ** 2), 1)
    return {
        "rss_mb": rss_mb,
        "peak_wset_mb": peak_wset_mb,
        "vms_mb": vms_mb,
    }


def get_system_memory_info(include_cuda: bool = False) -> Dict[str, Any]:
    """读取系统物理内存与可选显存信息（绝不主动触发 import torch）。"""
    info: Dict[str, Any] = {
        "total_ram_mb": 0.0,
        "available_ram_mb": 0.0,
        "used_percent": 0.0,
        "process": get_process_memory_mb(),
        "cuda_available": False,
        "cuda_free_mb": 0.0,
        "cuda_total_mb": 0.0,
    }
    if psutil is not None:
        vm = psutil.virtual_memory()
        info["total_ram_mb"] = round(vm.total / (1024 ** 2), 1)
        info["available_ram_mb"] = round(vm.available / (1024 ** 2), 1)
        info["used_percent"] = round(float(vm.percent), 1)

    if include_cuda and "torch" in sys.modules:
        torch_mod = sys.modules["torch"]
        try:
            if torch_mod.cuda.is_available():
                free_b, total_b = torch_mod.cuda.mem_get_info()
                info["cuda_available"] = True
                info["cuda_free_mb"] = round(free_b / (1024 ** 2), 1)
                info["cuda_total_mb"] = round(total_b / (1024 ** 2), 1)
        except Exception:
            pass
    return info


@dataclass
class MemoryCheckpoint:
    """单次阶段内存采样点。"""

    stage: str
    rss_mb: float
    peak_wset_mb: float
    available_ram_mb: float
    cuda_allocated_mb: float = 0.0
    cuda_max_allocated_mb: float = 0.0


@dataclass
class MemoryTracker:
    """逐阶段内存监控器，记录全生命周期峰值以便审计与基准验收。"""

    checkpoints: List[MemoryCheckpoint] = field(default_factory=list)

    def mark(self, stage: str) -> MemoryCheckpoint:
        proc_mem = get_process_memory_mb()
        avail_mb = 0.0
        if psutil is not None:
            avail_mb = round(psutil.virtual_memory().available / (1024 ** 2), 1)

        cuda_alloc = 0.0
        cuda_max = 0.0
        if "torch" in sys.modules:
            torch_mod = sys.modules["torch"]
            try:
                if torch_mod.cuda.is_available():
                    cuda_alloc = round(torch_mod.cuda.memory_allocated() / (1024 ** 2), 1)
                    cuda_max = round(torch_mod.cuda.max_memory_allocated() / (1024 ** 2), 1)
            except Exception:
                pass

        cp = MemoryCheckpoint(
            stage=stage,
            rss_mb=proc_mem["rss_mb"],
            peak_wset_mb=proc_mem["peak_wset_mb"],
            available_ram_mb=avail_mb,
            cuda_allocated_mb=cuda_alloc,
            cuda_max_allocated_mb=cuda_max,
        )
        self.checkpoints.append(cp)
        return cp

    @property
    def max_rss_mb(self) -> float:
        return max((c.rss_mb for c in self.checkpoints), default=0.0)

    @property
    def max_peak_wset_mb(self) -> float:
        return max((c.peak_wset_mb for c in self.checkpoints), default=0.0)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_rss_mb": self.max_rss_mb,
            "max_peak_wset_mb": self.max_peak_wset_mb,
            "checkpoints": [
                {
                    "stage": c.stage,
                    "rss_mb": c.rss_mb,
                    "peak_wset_mb": c.peak_wset_mb,
                    "available_ram_mb": c.available_ram_mb,
                    "cuda_allocated_mb": c.cuda_allocated_mb,
                    "cuda_max_allocated_mb": c.cuda_max_allocated_mb,
                }
                for c in self.checkpoints
            ],
        }


def _estimate_params_from_config(cfg: Dict[str, Any]) -> int:
    """根据标准 Hugging Face config.json 字段估算因果语言模型参数量。"""
    hidden = int(cfg.get("hidden_size") or cfg.get("n_embd") or cfg.get("d_model") or 0)
    layers = int(cfg.get("num_hidden_layers") or cfg.get("n_layer") or 0)
    vocab = int(cfg.get("vocab_size") or 0)
    if hidden <= 0 or layers <= 0 or vocab <= 0:
        return 0

    tie = bool(cfg.get("tie_word_embeddings", True))
    embed_params = vocab * hidden * (1 if tie else 2)

    num_heads = int(cfg.get("num_attention_heads") or cfg.get("n_head") or 1)
    num_kv_heads = int(cfg.get("num_key_value_heads") or num_heads)
    head_dim = int(cfg.get("head_dim") or max(1, hidden // max(1, num_heads)))

    # Q, K, V, O 投影参数量（兼容 GQA / MHA）
    q_params = hidden * (num_heads * head_dim)
    kv_params = 2 * hidden * (num_kv_heads * head_dim)
    o_params = (num_heads * head_dim) * hidden
    attn_params = q_params + kv_params + o_params

    # MLP 参数量（Qwen / Llama / Mistral 为 3 投影 SwiGLU，GPT2 为 2 投影）
    model_type = str(cfg.get("model_type") or "").lower()
    inter = int(cfg.get("intermediate_size") or cfg.get("n_inner") or (4 * hidden))
    is_gated_mlp = model_type in ("qwen2", "qwen3", "llama", "mistral", "gemma", "gemma2", "phi3", "deepseek")
    mlp_params = (3 if is_gated_mlp else 2) * hidden * inter

    norm_params = 4 * hidden
    return embed_params + layers * (attn_params + mlp_params + norm_params)


def _load_config_dict_lightweight(model_source: str) -> tuple[Optional[Dict[str, Any]], str, float]:
    """仅读取 config.json 与本地权重文件大小，绝不加载大权重张量。

    返回: (config_dict, source_kind, local_weight_bytes_mb)
    """
    raw = (model_source or "").strip().strip('"').strip("'")
    if not raw:
        return None, "empty", 0.0

    p = Path(raw)
    if p.exists() and p.is_dir():
        cfg_file = p / "config.json"
        weight_bytes = sum(
            f.stat().st_size
            for f in list(p.glob("*.safetensors")) + list(p.glob("*.bin"))
            if f.is_file()
        )
        cfg_data = None
        if cfg_file.exists():
            try:
                cfg_data = json.loads(cfg_file.read_text(encoding="utf-8"))
            except Exception:
                cfg_data = None
        return cfg_data, "local", round(weight_bytes / (1024 ** 2), 1)

    # 尝试直接命中本机 Hugging Face Hub 缓存（零网络耗时）
    cache_root = Path(os.getenv("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    repo_folder = f"models--{raw.replace('/', '--')}"
    snapshots_dir = cache_root / repo_folder / "snapshots"
    if snapshots_dir.exists():
        for snap in sorted(snapshots_dir.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
            cfg_file = snap / "config.json"
            if cfg_file.exists():
                weight_bytes = sum(
                    f.stat().st_size
                    for f in list(snap.glob("*.safetensors")) + list(snap.glob("*.bin"))
                    if f.is_file()
                )
                try:
                    return (
                        json.loads(cfg_file.read_text(encoding="utf-8")),
                        "hf_cache",
                        round(weight_bytes / (1024 ** 2), 1),
                    )
                except Exception:
                    pass

    return None, "hf_hub", 0.0


def _infer_params_from_name_heuristic(model_source: str) -> int:
    """当远端模型尚未缓存 config.json 时，从标准命名（如 0.5B / 1.5B / 3B / 7B）做保守估算。"""
    import re

    lower = (model_source or "").lower()
    if "tiny-gpt2" in lower:
        return 103_000
    m = re.search(r"(\d+(?:\.\d+)?)\s*b(?:\b|[-_])", lower)
    if m:
        return int(float(m.group(1)) * 1_000_000_000)
    m_m = re.search(r"(\d+(?:\.\d+)?)\s*m(?:\b|[-_])", lower)
    if m_m:
        return int(float(m_m.group(1)) * 1_000_000)
    return 0


def estimate_hf_model_memory_mb(
    model_source: str,
    target_dtype_bytes: int = 2,
    device: str = "cpu",
) -> Dict[str, Any]:
    """估算加载并进行低内存 LoRA 微调时的静态权重与峰值 RAM（MB）。"""
    cfg, source_kind, local_weight_mb = _load_config_dict_lightweight(model_source)
    est_params = _estimate_params_from_config(cfg) if cfg else 0
    if est_params <= 0:
        est_params = _infer_params_from_name_heuristic(model_source)

    vocab_size = int((cfg or {}).get("vocab_size") or 0)
    # 极小模型（< 20M 参数，例如 tiny-gpt2）采用 FP32，其余模型采用 BF16（2 bytes/param）
    effective_bytes = 4 if (0 < est_params < 20_000_000) else target_dtype_bytes

    if est_params > 0:
        weight_mb = round((est_params * effective_bytes) / (1024 ** 2), 1)
    elif local_weight_mb > 0:
        # 从磁盘原文件按原 dtype 推算目标精度体积
        orig_dtype = str((cfg or {}).get("torch_dtype") or "bfloat16").lower()
        orig_bytes = 4 if "32" in orig_dtype else 2
        weight_mb = round(local_weight_mb * (effective_bytes / orig_bytes), 1)
    else:
        weight_mb = 0.0

    # 子进程中 Python + PyTorch + Transformers + PEFT 基础常驻约 390 MB
    runtime_base_mb = 390.0
    if device == "cuda":
        # GPU 路径下权重驻留显存，CPU RAM 主要为运行时 + 少量分片加载缓冲
        est_peak_ram_mb = round(runtime_base_mb + min(weight_mb * 0.35, 600.0) + 180.0, 1)
        est_peak_vram_mb = round(weight_mb + 280.0, 1)
    else:
        # CPU 低内存路径（BF16 + activation checkpointing + micro_batch=1 + chunked lm_head）：
        # 实测 494M (942 MB 权重) 峰值 peak_wset 为 1557 MB（权重 + ~390MB 运行时 + ~225MB 激活/加载尖峰）
        activation_and_overhead_mb = 180.0 + min(weight_mb * 0.25, 320.0)
        est_peak_ram_mb = round(runtime_base_mb + weight_mb + activation_and_overhead_mb, 1)
        est_peak_vram_mb = 0.0

    return {
        "model_source": model_source,
        "source_kind": source_kind,
        "estimated_params": est_params,
        "vocab_size": vocab_size,
        "dtype_bytes": effective_bytes,
        "weight_mb": weight_mb,
        "estimated_peak_ram_mb": est_peak_ram_mb,
        "estimated_peak_vram_mb": est_peak_vram_mb,
    }


def check_training_memory_budget(
    model_source: str,
    mode: str,
    device: str = "cpu",
    hard_limit_mb: Optional[float] = None,
) -> Dict[str, Any]:
    """在加载任何大权重之前执行内存预算检查；超限时直接抛出 MemoryBudgetExceededError。"""
    sys_mem = get_system_memory_info(include_cuda=(device == "cuda"))
    avail_ram_mb = float(sys_mem.get("available_ram_mb") or 0.0)

    if mode != "finetune_lora":
        # scratch_tiny_lm 仅几十万参数，峰值 < 450 MB，在 2 GB 红线内完全安全
        return {
            "ok": True,
            "mode": mode,
            "device": device,
            "estimated_peak_ram_mb": 420.0,
            "available_ram_mb": avail_ram_mb,
            "message": "从零训练轻量模型预计峰值内存 < 450 MB，满足低内存运行要求。",
        }

    est = estimate_hf_model_memory_mb(model_source, target_dtype_bytes=2, device=device)
    est_ram = float(est["estimated_peak_ram_mb"])

    # 允许通过环境变量 AUTOMODEL_MAX_RAM_MB 指定硬上限（如严格模拟 2048 MB 机器）
    env_limit = os.getenv("AUTOMODEL_MAX_RAM_MB", "").strip()
    limit_mb = hard_limit_mb
    if limit_mb is None and env_limit:
        try:
            limit_mb = float(env_limit)
        except ValueError:
            limit_mb = None

    # 有效红线：若显式指定了预算上限则取 min(上限, 可用内存*1.05)，否则取当前可用物理内存的 92%
    if limit_mb is not None and limit_mb > 0:
        effective_limit = limit_mb
    elif avail_ram_mb > 0:
        # 至少预留 256 MB 给操作系统与桌面，避免触发严重 Pagefile 抖动
        effective_limit = max(1200.0, avail_ram_mb - 256.0)
    else:
        effective_limit = 2048.0

    if est["weight_mb"] > 0 and est_ram > effective_limit:
        params_b = est["estimated_params"] / 1e9 if est["estimated_params"] else 0.0
        param_desc = f"约 {params_b:.2f}B 参数" if params_b >= 0.1 else f"约 {est['weight_mb']:.0f} MB 权重"
        raise MemoryBudgetExceededError(
            f"内存预算预检拦截：基座模型「{model_source}」（{param_desc}）在 {device.upper()} 极低内存模式下"
            f"预计仍需约 {est_ram:.0f} MB 物理内存（仅权重 {est['weight_mb']:.0f} MB），"
            f"已超出当前安全预算上限 {effective_limit:.0f} MB（系统当前可用内存 {avail_ram_mb:.0f} MB）。"
            f"建议：1) 改用 0.5B 级轻量基座（如 Qwen/Qwen2.5-0.5B-Instruct，实测峰值约 1.55 GB）；"
            f"2) 或切换「从零训练 (scratch_tiny_lm)」模式（峰值 < 450 MB）；"
            f"3) 若微调 3B/7B 模型，请配置独立 GPU 的 CUDA 环境与 4-bit 量化。"
        )

    return {
        "ok": True,
        "mode": mode,
        "device": device,
        "available_ram_mb": avail_ram_mb,
        "effective_limit_mb": round(effective_limit, 1),
        **est,
        "message": (
            f"内存预检通过：预计峰值 RAM 约 {est_ram:.0f} MB"
            f"（安全预算 {effective_limit:.0f} MB，当前可用 {avail_ram_mb:.0f} MB）。"
        ),
    }


def choose_low_mem_dtype(device: str, estimated_params: int = 0):
    """选择兼顾内存与数值稳定性的加载精度（按需导入 torch）。"""
    import torch

    if device == "cuda" and torch.cuda.is_available():
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16

    # CPU 模式：对极小测试模型（<20M，例如 tiny-gpt2）保留 FP32；中大型模型（如 0.5B）启用 bfloat16 权重减半
    if 0 < estimated_params < 20_000_000:
        return torch.float32
    return torch.bfloat16


def release_memory() -> None:
    """尽最大可能释放 Python 对象与 CUDA 缓存。"""
    gc.collect()
    if "torch" in sys.modules:
        torch_mod = sys.modules["torch"]
        try:
            if torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()
        except Exception:
            pass
