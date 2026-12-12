"""双轨训练引擎：支持 finetune_lora（Hugging Face + PEFT 极低内存模式）与 scratch_tiny_lm（纯 PyTorch 从零训练）。"""

from __future__ import annotations

import json
import math
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from core.memory_guard import (
    MemoryTracker,
    check_training_memory_budget,
    choose_low_mem_dtype,
    estimate_hf_model_memory_mb,
    release_memory,
)
from core.state import InstructionSample, LossPoint, TrainingMode, TrainingSpec
from engine.tiny_lm import CharTokenizer, TinyCausalTransformerLM


def format_prompt(sample: InstructionSample) -> str:
    """统一训练与评测的指令提示前缀。"""
    if sample.input.strip():
        return f"### Instruction:\n{sample.instruction.strip()}\n### Input:\n{sample.input.strip()}\n### Response:\n"
    return f"### Instruction:\n{sample.instruction.strip()}\n### Response:\n"


def format_training_text(sample: InstructionSample, eos_token: str = "") -> str:
    """拼接完整监督微调文本。"""
    return f"{format_prompt(sample)}{sample.output.strip()}{eos_token}"


def load_hf_causal_lm_low_mem(
    model_source: str,
    dtype: Any,
    local_files_only: bool = False,
):
    """以极低 CPU 内存峰值加载 Hugging Face CausalLM（兼容 transformers 4.x/5.x）。"""
    from transformers import AutoModelForCausalLM

    common_kwargs: Dict[str, Any] = {
        "low_cpu_mem_usage": True,
        "local_files_only": local_files_only,
    }
    # transformers 5.x 推荐 dtype=，4.x 使用 torch_dtype=
    try:
        return AutoModelForCausalLM.from_pretrained(model_source, dtype=dtype, **common_kwargs)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(model_source, torch_dtype=dtype, **common_kwargs)


def resolve_base_model_reference(base_ref_dir: Path, fallback_model_name: str) -> Tuple[str, Optional[str]]:
    """解析基座模型加载源：兼容轻量引用索引 base_model_ref.json 与历史整份权重目录。

    返回: (source_path_or_repo_id, saved_dtype_str)
    """
    ref_json = base_ref_dir / "base_model_ref.json"
    if ref_json.exists():
        try:
            data = json.loads(ref_json.read_text(encoding="utf-8"))
            resolved = str(data.get("resolved_source") or data.get("base_model") or fallback_model_name)
            return resolved, data.get("dtype")
        except Exception:
            pass
    # 兼容历史运行留下的完整权重目录或离线随机兜底模型
    if base_ref_dir.exists() and (base_ref_dir / "config.json").exists():
        has_weights = bool(list(base_ref_dir.glob("*.safetensors")) or list(base_ref_dir.glob("*.bin")))
        if has_weights:
            return str(base_ref_dir), None
    return fallback_model_name, None


@dataclass
class TrainingResult:
    """训练引擎输出产物描述（可选携带活跃模型引用供评测阶段原地复用，避免二次加载）。"""

    mode: TrainingMode
    artifact_dir: Path
    base_reference_dir: Path
    loss_curve: List[LossPoint]
    device: str
    trainable_params: int
    total_params: int
    base_model_source: str
    dtype_name: str = "float32"
    memory_profile: Dict[str, Any] = field(default_factory=dict)
    live_model: Any = None
    live_tokenizer: Any = None


class _DynamicTokenizedDataset(Dataset):
    """变长自回归语言模型监督数据集（配合动态 Padding Collate 消除冗余计算与内存）。"""

    def __init__(
        self,
        encoded_samples: List[Tuple[List[int], int]],
        max_len: int,
    ) -> None:
        self.samples = [(seq[:max_len], p_len) for seq, p_len in encoded_samples if len(seq) >= 2]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int]]:
        seq, prompt_len = self.samples[idx]
        labels = list(seq)
        # 仅在 response 区域计算损失；若截断导致 response 为空则退回全序列
        if 0 < prompt_len < len(seq) - 1:
            for i in range(prompt_len):
                labels[i] = -100
        return seq, labels


def _make_dynamic_collate(pad_id: int):
    """按当前 micro-batch 实际最长序列对齐，避免静态补齐到 max_seq_len 浪费内存。"""

    def _collate(batch: List[Tuple[List[int], List[int]]]) -> Tuple[torch.Tensor, torch.Tensor]:
        max_len = max(len(seq) for seq, _ in batch)
        input_rows: List[List[int]] = []
        label_rows: List[List[int]] = []
        for seq, labels in batch:
            pad_len = max_len - len(seq)
            input_rows.append(seq + [pad_id] * pad_len)
            label_rows.append(labels + [-100] * pad_len)
        return torch.tensor(input_rows, dtype=torch.long), torch.tensor(label_rows, dtype=torch.long)

    return _collate


def _enable_low_mem_checkpointing(model: nn.Module) -> bool:
    """开启激活检查点与输入梯度要求（兼容 transformers v4/v5），把多层激活内存压到极低。"""
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    enabled = False
    if hasattr(model, "activation_checkpointing_enable"):
        try:
            model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
            enabled = True
        except TypeError:
            try:
                model.activation_checkpointing_enable()
                enabled = True
            except Exception:
                enabled = False
        except Exception:
            enabled = False

    if not enabled and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            enabled = True
        except TypeError:
            try:
                model.gradient_checkpointing_enable()
                enabled = True
            except Exception:
                enabled = False
        except Exception:
            enabled = False

    if enabled and hasattr(model, "enable_input_require_grads"):
        try:
            model.enable_input_require_grads()
        except Exception:
            pass
    return enabled


def _extract_backbone_and_lm_head(peft_model: nn.Module) -> Tuple[Optional[nn.Module], Optional[nn.Module]]:
    """尝试提取 PEFT 包裹的底层主干网络与输出词表头，用于大词表分块 CrossEntropy 削峰。"""
    inner = getattr(peft_model, "base_model", None)
    inner = getattr(inner, "model", inner)
    if inner is None:
        return None, None

    lm_head = inner.get_output_embeddings() if hasattr(inner, "get_output_embeddings") else getattr(inner, "lm_head", None)
    backbone = getattr(inner, "model", None) or getattr(inner, "transformer", None)
    if backbone is None or lm_head is None:
        return None, None
    # 若 lm_head 本身存在可训练参数，则走标准路径确保不遗漏 lm_head 梯度
    if any(p.requires_grad for p in lm_head.parameters()):
        return None, None
    return backbone, lm_head


class DualModeTrainer:
    """统一的双轨训练调度器（内置 2 GB 内存红线削峰与预算哨兵）。"""

    def __init__(self, seed: int = 42, keep_model_for_eval: bool = True) -> None:
        self.seed = seed
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.keep_model_for_eval = keep_model_for_eval

    def _set_seed(self) -> None:
        random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    def train(
        self,
        spec: TrainingSpec,
        train_samples: List[InstructionSample],
        output_model_dir: Path,
    ) -> TrainingResult:
        """根据 TrainingSpec.mode 自动路由至 LoRA 微调或从零训练。"""
        self._set_seed()
        output_model_dir.mkdir(parents=True, exist_ok=True)
        if spec.mode == TrainingMode.FINETUNE_LORA:
            return self._train_lora(spec, train_samples, output_model_dir)
        return self._train_scratch_tiny_lm(spec, train_samples, output_model_dir)

    def _load_hf_base_model(
        self,
        base_model_name: str,
        base_cache_dir: Path,
        load_dtype: Any,
    ):
        """以极低内存加载开源 HF 基座模型；不再复制整份大权重到 runs/，仅写轻量引用索引。"""
        from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel

        resolved_source = base_model_name
        is_fallback = False

        try:
            tokenizer = AutoTokenizer.from_pretrained(base_model_name)
            model = load_hf_causal_lm_low_mem(base_model_name, dtype=load_dtype)
            source = f"local://{base_model_name}" if Path(base_model_name).exists() else f"huggingface://{base_model_name}"
        except Exception:
            # 尝试国内镜像或离线兜底构建标准微型 GPT2 架构，确保闭环不因断网崩溃
            os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
            try:
                tokenizer = AutoTokenizer.from_pretrained(base_model_name)
                model = load_hf_causal_lm_low_mem(base_model_name, dtype=load_dtype)
                source = f"hf-mirror://{base_model_name}"
            except Exception:
                cfg = GPT2Config(
                    vocab_size=50257,
                    n_positions=256,
                    n_ctx=256,
                    n_embd=64,
                    n_layer=2,
                    n_head=2,
                )
                model = GPT2LMHeadModel(cfg)
                tokenizer = AutoTokenizer.from_pretrained(base_model_name, local_files_only=True)
                source = f"local-fallback://{base_model_name}"
                is_fallback = True

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token or "<|endoftext|>"
            if tokenizer.eos_token is None:
                tokenizer.add_special_tokens({"eos_token": "<|endoftext|>", "pad_token": "<|endoftext|>"})
                model.resize_token_embeddings(len(tokenizer))

        base_cache_dir.mkdir(parents=True, exist_ok=True)
        total_loaded_params = sum(p.numel() for p in model.parameters())
        if is_fallback or total_loaded_params < 2_000_000:
            # 临时兜底模型或极微型测试基座（<2M，磁盘仅数百 KB）保存副本，便于离线复测
            model.save_pretrained(base_cache_dir)
            tokenizer.save_pretrained(base_cache_dir)
        else:
            # 真实大模型仅保存轻量 JSON 索引（几百字节），彻底避免复制 1~14GB 权重造成内存与磁盘尖峰
            ref_payload = {
                "base_model": base_model_name,
                "resolved_source": str(Path(resolved_source).resolve()) if Path(resolved_source).exists() else resolved_source,
                "source": source,
                "dtype": str(load_dtype).replace("torch.", ""),
            }
            (base_cache_dir / "base_model_ref.json").write_text(
                json.dumps(ref_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        return model, tokenizer, source

    @staticmethod
    def _infer_lora_target_modules(model: nn.Module) -> List[str]:
        """根据模型线性层命名自动匹配 LoRA 注入目标模块（兼容 GPT2 / Qwen / Llama 等）。"""
        linear_names = {
            name.split(".")[-1]
            for name, mod in model.named_modules()
            if isinstance(mod, nn.Linear) or mod.__class__.__name__ == "Conv1D"
        }
        for candidates in (
            ["q_proj", "v_proj"],
            ["c_attn"],
            ["query_key_value"],
            ["q_lin", "v_lin"],
        ):
            matched = [c for c in candidates if c in linear_names]
            if matched:
                return matched
        fallback = [n for n in sorted(linear_names) if n != "lm_head"]
        return fallback[:2] if fallback else ["c_attn"]

    @staticmethod
    def _chunked_lm_backward(
        backbone: nn.Module,
        lm_head: nn.Module,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        loss_scale: float,
        chunk_size: int = 32,
    ) -> Optional[float]:
        """大词表分块 LM-Head CrossEntropy 反向传播：避免一次性物化 [B, L, vocab] FP32 Logits。

        数学等价性：
        1. 对 valid_hidden 做 detach 后逐 chunk 算 lm_head(h) 与 CrossEntropy 并反向，累加得到精确的 dL/d(valid_hidden)；
        2. 再调用 valid_hidden.backward(grad_hidden) 一次反传至主干与 LoRA 参数；
        3. 与整张 logits 一次性 backward 的梯度在浮点精度内完全等价，但大词表峰值内存可直降 >90%。
        """
        out = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        hidden = out.last_hidden_state[:, :-1, :]
        shift_labels = labels[:, 1:]
        valid_mask = shift_labels != -100
        total_valid = int(valid_mask.sum().item())
        if total_valid <= 0:
            del out, hidden
            return None

        valid_hidden = hidden[valid_mask]
        valid_targets = shift_labels[valid_mask]
        del out, hidden

        valid_hidden_detached = valid_hidden.detach().requires_grad_(True)
        raw_loss_sum = 0.0

        for start in range(0, total_valid, chunk_size):
            end = min(start + chunk_size, total_valid)
            h_slice = valid_hidden_detached[start:end]
            t_slice = valid_targets[start:end]
            logits_chunk = lm_head(h_slice).float()
            chunk_ce_sum = F.cross_entropy(logits_chunk, t_slice, reduction="sum")
            raw_loss_sum += float(chunk_ce_sum.item())
            scaled_chunk_loss = chunk_ce_sum / (total_valid * loss_scale)
            scaled_chunk_loss.backward()
            del logits_chunk, chunk_ce_sum, scaled_chunk_loss

        grad_hidden = valid_hidden_detached.grad
        del valid_hidden_detached
        if grad_hidden is not None:
            valid_hidden.backward(grad_hidden)
        del grad_hidden, valid_hidden, valid_targets
        return raw_loss_sum / total_valid

    def _train_lora(
        self,
        spec: TrainingSpec,
        train_samples: List[InstructionSample],
        output_model_dir: Path,
    ) -> TrainingResult:
        """执行极低内存 Hugging Face + PEFT LoRA 微调并保存 Adapter 权重。"""
        from peft import LoraConfig, TaskType, get_peft_model

        tracker = MemoryTracker()
        tracker.mark("train_start")

        # 1. 加载大权重前先执行硬件内存预算预检
        check_training_memory_budget(
            model_source=spec.base_model,
            mode=TrainingMode.FINETUNE_LORA.value,
            device=self.device,
        )
        est = estimate_hf_model_memory_mb(spec.base_model, target_dtype_bytes=2, device=self.device)
        load_dtype = choose_low_mem_dtype(self.device, estimated_params=int(est.get("estimated_params") or 0))
        dtype_name = str(load_dtype).replace("torch.", "")

        base_ref_dir = output_model_dir / "base_model_ref"
        adapter_dir = output_model_dir / "lora_adapter"
        adapter_dir.mkdir(parents=True, exist_ok=True)

        base_model, tokenizer, source = self._load_hf_base_model(spec.base_model, base_ref_dir, load_dtype)
        tracker.mark("base_model_loaded")

        total_base_params = sum(p.numel() for p in base_model.parameters())
        is_large_model = total_base_params >= 20_000_000
        vocab_size = int(getattr(base_model.config, "vocab_size", 0) or 0)

        # 大模型强制关闭 KV cache 并开启激活检查点，大幅削减 24 层中间激活峰值
        if hasattr(base_model, "config") and hasattr(base_model.config, "use_cache"):
            base_model.config.use_cache = False
        if is_large_model:
            _enable_low_mem_checkpointing(base_model)

        target_modules = self._infer_lora_target_modules(base_model)
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=target_modules,
            fan_in_fan_out="c_attn" in target_modules,
        )
        peft_model = get_peft_model(base_model, lora_config)
        if self.device != "cpu":
            peft_model.to(self.device)
        tracker.mark("lora_injected")

        trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in peft_model.parameters())

        eos_tok = tokenizer.eos_token or ""
        max_pos = getattr(peft_model.config, "n_positions", None) or getattr(
            peft_model.config, "max_position_embeddings", spec.max_seq_len
        )
        # 大模型 CPU 极低内存模式下限制单条上限，保证激活稳定压在 2GB 红线内
        seq_cap = 160 if (is_large_model and self.device == "cpu") else spec.max_seq_len
        effective_max_len = min(spec.max_seq_len, seq_cap, int(max_pos))

        encoded: List[Tuple[List[int], int]] = []
        for s in train_samples:
            prompt_text = format_prompt(s)
            full_text = format_training_text(s, eos_token=eos_tok)
            prompt_ids = tokenizer.encode(prompt_text, truncation=True, max_length=effective_max_len)
            ids = tokenizer.encode(full_text, truncation=True, max_length=effective_max_len)
            if len(ids) >= 2:
                encoded.append((ids, len(prompt_ids)))

        dataset = _DynamicTokenizedDataset(encoded, max_len=effective_max_len)
        # 大模型采用 micro_batch_size=1 + 梯度累积，数学等价但激活与 logits 峰值直降 75%
        micro_batch = 1 if is_large_model else min(spec.batch_size, max(1, len(dataset)))
        grad_accum = max(1, math.ceil(spec.batch_size / micro_batch)) if is_large_model else 1

        loader = DataLoader(
            dataset,
            batch_size=micro_batch,
            shuffle=True,
            collate_fn=_make_dynamic_collate(pad_id=tokenizer.pad_token_id),
        )

        # 大词表模型启用分块 LM-Head CrossEntropy（将 151,936 词表 logits 峰值从 ~1.5GB 压至 <50MB）
        backbone, lm_head = _extract_backbone_and_lm_head(peft_model) if vocab_size >= 65536 else (None, None)
        use_chunked_loss = backbone is not None and lm_head is not None

        optimizer = torch.optim.AdamW(
            [p for p in peft_model.parameters() if p.requires_grad],
            lr=spec.learning_rate,
            weight_decay=0.01,
        )

        peft_model.train()
        loss_curve: List[LossPoint] = []
        global_step = 0
        total_batches = len(loader)

        for epoch in range(1, spec.epochs + 1):
            optimizer.zero_grad(set_to_none=True)
            accum_losses: List[float] = []
            pending_in_window = 0

            for batch_idx, (input_ids, labels) in enumerate(loader, start=1):
                # 计算本累积窗口的实际样本步数（兼容末尾不足 grad_accum 的余数窗口）
                if pending_in_window == 0:
                    remaining = total_batches - batch_idx + 1
                    window_size = min(grad_accum, remaining)

                input_ids = input_ids.to(self.device)
                labels = labels.to(self.device)
                attention_mask = (input_ids != tokenizer.pad_token_id).long()

                step_loss_val: Optional[float] = None
                if use_chunked_loss and backbone is not None and lm_head is not None:
                    step_loss_val = self._chunked_lm_backward(
                        backbone=backbone,
                        lm_head=lm_head,
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                        loss_scale=float(window_size),
                        chunk_size=32,
                    )
                else:
                    outputs = peft_model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                        use_cache=False,
                    )
                    loss = outputs.loss
                    step_loss_val = float(loss.item())
                    (loss / float(window_size)).backward()
                    del outputs, loss

                del input_ids, labels, attention_mask
                if step_loss_val is not None and math.isfinite(step_loss_val):
                    accum_losses.append(step_loss_val)

                pending_in_window += 1
                if pending_in_window >= window_size:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in peft_model.parameters() if p.requires_grad], 1.0
                    )
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                    global_step += 1
                    mean_loss = sum(accum_losses) / max(1, len(accum_losses))
                    loss_curve.append(
                        LossPoint(epoch=epoch, step=global_step, loss=round(float(mean_loss), 4))
                    )
                    if global_step == 1:
                        tracker.mark("first_opt_step_done")

                    accum_losses.clear()
                    pending_in_window = 0

        tracker.mark("train_loop_done")

        # 释放优化器状态（AdamW m/v 缓冲），只保留模型与产物
        del optimizer
        release_memory()

        peft_model.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)
        meta = {
            "mode": TrainingMode.FINETUNE_LORA.value,
            "base_model": spec.base_model,
            "base_model_source": source,
            "dtype": dtype_name,
            "target_modules": target_modules,
            "trainable_params": trainable_params,
            "total_params": total_params,
            "micro_batch_size": micro_batch,
            "grad_accum_steps": grad_accum,
            "chunked_lm_loss": use_chunked_loss,
            "device": self.device,
            "memory_profile": tracker.to_dict(),
        }
        (adapter_dir / "training_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        tracker.mark("artifact_saved")

        live_model = peft_model if self.keep_model_for_eval else None
        live_tokenizer = tokenizer if self.keep_model_for_eval else None
        if not self.keep_model_for_eval:
            del peft_model, base_model
            release_memory()

        return TrainingResult(
            mode=TrainingMode.FINETUNE_LORA,
            artifact_dir=adapter_dir,
            base_reference_dir=base_ref_dir,
            loss_curve=loss_curve,
            device=self.device,
            trainable_params=trainable_params,
            total_params=total_params,
            base_model_source=source,
            dtype_name=dtype_name,
            memory_profile=tracker.to_dict(),
            live_model=live_model,
            live_tokenizer=live_tokenizer,
        )

    def _train_scratch_tiny_lm(
        self,
        spec: TrainingSpec,
        train_samples: List[InstructionSample],
        output_model_dir: Path,
    ) -> TrainingResult:
        """纯 PyTorch 从零初始化 TinyCausalTransformerLM 并完成多轮训练。"""
        tracker = MemoryTracker()
        tracker.mark("scratch_start")

        init_dir = output_model_dir / "scratch_init_ref"
        trained_dir = output_model_dir / "scratch_tiny_lm"
        init_dir.mkdir(parents=True, exist_ok=True)
        trained_dir.mkdir(parents=True, exist_ok=True)

        raw_texts = [format_training_text(s) for s in train_samples]
        tokenizer = CharTokenizer.fit(raw_texts + [spec.domain, spec.task_goal] + spec.domain_keywords)

        # 字符级模型需要更宽上下文以完整覆盖 Prompt + JSON Response + EOS，避免截断尾巴
        scratch_max_len = max(spec.max_seq_len, 384)
        model = TinyCausalTransformerLM(
            vocab_size=tokenizer.vocab_size,
            d_model=128,
            nhead=4,
            num_layers=2,
            dim_feedforward=320,
            max_seq_len=scratch_max_len,
            dropout=0.05,
        ).to(self.device)

        # 保存训练前随机初始化权重，用于自动化盲测对比
        model.save_pretrained(init_dir, tokenizer)

        total_params = sum(p.numel() for p in model.parameters())
        encoded: List[Tuple[List[int], int]] = []
        for s in train_samples:
            full_ids = tokenizer.encode(format_training_text(s), add_bos=True, add_eos=True)[:scratch_max_len]
            if len(full_ids) >= 2:
                encoded.append((full_ids, 0))

        dataset = _DynamicTokenizedDataset(encoded, max_len=scratch_max_len)
        loader = DataLoader(
            dataset,
            batch_size=min(spec.batch_size, max(1, len(dataset))),
            shuffle=True,
            collate_fn=_make_dynamic_collate(pad_id=tokenizer.pad_id),
        )

        epochs = max(spec.epochs, 36)
        optimizer = torch.optim.AdamW(model.parameters(), lr=max(spec.learning_rate, 3.5e-3), weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
        criterion = nn.CrossEntropyLoss(ignore_index=-100)

        model.train()
        loss_curve: List[LossPoint] = []
        global_step = 0

        for epoch in range(1, epochs + 1):
            for input_ids, labels in loader:
                input_ids = input_ids.to(self.device)
                labels = labels.to(self.device)

                inp = input_ids[:, :-1]
                tgt = labels[:, 1:]

                optimizer.zero_grad(set_to_none=True)
                logits = model(inp)
                loss = criterion(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                global_step += 1
                loss_curve.append(
                    LossPoint(epoch=epoch, step=global_step, loss=round(float(loss.item()), 4))
                )
            scheduler.step()

        tracker.mark("scratch_train_done")
        model.save_pretrained(trained_dir, tokenizer)
        meta = {
            "mode": TrainingMode.SCRATCH_TINY_LM.value,
            "vocab_size": tokenizer.vocab_size,
            "epochs_run": epochs,
            "trainable_params": total_params,
            "total_params": total_params,
            "device": self.device,
            "memory_profile": tracker.to_dict(),
        }
        (trained_dir / "training_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        del optimizer, scheduler
        live_model = model if self.keep_model_for_eval else None
        live_tokenizer = tokenizer if self.keep_model_for_eval else None
        if not self.keep_model_for_eval:
            del model
            release_memory()

        return TrainingResult(
            mode=TrainingMode.SCRATCH_TINY_LM,
            artifact_dir=trained_dir,
            base_reference_dir=init_dir,
            loss_curve=loss_curve,
            device=self.device,
            trainable_params=total_params,
            total_params=total_params,
            base_model_source="scratch://TinyCausalTransformerLM",
            dtype_name="float32",
            memory_profile=tracker.to_dict(),
            live_model=live_model,
            live_tokenizer=live_tokenizer,
        )
