"""双轨训练引擎：支持 finetune_lora（Hugging Face + PEFT）与 scratch_tiny_lm（纯 PyTorch 从零训练）。"""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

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


@dataclass
class TrainingResult:
    """训练引擎输出产物描述。"""

    mode: TrainingMode
    artifact_dir: Path
    base_reference_dir: Path
    loss_curve: List[LossPoint]
    device: str
    trainable_params: int
    total_params: int
    base_model_source: str


class _TokenizedTextDataset(Dataset):
    """通用自回归语言模型监督数据集。"""

    def __init__(self, encoded_samples: List[List[int]], pad_id: int, max_len: int) -> None:
        self.samples = [seq[:max_len] for seq in encoded_samples if len(seq) >= 2]
        self.pad_id = pad_id
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        seq = self.samples[idx]
        pad_len = self.max_len - len(seq)
        input_ids = seq + [self.pad_id] * pad_len
        labels = seq + [-100] * pad_len
        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


class DualModeTrainer:
    """统一的双轨训练调度器。"""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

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

    def _load_hf_base_model(self, base_model_name: str, base_cache_dir: Path):
        """加载开源 Hugging Face 基座模型；网络完全受限时自动回退为本地标准 GPT2 结构。"""
        from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2Config, GPT2LMHeadModel

        try:
            tokenizer = AutoTokenizer.from_pretrained(base_model_name)
            model = AutoModelForCausalLM.from_pretrained(base_model_name)
            source = f"huggingface://{base_model_name}"
        except Exception:
            # 尝试镜像或离线兜底构建标准 HF GPT2 架构，确保真实 LoRA 闭环不因断网失败
            os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
            try:
                tokenizer = AutoTokenizer.from_pretrained(base_model_name)
                model = AutoModelForCausalLM.from_pretrained(base_model_name)
                source = f"hf-mirror://{base_model_name}"
            except Exception:
                # 兜底：使用本地可保存的标准 GPT2Config + 简单字节级 tokenizer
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

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token or "<|endoftext|>"
            if tokenizer.eos_token is None:
                tokenizer.add_special_tokens({"eos_token": "<|endoftext|>", "pad_token": "<|endoftext|>"})
                model.resize_token_embeddings(len(tokenizer))

        base_cache_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(base_cache_dir)
        tokenizer.save_pretrained(base_cache_dir)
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
        # 兜底选择首个非 lm_head 的线性层
        fallback = [n for n in sorted(linear_names) if n != "lm_head"]
        return fallback[:2] if fallback else ["c_attn"]

    def _train_lora(
        self,
        spec: TrainingSpec,
        train_samples: List[InstructionSample],
        output_model_dir: Path,
    ) -> TrainingResult:
        """执行真实 Hugging Face + PEFT LoRA 微调并保存 Adapter 权重。"""
        from peft import LoraConfig, TaskType, get_peft_model

        base_ref_dir = output_model_dir / "base_model_ref"
        adapter_dir = output_model_dir / "lora_adapter"
        adapter_dir.mkdir(parents=True, exist_ok=True)

        base_model, tokenizer, source = self._load_hf_base_model(spec.base_model, base_ref_dir)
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
        peft_model.to(self.device)

        trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in peft_model.parameters())

        eos_tok = tokenizer.eos_token or ""
        max_pos = getattr(peft_model.config, "n_positions", None) or getattr(
            peft_model.config, "max_position_embeddings", spec.max_seq_len
        )
        effective_max_len = min(spec.max_seq_len, int(max_pos))

        encoded: List[List[int]] = []
        for s in train_samples:
            text = format_training_text(s, eos_token=eos_tok)
            ids = tokenizer.encode(text, truncation=True, max_length=effective_max_len)
            if len(ids) >= 2:
                encoded.append(ids)

        dataset = _TokenizedTextDataset(encoded, pad_id=tokenizer.pad_token_id, max_len=effective_max_len)
        loader = DataLoader(dataset, batch_size=min(spec.batch_size, max(1, len(dataset))), shuffle=True)

        optimizer = torch.optim.AdamW(
            [p for p in peft_model.parameters() if p.requires_grad],
            lr=spec.learning_rate,
            weight_decay=0.01,
        )

        peft_model.train()
        loss_curve: List[LossPoint] = []
        global_step = 0

        for epoch in range(1, spec.epochs + 1):
            for input_ids, labels in loader:
                input_ids = input_ids.to(self.device)
                labels = labels.to(self.device)
                attention_mask = (input_ids != tokenizer.pad_token_id).long()

                optimizer.zero_grad()
                outputs = peft_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs.loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
                optimizer.step()

                global_step += 1
                loss_curve.append(
                    LossPoint(epoch=epoch, step=global_step, loss=round(float(loss.item()), 4))
                )

        peft_model.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)
        meta = {
            "mode": TrainingMode.FINETUNE_LORA.value,
            "base_model": spec.base_model,
            "base_model_source": source,
            "target_modules": target_modules,
            "trainable_params": trainable_params,
            "total_params": total_params,
            "device": self.device,
        }
        (adapter_dir / "training_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        return TrainingResult(
            mode=TrainingMode.FINETUNE_LORA,
            artifact_dir=adapter_dir,
            base_reference_dir=base_ref_dir,
            loss_curve=loss_curve,
            device=self.device,
            trainable_params=trainable_params,
            total_params=total_params,
            base_model_source=source,
        )

    def _train_scratch_tiny_lm(
        self,
        spec: TrainingSpec,
        train_samples: List[InstructionSample],
        output_model_dir: Path,
    ) -> TrainingResult:
        """纯 PyTorch 从零初始化 TinyCausalTransformerLM 并完成多轮训练。"""
        init_dir = output_model_dir / "scratch_init_ref"
        trained_dir = output_model_dir / "scratch_tiny_lm"
        init_dir.mkdir(parents=True, exist_ok=True)
        trained_dir.mkdir(parents=True, exist_ok=True)

        raw_texts = [format_training_text(s) for s in train_samples]
        tokenizer = CharTokenizer.fit(raw_texts + [spec.domain, spec.task_goal] + spec.domain_keywords)

        model = TinyCausalTransformerLM(
            vocab_size=tokenizer.vocab_size,
            d_model=96,
            nhead=4,
            num_layers=2,
            dim_feedforward=256,
            max_seq_len=spec.max_seq_len,
            dropout=0.05,
        ).to(self.device)

        # 保存训练前随机初始化权重，用于自动化盲测对比
        model.save_pretrained(init_dir, tokenizer)

        total_params = sum(p.numel() for p in model.parameters())
        encoded = [
            tokenizer.encode(t, add_bos=True, add_eos=True)[: spec.max_seq_len]
            for t in raw_texts
        ]
        dataset = _TokenizedTextDataset(encoded, pad_id=tokenizer.pad_id, max_len=spec.max_seq_len)
        loader = DataLoader(dataset, batch_size=min(spec.batch_size, max(1, len(dataset))), shuffle=True)

        optimizer = torch.optim.AdamW(model.parameters(), lr=spec.learning_rate, weight_decay=0.01)
        criterion = nn.CrossEntropyLoss(ignore_index=-100)

        # 从零训练默认至少 8 轮以保证 Loss 显著收敛
        epochs = max(spec.epochs, 8)
        model.train()
        loss_curve: List[LossPoint] = []
        global_step = 0

        for epoch in range(1, epochs + 1):
            for input_ids, labels in loader:
                input_ids = input_ids.to(self.device)
                labels = labels.to(self.device)

                # 自回归语言模型：用前 t-1 预测后 t-1
                inp = input_ids[:, :-1]
                tgt = labels[:, 1:]

                optimizer.zero_grad()
                logits = model(inp)
                loss = criterion(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                global_step += 1
                loss_curve.append(
                    LossPoint(epoch=epoch, step=global_step, loss=round(float(loss.item()), 4))
                )

        model.save_pretrained(trained_dir, tokenizer)
        meta = {
            "mode": TrainingMode.SCRATCH_TINY_LM.value,
            "vocab_size": tokenizer.vocab_size,
            "epochs_run": epochs,
            "trainable_params": total_params,
            "total_params": total_params,
            "device": self.device,
        }
        (trained_dir / "training_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        return TrainingResult(
            mode=TrainingMode.SCRATCH_TINY_LM,
            artifact_dir=trained_dir,
            base_reference_dir=init_dir,
            loss_curve=loss_curve,
            device=self.device,
            trainable_params=total_params,
            total_params=total_params,
            base_model_source="scratch://TinyCausalTransformerLM",
        )
