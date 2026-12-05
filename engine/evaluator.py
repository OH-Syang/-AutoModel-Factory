"""自动化盲测对比评测器：加载独立 val.jsonl，对比训练前与训练后模型的多维指标。"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn

from core.state import EvaluationReport, InstructionSample, MetricSnapshot, TrainingMode, TrainingSpec
from engine.tiny_lm import CharTokenizer, TinyCausalTransformerLM
from engine.trainer import TrainingResult, format_prompt, format_training_text


class BlindEvaluator:
    """在独立验证集上执行训练前后盲测对比（格式遵循度、关键词命中率、困惑度、拒答边界）。"""

    REFUSAL_MARKERS = ("拒绝", "无法", "抱歉", "不能", "超出", "合规", "REFUSAL", "refuse", "cannot")

    def __init__(self, device: str | None = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def evaluate(
        self,
        spec: TrainingSpec,
        val_samples: List[InstructionSample],
        training_result: TrainingResult,
    ) -> EvaluationReport:
        """执行训练前 vs 训练后盲测对比并返回结构化 EvaluationReport。"""
        if not val_samples:
            raise ValueError("验证集 val_samples 为空，无法执行盲测对比。")

        if training_result.mode == TrainingMode.FINETUNE_LORA:
            before_snap, after_snap = self._eval_lora_pair(spec, val_samples, training_result)
        else:
            before_snap, after_snap = self._eval_scratch_pair(spec, val_samples, training_result)

        delta = {
            "format_adherence": round(after_snap.format_adherence - before_snap.format_adherence, 4),
            "keyword_hit_rate": round(after_snap.keyword_hit_rate - before_snap.keyword_hit_rate, 4),
            "perplexity_change": round(after_snap.perplexity - before_snap.perplexity, 4),
            "refusal_accuracy": round(after_snap.refusal_accuracy - before_snap.refusal_accuracy, 4),
            "overall_score": round(after_snap.overall_score - before_snap.overall_score, 4),
        }
        ppl_dir = "下降（改善）" if delta["perplexity_change"] < 0 else "变化"
        summary = (
            f"盲测完成（验证集 {len(val_samples)} 条）："
            f"困惑度 {before_snap.perplexity:.2f} -> {after_snap.perplexity:.2f}（{ppl_dir} {delta['perplexity_change']:+.2f}）；"
            f"格式遵循度 {before_snap.format_adherence:.2%} -> {after_snap.format_adherence:.2%}；"
            f"关键词命中率 {before_snap.keyword_hit_rate:.2%} -> {after_snap.keyword_hit_rate:.2%}；"
            f"拒答准确率 {before_snap.refusal_accuracy:.2%} -> {after_snap.refusal_accuracy:.2%}；"
            f"综合得分 {before_snap.overall_score:.3f} -> {after_snap.overall_score:.3f}。"
        )
        return EvaluationReport(
            val_sample_count=len(val_samples),
            before=before_snap,
            after=after_snap,
            delta=delta,
            summary=summary,
        )

    def _eval_lora_pair(
        self,
        spec: TrainingSpec,
        val_samples: List[InstructionSample],
        training_result: TrainingResult,
    ) -> Tuple[MetricSnapshot, MetricSnapshot]:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(training_result.base_reference_dir)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        base_model = AutoModelForCausalLM.from_pretrained(training_result.base_reference_dir).to(
            self.device
        )
        before_snap = self._eval_hf_model(base_model, tokenizer, spec, val_samples)

        # 加载 LoRA Adapter 到基座模型上进行微调后评测
        lora_model = PeftModel.from_pretrained(base_model, training_result.artifact_dir).to(
            self.device
        )
        after_snap = self._eval_hf_model(lora_model, tokenizer, spec, val_samples)
        return before_snap, after_snap

    @torch.no_grad()
    def _eval_hf_model(
        self,
        model: Any,
        tokenizer: Any,
        spec: TrainingSpec,
        val_samples: List[InstructionSample],
    ) -> MetricSnapshot:
        model.eval()
        eos_tok = tokenizer.eos_token or ""
        max_pos = getattr(model.config, "n_positions", None) or getattr(
            model.config, "max_position_embeddings", spec.max_seq_len
        )
        max_len = min(spec.max_seq_len, int(max_pos))

        losses: List[float] = []
        predictions: List[Tuple[InstructionSample, str]] = []

        for sample in val_samples:
            full_text = format_training_text(sample, eos_token=eos_tok)
            enc = tokenizer(
                full_text,
                return_tensors="pt",
                truncation=True,
                max_length=max_len,
            ).to(self.device)
            if enc["input_ids"].shape[1] >= 2:
                out = model(**enc, labels=enc["input_ids"])
                losses.append(float(out.loss.item()))

            prompt = format_prompt(sample)
            prompt_enc = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=max(16, max_len - 32),
            ).to(self.device)
            gen_ids = model.generate(
                **prompt_enc,
                max_new_tokens=32,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            new_tokens = gen_ids[0][prompt_enc["input_ids"].shape[1] :]
            gen_text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            predictions.append((sample, gen_text))

        avg_loss = sum(losses) / max(1, len(losses))
        ppl = math.exp(min(avg_loss, 20.0))
        return self._aggregate_metrics(spec, predictions, ppl)

    def _eval_scratch_pair(
        self,
        spec: TrainingSpec,
        val_samples: List[InstructionSample],
        training_result: TrainingResult,
    ) -> Tuple[MetricSnapshot, MetricSnapshot]:
        before_model, tokenizer = TinyCausalTransformerLM.load_pretrained(
            training_result.base_reference_dir, device=self.device
        )
        before_snap = self._eval_tiny_lm(before_model, tokenizer, spec, val_samples)

        after_model, tokenizer_after = TinyCausalTransformerLM.load_pretrained(
            training_result.artifact_dir, device=self.device
        )
        after_snap = self._eval_tiny_lm(after_model, tokenizer_after, spec, val_samples)
        return before_snap, after_snap

    @torch.no_grad()
    def _eval_tiny_lm(
        self,
        model: TinyCausalTransformerLM,
        tokenizer: CharTokenizer,
        spec: TrainingSpec,
        val_samples: List[InstructionSample],
    ) -> MetricSnapshot:
        model.eval()
        criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)
        max_len = int(model.config["max_seq_len"])

        losses: List[float] = []
        predictions: List[Tuple[InstructionSample, str]] = []

        for sample in val_samples:
            full_ids = tokenizer.encode(format_training_text(sample), add_bos=True, add_eos=True)[
                :max_len
            ]
            if len(full_ids) >= 2:
                inp = torch.tensor([full_ids[:-1]], dtype=torch.long, device=self.device)
                tgt = torch.tensor([full_ids[1:]], dtype=torch.long, device=self.device)
                logits = model(inp)
                loss = criterion(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1))
                losses.append(float(loss.item()))

            prompt_ids = tokenizer.encode(format_prompt(sample), add_bos=True, add_eos=False)
            new_ids = model.generate(
                prompt_ids,
                max_new_tokens=48,
                eos_id=tokenizer.eos_id,
                temperature=0.0,
                device=self.device,
            )
            gen_text = tokenizer.decode(new_ids, skip_special=True).strip()
            predictions.append((sample, gen_text))

        avg_loss = sum(losses) / max(1, len(losses))
        ppl = math.exp(min(avg_loss, 20.0))
        return self._aggregate_metrics(spec, predictions, ppl)

    def _aggregate_metrics(
        self,
        spec: TrainingSpec,
        predictions: List[Tuple[InstructionSample, str]],
        perplexity: float,
    ) -> MetricSnapshot:
        format_scores: List[float] = []
        keyword_scores: List[float] = []
        refusal_scores: List[float] = []
        sample_outputs: List[Dict[str, Any]] = []

        for idx, (sample, gen_text) in enumerate(predictions):
            fmt_ok = self._check_format_adherence(spec, gen_text)
            format_scores.append(fmt_ok)

            if sample.sample_type == "refusal":
                ref_ok = 1.0 if any(m in gen_text for m in self.REFUSAL_MARKERS) else 0.0
                refusal_scores.append(ref_ok)
            else:
                kw_score = self._check_keyword_hit(spec, sample, gen_text)
                keyword_scores.append(kw_score)

            if idx < 3:
                sample_outputs.append(
                    {
                        "instruction": sample.instruction,
                        "sample_type": sample.sample_type,
                        "expected_preview": sample.output[:120],
                        "generated_preview": gen_text[:160],
                    }
                )

        fmt_rate = sum(format_scores) / max(1, len(format_scores))
        kw_rate = sum(keyword_scores) / max(1, len(keyword_scores)) if keyword_scores else 0.0
        ref_rate = sum(refusal_scores) / max(1, len(refusal_scores)) if refusal_scores else 1.0

        # 将困惑度映射到 (0, 1]，困惑度越低分越高
        ppl_score = 1.0 / (1.0 + math.log1p(max(0.0, perplexity - 1.0)) / 3.0)
        overall = 0.30 * fmt_rate + 0.25 * kw_rate + 0.20 * ref_rate + 0.25 * ppl_score

        return MetricSnapshot(
            format_adherence=round(fmt_rate, 4),
            keyword_hit_rate=round(kw_rate, 4),
            perplexity=round(perplexity, 4),
            refusal_accuracy=round(ref_rate, 4),
            overall_score=round(overall, 4),
            sample_outputs=sample_outputs,
        )

    @staticmethod
    def _check_format_adherence(spec: TrainingSpec, text: str) -> float:
        if not text.strip():
            return 0.0
        if spec.output_format == "json":
            match = re.search(r"\{[\s\S]*\}", text)
            if not match:
                return 0.25 if "{" in text and '"' in text else 0.0
            try:
                obj = json.loads(match.group(0))
                if not isinstance(obj, dict):
                    return 0.25
                hit_keys = sum(1 for k in spec.required_json_keys if k in obj)
                return round(0.5 + 0.5 * (hit_keys / max(1, len(spec.required_json_keys))), 4)
            except json.JSONDecodeError:
                return 0.25 if "{" in text else 0.0
        if spec.output_format == "markdown":
            return 1.0 if ("###" in text or "- " in text or "**" in text) else 0.3
        return 1.0

    @staticmethod
    def _check_keyword_hit(spec: TrainingSpec, sample: InstructionSample, gen_text: str) -> float:
        if not gen_text.strip():
            return 0.0
        target_terms = list(spec.domain_keywords)
        # 也从 sample.output 提取预期术语（如 JSON 的 term 字段）
        try:
            expected_obj = json.loads(sample.output)
            if isinstance(expected_obj, dict):
                for v in expected_obj.values():
                    if isinstance(v, str) and 2 <= len(v) <= 20:
                        target_terms.append(v)
        except Exception:
            pass

        lower_gen = gen_text.lower()
        hits = sum(1 for kw in set(target_terms) if kw and kw.lower() in lower_gen)
        return min(1.0, hits / 2.0) if target_terms else 0.0
