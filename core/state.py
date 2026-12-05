"""全局状态模型、运行快照与结构化目录管理。"""

from __future__ import annotations

import json
import os
import time
import uuid
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class TrainingMode(str, Enum):
    """训练模式：开源模型 LoRA 微调 或 纯 PyTorch 从零训练轻量 LM。"""

    FINETUNE_LORA = "finetune_lora"
    SCRATCH_TINY_LM = "scratch_tiny_lm"


class WorkflowStage(str, Enum):
    """多 Agent 状态机流转阶段。"""

    INIT = "init"
    PLANNING = "planning"
    DATA_COLLECTION = "data_collection"
    DATA_SYNTHESIS = "data_synthesis"
    DATA_JUDGING = "data_judging"
    DATA_SPLITTING = "data_splitting"
    TRAINING = "training"
    EVALUATING = "evaluating"
    COMPLETED = "completed"
    FAILED = "failed"


class TrainingSpec(BaseModel):
    """需求规划官输出的结构化训练规格。"""

    task_goal: str = Field(..., description="一句话任务目标")
    domain: str = Field(default="general", description="所属专业领域")
    mode: TrainingMode = Field(
        default=TrainingMode.FINETUNE_LORA,
        description="训练模式：finetune_lora 或 scratch_tiny_lm",
    )
    target_samples: int = Field(default=20, ge=5, le=5000, description="目标有效样本数")
    max_budget_rounds: int = Field(default=3, ge=1, le=10, description="最大数据扩充/重试预算轮次")
    output_format: Literal["json", "markdown", "plain"] = Field(
        default="json", description="期望模型输出格式约束"
    )
    required_json_keys: List[str] = Field(
        default_factory=lambda: ["term", "definition", "example"],
        description="当 output_format=='json' 时要求输出的必选字段",
    )
    domain_keywords: List[str] = Field(
        default_factory=list, description="用于评测与检索的核心领域关键词"
    )
    refusal_policy: str = Field(
        default="对于超出当前领域范围或涉及违法违规/隐私泄露的请求，必须明确拒答。",
        description="拒答边界策略",
    )
    search_queries: List[str] = Field(default_factory=list, description="自动规划的检索词列表")
    base_model: str = Field(
        default="sshleifer/tiny-gpt2",
        description="finetune_lora 模式使用的 Hugging Face 基座模型名称或本地路径",
    )
    epochs: int = Field(default=3, ge=1, le=50, description="训练轮数")
    learning_rate: float = Field(default=5e-4, gt=0, description="学习率")
    batch_size: int = Field(default=4, ge=1, le=64, description="批大小")
    max_seq_len: int = Field(default=256, ge=32, le=2048, description="最大序列长度")
    local_corpus_paths: List[str] = Field(
        default_factory=list, description="可选的本地语料文件路径列表（.txt/.md）"
    )
    allow_web_search: bool = Field(default=True, description="是否允许联网检索语料")
    clarification_notes: List[str] = Field(
        default_factory=list, description="Planner 自动补全或澄清的约束说明"
    )


class CorpusSource(BaseModel):
    """原始语料出处记录。"""

    source_id: str
    source_type: Literal["web", "local", "fallback_knowledge"]
    title: str
    url_or_path: str
    char_count: int
    raw_file: str


class InstructionSample(BaseModel):
    """标准指令微调样本格式。"""

    instruction: str
    input: str = ""
    output: str
    source_ref: str = ""
    sample_type: Literal["in_domain", "refusal"] = "in_domain"
    judge_score: Optional[float] = None
    judge_reason: Optional[str] = None


class LossPoint(BaseModel):
    """训练过程中的单个 Loss 记录点。"""

    epoch: int
    step: int
    loss: float


class MetricSnapshot(BaseModel):
    """单次模型评测指标快照。"""

    format_adherence: float = Field(..., ge=0.0, le=1.0, description="格式遵循度（0~1）")
    keyword_hit_rate: float = Field(..., ge=0.0, le=1.0, description="关键词命中率（0~1）")
    perplexity: float = Field(..., gt=0.0, description="验证集困惑度（越低越好）")
    refusal_accuracy: float = Field(..., ge=0.0, le=1.0, description="拒答边界准确率（0~1）")
    overall_score: float = Field(..., ge=0.0, le=1.0, description="综合评分（0~1）")
    sample_outputs: List[Dict[str, Any]] = Field(
        default_factory=list, description="部分盲测生成样例"
    )


class EvaluationReport(BaseModel):
    """微调/训练前后的自动化盲测对比报告。"""

    val_sample_count: int
    before: MetricSnapshot
    after: MetricSnapshot
    delta: Dict[str, float] = Field(default_factory=dict)
    summary: str = ""


class StageLog(BaseModel):
    """状态机阶段流转日志。"""

    timestamp: str
    stage: WorkflowStage
    message: str
    details: Dict[str, Any] = Field(default_factory=dict)


class RunManifest(BaseModel):
    """单次运行的完整审计快照（持久化为 runs/<run_id>/manifest.json）。"""

    run_id: str
    created_at: str
    updated_at: str
    user_prompt: str
    status: WorkflowStage = WorkflowStage.INIT
    spec: Optional[TrainingSpec] = None
    search_queries: List[str] = Field(default_factory=list)
    corpus_sources: List[CorpusSource] = Field(default_factory=list)
    synthesized_count: int = 0
    filtered_valid_count: int = 0
    rejected_count: int = 0
    budget_rounds_used: int = 0
    train_count: int = 0
    val_count: int = 0
    train_loss_curve: List[LossPoint] = Field(default_factory=list)
    eval_report: Optional[EvaluationReport] = None
    model_artifact_path: Optional[str] = None
    run_dir: str = ""
    raw_corpus_dir: str = ""
    train_file_path: str = ""
    val_file_path: str = ""
    error_message: Optional[str] = None
    stage_logs: List[StageLog] = Field(default_factory=list)

    def add_log(
        self, stage: WorkflowStage, message: str, details: Optional[Dict[str, Any]] = None
    ) -> None:
        """记录一条阶段流转日志并更新时间。"""
        now = datetime.now(timezone.utc).isoformat()
        self.status = stage
        self.updated_at = now
        self.stage_logs.append(
            StageLog(timestamp=now, stage=stage, message=message, details=details or {})
        )


class RunDirectoryManager:
    """负责为每次运行创建结构化目录并持久化 manifest.json、语料与数据集。"""

    def __init__(self, base_runs_dir: str | Path = "runs", run_id: Optional[str] = None) -> None:
        self.base_runs_dir = Path(base_runs_dir)
        self.base_runs_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        short_uid = uuid.uuid4().hex[:6]
        self.run_id = run_id or f"run_{ts}_{short_uid}"
        self.run_dir = self.base_runs_dir / self.run_id
        self.raw_corpus_dir = self.run_dir / "raw_corpus"
        self.model_dir = self.run_dir / "model"
        self.manifest_path = self.run_dir / "manifest.json"
        self.train_path = self.run_dir / "train.jsonl"
        self.val_path = self.run_dir / "val.jsonl"

        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.raw_corpus_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)

    def init_manifest(self, user_prompt: str) -> RunManifest:
        """初始化 RunManifest 并立即落盘。"""
        now = datetime.now(timezone.utc).isoformat()
        manifest = RunManifest(
            run_id=self.run_id,
            created_at=now,
            updated_at=now,
            user_prompt=user_prompt,
            status=WorkflowStage.INIT,
            run_dir=str(self.run_dir.resolve()),
            raw_corpus_dir=str(self.raw_corpus_dir.resolve()),
            train_file_path=str(self.train_path.resolve()),
            val_file_path=str(self.val_path.resolve()),
        )
        manifest.add_log(WorkflowStage.INIT, "初始化运行目录与快照文件")
        self.save_manifest(manifest)
        return manifest

    def save_manifest(self, manifest: RunManifest) -> Path:
        """将 RunManifest 以原子替换方式写入 manifest.json，避免并发读取到半截文件。"""
        manifest.updated_at = datetime.now(timezone.utc).isoformat()
        payload = manifest.model_dump_json(indent=2)
        tmp_path = self.manifest_path.with_name(f".manifest_{uuid.uuid4().hex[:8]}.tmp")
        tmp_path.write_text(payload, encoding="utf-8")
        last_err: Optional[Exception] = None
        for _ in range(5):
            try:
                os.replace(tmp_path, self.manifest_path)
                return self.manifest_path
            except PermissionError as exc:
                last_err = exc
                time.sleep(0.02)
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        if last_err:
            raise last_err
        return self.manifest_path

    @staticmethod
    def load_manifest(manifest_path: str | Path) -> RunManifest:
        """从磁盘安全加载既有 RunManifest（兼容 Windows 并发替换重试）。"""
        target = Path(manifest_path)
        last_err: Optional[Exception] = None
        for _ in range(5):
            try:
                content = target.read_text(encoding="utf-8")
                if not content.strip():
                    time.sleep(0.02)
                    continue
                return RunManifest.model_validate_json(content)
            except (PermissionError, ValueError) as exc:
                last_err = exc
                time.sleep(0.02)
        if last_err:
            raise last_err
        content = target.read_text(encoding="utf-8")
        return RunManifest.model_validate_json(content)

    def save_raw_corpus(self, filename: str, content: str) -> Path:
        """保存清洗后的原始语料 Markdown 文件。"""
        safe_name = "".join(c if c.isalnum() or c in ("-", "_", ".") else "_" for c in filename)
        target = self.raw_corpus_dir / safe_name
        target.write_text(content, encoding="utf-8")
        return target

    def save_jsonl(self, path: Path, samples: List[InstructionSample]) -> Path:
        """以标准指令微调 JSONL 格式保存样本。"""
        lines = []
        for s in samples:
            record = {
                "instruction": s.instruction,
                "input": s.input,
                "output": s.output,
                "source_ref": s.source_ref,
                "sample_type": s.sample_type,
                "judge_score": s.judge_score,
            }
            lines.append(json.dumps(record, ensure_ascii=False))
        path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return path

    @staticmethod
    def load_jsonl(path: str | Path) -> List[InstructionSample]:
        """读取 JSONL 文件为 InstructionSample 列表。"""
        samples: List[InstructionSample] = []
        file_path = Path(path)
        if not file_path.exists():
            return samples
        for line in file_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            samples.append(InstructionSample.model_validate(data))
        return samples
