"""多 Agent 确定性状态机调度器：串联 Planner -> Data(收集/合成/Judge 重试闭环/划分) -> Trainer -> Evaluator。"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Optional

from agents.data_agent import DataAgent
from agents.planner import PlannerAgent
from core.llm_client import OptionalLLMClient
from core.memory_guard import check_training_memory_budget, release_memory
from core.state import (
    InstructionSample,
    RunDirectoryManager,
    RunManifest,
    TrainingMode,
    TrainingSpec,
    WorkflowStage,
)


class AutoModelWorkflow:
    """带状态流转、自动重试与全程快照落盘的多 Agent 编排引擎。"""

    def __init__(
        self,
        runs_dir: str | Path = "runs",
        llm_client: Optional[OptionalLLMClient] = None,
        progress_callback: Optional[Callable[[WorkflowStage, str], None]] = None,
    ) -> None:
        self.runs_dir = Path(runs_dir)
        self.llm_client = llm_client or OptionalLLMClient()
        self.progress_callback = progress_callback

    def _emit(self, manifest: RunManifest, manager: RunDirectoryManager, stage: WorkflowStage, msg: str, details=None) -> None:
        manifest.add_log(stage, msg, details=details)
        manager.save_manifest(manifest)
        if self.progress_callback:
            self.progress_callback(stage, msg)

    def run(
        self,
        user_prompt: str,
        mode_override: Optional[TrainingMode] = None,
        target_samples: Optional[int] = None,
        base_model: Optional[str] = None,
        local_corpus_paths: Optional[List[str]] = None,
        allow_web_search: bool = True,
        epochs: Optional[int] = None,
        run_id: Optional[str] = None,
    ) -> RunManifest:
        """执行完整端到端模型定制闭环，返回最终 RunManifest。"""
        manager = RunDirectoryManager(base_runs_dir=self.runs_dir, run_id=run_id)
        manifest = manager.init_manifest(user_prompt=user_prompt)

        try:
            # 1. Planner Agent：解析需求 -> TrainingSpec
            planner = PlannerAgent(llm_client=self.llm_client)
            spec: TrainingSpec = planner.plan(
                user_prompt=user_prompt,
                mode_override=mode_override,
                target_samples_override=target_samples,
                base_model_override=base_model,
                local_corpus_paths=local_corpus_paths,
                allow_web_search=allow_web_search,
                epochs_override=epochs,
            )
            manifest.spec = spec
            manifest.search_queries = list(spec.search_queries)
            self._emit(
                manifest,
                manager,
                WorkflowStage.PLANNING,
                f"需求规划完成：领域={spec.domain}，模式={spec.mode.value}，目标样本={spec.target_samples}",
                details={"clarification_notes": spec.clarification_notes},
            )

            # 1.5 前置硬件内存预算哨兵：在消耗时间联网收集语料与加载权重前即拦截明显超限的模型
            if spec.mode == TrainingMode.FINETUNE_LORA:
                import torch

                target_device = "cuda" if torch.cuda.is_available() else "cpu"
                budget_info = check_training_memory_budget(
                    model_source=spec.base_model,
                    mode=spec.mode.value,
                    device=target_device,
                )
                self._emit(
                    manifest,
                    manager,
                    WorkflowStage.PLANNING,
                    budget_info["message"],
                    details={"memory_budget": budget_info},
                )

            # 2. Data Agent + Judge 自动重试闭环
            data_agent = DataAgent(run_manager=manager, llm_client=self.llm_client)
            valid_samples: List[InstructionSample] = []
            seen_hashes: set = set()
            total_synthesized = 0
            total_rejected = 0

            for round_idx in range(1, spec.max_budget_rounds + 1):
                manifest.budget_rounds_used = round_idx
                self._emit(
                    manifest,
                    manager,
                    WorkflowStage.DATA_COLLECTION,
                    f"第 {round_idx}/{spec.max_budget_rounds} 轮语料收集启动",
                )
                sources, knowledge_items = data_agent.collect_corpus(spec, round_idx=round_idx)
                manifest.corpus_sources.extend(sources)

                remaining = max(0, spec.target_samples - len(valid_samples))
                self._emit(
                    manifest,
                    manager,
                    WorkflowStage.DATA_SYNTHESIS,
                    f"第 {round_idx} 轮语料合成：目标补充 {remaining} 条样本",
                    details={"sources_added": len(sources), "knowledge_items": len(knowledge_items)},
                )
                candidates = data_agent.synthesize_samples(
                    spec=spec,
                    knowledge_items=knowledge_items,
                    needed_count=max(remaining, 4),
                    round_idx=round_idx,
                )
                total_synthesized += len(candidates)

                passed, rejected = data_agent.judge_and_filter(
                    spec=spec,
                    candidates=candidates,
                    existing_hashes=seen_hashes,
                )
                for s in passed:
                    seen_hashes.add(data_agent._sample_fingerprint(s))
                valid_samples.extend(passed)
                total_rejected += len(rejected)

                manifest.synthesized_count = total_synthesized
                manifest.filtered_valid_count = len(valid_samples)
                manifest.rejected_count = total_rejected

                self._emit(
                    manifest,
                    manager,
                    WorkflowStage.DATA_JUDGING,
                    f"第 {round_idx} 轮 Judge 过滤完成：本轮通过 {len(passed)} 条、剔除 {len(rejected)} 条，累计有效 {len(valid_samples)}/{spec.target_samples}",
                )

                if len(valid_samples) >= spec.target_samples:
                    valid_samples = valid_samples[: spec.target_samples]
                    manifest.filtered_valid_count = len(valid_samples)
                    break

            if len(valid_samples) < 5:
                raise RuntimeError(f"有效样本数不足（仅 {len(valid_samples)} 条），无法进入训练阶段。")

            # 3. 严格 8:2 划分 train.jsonl 与 val.jsonl
            train_samples, val_samples = data_agent.split_train_val(valid_samples, val_ratio=0.2)
            manager.save_jsonl(manager.train_path, train_samples)
            manager.save_jsonl(manager.val_path, val_samples)
            manifest.train_count = len(train_samples)
            manifest.val_count = len(val_samples)
            self._emit(
                manifest,
                manager,
                WorkflowStage.DATA_SPLITTING,
                f"数据集划分完成（严格防泄露）：train={len(train_samples)} 条，val={len(val_samples)} 条",
            )

            # 4. Trainer Agent：执行双轨极低内存训练（按需延迟导入 PyTorch/Transformers）
            self._emit(
                manifest,
                manager,
                WorkflowStage.TRAINING,
                f"启动双模训练引擎（模式：{spec.mode.value}，基座：{spec.base_model}）",
            )
            from engine.evaluator import BlindEvaluator
            from engine.trainer import DualModeTrainer

            trainer = DualModeTrainer(keep_model_for_eval=True)
            training_result = trainer.train(
                spec=spec,
                train_samples=train_samples,
                output_model_dir=manager.model_dir,
            )
            try:
                manifest.train_loss_curve = training_result.loss_curve
                manifest.model_artifact_path = str(training_result.artifact_dir.resolve())
                first_loss = training_result.loss_curve[0].loss if training_result.loss_curve else 0.0
                last_loss = training_result.loss_curve[-1].loss if training_result.loss_curve else 0.0
                peak_mb = training_result.memory_profile.get("max_peak_wset_mb", 0.0)
                peak_hint = f"，峰值内存：{peak_mb:.0f} MB" if peak_mb else ""
                self._emit(
                    manifest,
                    manager,
                    WorkflowStage.TRAINING,
                    f"训练完成（设备：{training_result.device}，精度：{training_result.dtype_name}，"
                    f"可训练参数：{training_result.trainable_params:,}/{training_result.total_params:,}，"
                    f"Loss：{first_loss:.4f} -> {last_loss:.4f}{peak_hint}）",
                    details={
                        "base_model_source": training_result.base_model_source,
                        "artifact_path": manifest.model_artifact_path,
                        "dtype": training_result.dtype_name,
                        "memory_profile": training_result.memory_profile,
                    },
                )

                # 5. Evaluator Agent：原地复用内存模型执行独立验证集盲测对比
                self._emit(
                    manifest,
                    manager,
                    WorkflowStage.EVALUATING,
                    f"加载独立验证集（{len(val_samples)} 条）执行训练前后盲测对比",
                )
                evaluator = BlindEvaluator(device=training_result.device)
                eval_report = evaluator.evaluate(
                    spec=spec,
                    val_samples=val_samples,
                    training_result=training_result,
                )
            finally:
                training_result.live_model = None
                training_result.live_tokenizer = None
                release_memory()

            manifest.eval_report = eval_report
            self._emit(
                manifest,
                manager,
                WorkflowStage.COMPLETED,
                eval_report.summary,
            )
            return manifest

        except Exception as exc:
            manifest.error_message = f"{type(exc).__name__}: {exc}"
            self._emit(
                manifest,
                manager,
                WorkflowStage.FAILED,
                f"工作流执行失败：{manifest.error_message}",
            )
            raise
