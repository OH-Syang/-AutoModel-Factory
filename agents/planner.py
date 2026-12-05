"""Planner Agent（需求规划官）：将自然语言需求转化为强类型 TrainingSpec。"""

from __future__ import annotations

import os
import re
from typing import List, Optional

from core.llm_client import OptionalLLMClient
from core.state import TrainingMode, TrainingSpec


class PlannerAgent:
    """负责解析用户一句话需求，自动补全缺失约束并生成 TrainingSpec。"""

    DOMAIN_PRESETS = {
        "金融": {
            "domain": "金融与量化风控",
            "keywords": ["夏普比率", "最大回撤", "VaR", "流动性风险", "量化对冲", "资产配置"],
            "queries": ["金融风险管理核心术语解释", "量化投资常用指标定义与案例"],
        },
        "医疗": {
            "domain": "临床医学与健康科普",
            "keywords": ["循证医学", "不良反应", "适应症", "禁忌症", "临床路径", "生物标志物"],
            "queries": ["临床医学常见术语标准定义", "药品适应症与禁忌症规范说明"],
        },
        "法律": {
            "domain": "民商法与合规审查",
            "keywords": ["不可抗力", "违约责任", "缔约过失", "善意取得", "举证责任", "诉讼时效"],
            "queries": ["民商法核心法律术语解释", "合同审查常见风险条款说明"],
        },
        "运维": {
            "domain": "云原生与 SRE 运维",
            "keywords": ["Kubernetes", "熔断降级", "可观测性", "灰度发布", "SLA", "容器编排"],
            "queries": ["云原生 SRE 运维核心术语", "Kubernetes 故障排查与高可用实践"],
        },
        "AI": {
            "domain": "人工智能与大模型工程",
            "keywords": ["LoRA", "Transformer", "RAG", "Token", "困惑度", "指令微调"],
            "queries": ["大语言模型微调与 LoRA 核心概念", "Transformer 与 RAG 技术术语解释"],
        },
    }

    def __init__(self, llm_client: Optional[OptionalLLMClient] = None) -> None:
        self.llm_client = llm_client or OptionalLLMClient()

    def plan(
        self,
        user_prompt: str,
        mode_override: Optional[TrainingMode] = None,
        target_samples_override: Optional[int] = None,
        base_model_override: Optional[str] = None,
        local_corpus_paths: Optional[List[str]] = None,
        allow_web_search: bool = True,
        epochs_override: Optional[int] = None,
    ) -> TrainingSpec:
        """根据自然语言需求输出完整的 TrainingSpec。"""
        notes: List[str] = []

        # 优先尝试外部 LLM 结构化规划
        llm_data = None
        if self.llm_client.is_available:
            system_prompt = (
                "你是 AutoModel-Factory 的需求规划官。请根据用户需求输出 JSON，"
                "包含字段: domain(str), output_format('json'|'markdown'|'plain'), "
                "required_json_keys(list[str]), domain_keywords(list[str]), "
                "search_queries(list[str]), refusal_policy(str), mode('finetune_lora'|'scratch_tiny_lm')。"
            )
            llm_data = self.llm_client.chat_json(system_prompt, user_prompt)
            if llm_data:
                notes.append(f"已使用外部 LLM ({self.llm_client.model}) 完成需求拆解与约束补全。")

        heuristic = self._heuristic_plan(user_prompt)

        # 合并 LLM 结果与启发式兜底
        domain = str((llm_data or {}).get("domain") or heuristic["domain"])
        output_format = str((llm_data or {}).get("output_format") or heuristic["output_format"])
        if output_format not in ("json", "markdown", "plain"):
            output_format = "json"

        required_json_keys = (llm_data or {}).get("required_json_keys") or heuristic[
            "required_json_keys"
        ]
        if not isinstance(required_json_keys, list) or not required_json_keys:
            required_json_keys = ["term", "definition", "example"]

        domain_keywords = (llm_data or {}).get("domain_keywords") or heuristic["domain_keywords"]
        if not isinstance(domain_keywords, list) or not domain_keywords:
            domain_keywords = heuristic["domain_keywords"]

        search_queries = (llm_data or {}).get("search_queries") or heuristic["search_queries"]
        if not isinstance(search_queries, list) or not search_queries:
            search_queries = heuristic["search_queries"]

        refusal_policy = str((llm_data or {}).get("refusal_policy") or heuristic["refusal_policy"])

        inferred_mode = heuristic["mode"]
        if llm_data and llm_data.get("mode") in (
            TrainingMode.FINETUNE_LORA.value,
            TrainingMode.SCRATCH_TINY_LM.value,
        ):
            inferred_mode = TrainingMode(llm_data["mode"])
        final_mode = mode_override or inferred_mode

        target_samples = target_samples_override or heuristic["target_samples"]
        default_base_model = os.getenv("AUTOMODEL_BASE_MODEL", "sshleifer/tiny-gpt2")
        base_model = base_model_override or default_base_model

        if not self.llm_client.is_available:
            notes.append("未检测到外部 OPENAI_API_KEY，已自动启用离线启发式需求规划器。")
        if output_format == "json":
            notes.append(f"已自动锁定 JSON 结构化输出字段：{', '.join(required_json_keys)}。")
        notes.append(
            f"训练模式设为 {final_mode.value}，目标有效样本 {target_samples} 条，最大预算轮次 3。"
        )

        epochs = epochs_override or (4 if final_mode == TrainingMode.SCRATCH_TINY_LM else 3)

        return TrainingSpec(
            task_goal=user_prompt.strip(),
            domain=domain,
            mode=final_mode,
            target_samples=target_samples,
            max_budget_rounds=3,
            output_format=output_format,  # type: ignore[arg-type]
            required_json_keys=[str(k) for k in required_json_keys],
            domain_keywords=[str(k) for k in domain_keywords],
            refusal_policy=refusal_policy,
            search_queries=[str(q) for q in search_queries],
            base_model=base_model,
            epochs=epochs,
            learning_rate=3e-3 if final_mode == TrainingMode.SCRATCH_TINY_LM else 5e-4,
            batch_size=4,
            max_seq_len=192,
            local_corpus_paths=local_corpus_paths or [],
            allow_web_search=allow_web_search,
            clarification_notes=notes,
        )

    def _heuristic_plan(self, user_prompt: str) -> dict:
        """离线确定性规则解析用户自然语言需求。"""
        text = user_prompt.strip()
        lower = text.lower()

        # 推断训练模式
        if any(k in lower for k in ["从零", "从0", "scratch", "tiny_lm", "从头训练"]):
            mode = TrainingMode.SCRATCH_TINY_LM
        else:
            mode = TrainingMode.FINETUNE_LORA

        # 推断输出格式
        if any(k in lower for k in ["json", "结构化", "固定格式", "字段"]):
            output_format = "json"
        elif "markdown" in lower or "表格" in lower:
            output_format = "markdown"
        else:
            output_format = "json"

        # 提取可能提到的样本数量
        sample_match = re.search(r"(\d+)\s*(?:条|个|份)?\s*(?:样本|数据|语料)", text)
        target_samples = int(sample_match.group(1)) if sample_match else 20
        target_samples = max(10, min(target_samples, 500))

        # 匹配预设领域
        matched_preset = None
        for trigger, preset in self.DOMAIN_PRESETS.items():
            if trigger.lower() in lower:
                matched_preset = preset
                break

        if matched_preset is None:
            if any(k in lower for k in ["量化", "股票", "风控", "投资", "财经"]):
                matched_preset = self.DOMAIN_PRESETS["金融"]
            elif any(k in lower for k in ["医学", "病", "药", "临床", "健康"]):
                matched_preset = self.DOMAIN_PRESETS["医疗"]
            elif any(k in lower for k in ["合同", "法务", "合规", "条款"]):
                matched_preset = self.DOMAIN_PRESETS["法律"]
            elif any(k in lower for k in ["k8s", "docker", "sre", "服务器", "devops", "云原生"]):
                matched_preset = self.DOMAIN_PRESETS["运维"]
            else:
                matched_preset = self.DOMAIN_PRESETS["AI"]

        return {
            "domain": matched_preset["domain"],
            "output_format": output_format,
            "required_json_keys": ["term", "definition", "example"],
            "domain_keywords": list(matched_preset["keywords"]),
            "search_queries": list(matched_preset["queries"]),
            "refusal_policy": (
                f"仅回答与「{matched_preset['domain']}」相关的专业问题；"
                "对于越界请求、隐私窃取或违法违规内容，输出标准拒答说明。"
            ),
            "mode": mode,
            "target_samples": target_samples,
        }
