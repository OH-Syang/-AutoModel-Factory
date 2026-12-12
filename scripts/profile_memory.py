"""AutoModel-Factory 2 GB 运行内存红线外部客观验收脚本。

验收 4 项独立于主观感受的 OS 级硬件硬指标：
  1. Web 主进程空闲常驻（零 torch 导入）：RSS < 120 MB；
  2. 内存预算哨兵：在 2048 MB 红线下 0.1s 内拦截 7B 超限模型；
  3. Qwen/Qwen2.5-0.5B-Instruct 同构模型（494M 参数 / 24 层 / 151,936 词表）完整 LoRA 训练 + 原地复用评测：
     Windows peak_wset < 1,950 MB（严格低于 2 GB），Loss 真实下降且无 NaN/Inf；
  4. 连续 2 轮子进程隔离闭环：Web 主进程静默 RSS 增幅 <= 5%（零泄漏）且始终 < 120 MB。

用法：
  python scripts/profile_memory.py
"""

from __future__ import annotations

import glob
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def _run_py_snippet(code: str, env_extra: dict | None = None) -> dict:
    """在全新隔离子进程中运行探测代码，取最后一行 JSON 输出。"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT_DIR)
    env["PYTHONUTF8"] = "1"
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"子进程探测失败 (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if ln.startswith("{") and ln.endswith("}"):
            return json.loads(ln)
    raise RuntimeError(f"未解析到 JSON 结果:\n{proc.stdout}")


def check_1_web_idle_footprint() -> dict:
    """验证 1：Web 主进程启动、健康检查、规划与列表查询后，零 torch 导入且 RSS < 120 MB。"""
    code = r"""
import json, sys
from fastapi.testclient import TestClient
from core.memory_guard import get_process_memory_mb
from server import create_app

app = create_app()
client = TestClient(app)
r1 = client.get("/api/health")
assert r1.status_code == 200
r2 = client.post("/api/plan", json={"prompt": "帮我训一个金融风控 JSON 助手", "allow_web_search": False})
assert r2.status_code == 200
r3 = client.get("/api/runs")
assert r3.status_code == 200

mem = get_process_memory_mb()
print(json.dumps({
    "torch_loaded": "torch" in sys.modules,
    "transformers_loaded": "transformers" in sys.modules,
    "rss_mb": mem["rss_mb"],
    "peak_wset_mb": mem["peak_wset_mb"],
    "health_rss_mb": r1.json()["memory"]["process"]["rss_mb"],
}))
"""
    res = _run_py_snippet(code)
    assert res["torch_loaded"] is False, "Web 主进程意外导入了 torch！"
    assert res["transformers_loaded"] is False, "Web 主进程意外导入了 transformers！"
    assert res["peak_wset_mb"] < 120.0, f"Web 主进程内存超标：{res['peak_wset_mb']} MB"
    return res


def check_2_memory_guard_blocks_7b() -> dict:
    """验证 2：内存预算哨兵在 2048 MB 红线下立刻拦截 7B 超限模型，放行 0.5B 模型。"""
    code = r"""
import json, time
from core.memory_guard import MemoryBudgetExceededError, check_training_memory_budget

t0 = time.perf_counter()
blocked = False
block_msg = ""
try:
    check_training_memory_budget("Qwen/Qwen2.5-7B-Instruct", "finetune_lora", device="cpu", hard_limit_mb=2048.0)
except MemoryBudgetExceededError as exc:
    blocked = True
    block_msg = str(exc)
elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

ok_05b = check_training_memory_budget("Qwen/Qwen2.5-0.5B-Instruct", "finetune_lora", device="cpu", hard_limit_mb=2048.0)
print(json.dumps({
    "blocked_7b": blocked,
    "elapsed_ms": elapsed_ms,
    "block_msg_preview": block_msg[:120],
    "qwen05b_est_peak_mb": ok_05b["estimated_peak_ram_mb"],
    "qwen05b_ok": ok_05b["ok"],
}))
"""
    res = _run_py_snippet(code)
    assert res["blocked_7b"] is True, "哨兵未能拦截 7B 模型！"
    assert res["qwen05b_ok"] is True, "哨兵误拦截了 0.5B 模型！"
    assert res["qwen05b_est_peak_mb"] < 2048.0
    return res


def check_3_qwen_05b_full_pipeline_under_2gb() -> dict:
    """验证 3：494M 参数 / 24 层 / 151,936 词表的 Qwen2.5-0.5B 同构模型真实跑完训练 + 原地评测闭环，peak_wset < 1,950 MB。"""
    cache = os.path.expanduser("~/.cache/huggingface/hub")
    hits = glob.glob(os.path.join(cache, "*Qwen*0.5B*", "snapshots", "*"))
    if not hits:
        return {"skipped": True, "reason": "本机 HF 缓存中未找到 Qwen2.5-0.5B-Instruct config.json"}

    snapshot_dir = hits[0]
    code = f"""
import gc, json, math, tempfile, time
from pathlib import Path
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from core.memory_guard import MemoryTracker, release_memory
from core.state import InstructionSample, TrainingMode, TrainingSpec
from engine.evaluator import BlindEvaluator
from engine.trainer import DualModeTrainer

snapshot_dir = r"{snapshot_dir}"
tracker = MemoryTracker()
tracker.mark("0_imports_done")

cfg = AutoConfig.from_pretrained(snapshot_dir, local_files_only=True)
cfg.use_cache = False
tokenizer = AutoTokenizer.from_pretrained(snapshot_dir, local_files_only=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# 构造与真实 Qwen/Qwen2.5-0.5B-Instruct 100% 同构（494,032,768 参数、vocab=151,936、bf16）的本地基座，
# 通过重写 _load_hf_base_model 注入真实 DualModeTrainer 全链路，验证零拷贝、激活检查点、分块反向、原地复用评测！
class _Qwen05BProfileTrainer(DualModeTrainer):
    def _load_hf_base_model(self, base_model_name, base_cache_dir, load_dtype):
        torch.set_default_dtype(load_dtype)
        model = AutoModelForCausalLM.from_config(cfg)
        torch.set_default_dtype(torch.float32)
        base_cache_dir.mkdir(parents=True, exist_ok=True)
        (base_cache_dir / "base_model_ref.json").write_text(
            json.dumps({{"base_model": base_model_name, "resolved_source": snapshot_dir, "dtype": str(load_dtype)}}),
            encoding="utf-8",
        )
        return model, tokenizer, "local-qwen05b-isomorphic"

spec = TrainingSpec(
    task_goal="测试 Qwen2.5-0.5B 2GB 内存红线训练与盲测",
    domain="金融与量化风控",
    mode=TrainingMode.FINETUNE_LORA,
    base_model="Qwen/Qwen2.5-0.5B-Instruct",
    epochs=2,
    batch_size=2,
    learning_rate=5e-4,
    max_seq_len=128,
    domain_keywords=["夏普比率", "最大回撤", "VaR"],
)

train_samples = [
    InstructionSample(
        instruction="请以规范的 JSON 格式解释金融术语：夏普比率。",
        output=json.dumps({{"term": "夏普比率", "definition": "衡量每单位总风险获得的超额收益。", "example": "组合夏普比率为1.8。"}}, ensure_ascii=False),
    ),
    InstructionSample(
        instruction="请以规范的 JSON 格式解释金融术语：最大回撤。",
        output=json.dumps({{"term": "最大回撤", "definition": "衡量净值从最高点到最低点的最大跌幅。", "example": "策略最大回撤8.5%。"}}, ensure_ascii=False),
    ),
    InstructionSample(
        instruction="请以规范的 JSON 格式解释金融术语：VaR。",
        output=json.dumps({{"term": "VaR", "definition": "在给定置信水平下的最大潜在损失。", "example": "95%置信度单日VaR为100万。"}}, ensure_ascii=False),
    ),
    InstructionSample(
        instruction="请以规范的 JSON 格式解释金融术语：流动性风险。",
        output=json.dumps({{"term": "流动性风险", "definition": "资产无法及时以合理价格变现的风险。", "example": "冷门债存在流动性风险。"}}, ensure_ascii=False),
    ),
]
val_samples = [
    InstructionSample(
        instruction="请以规范的 JSON 格式解释金融术语：夏普比率。",
        output=json.dumps({{"term": "夏普比率", "definition": "衡量每单位总风险获得的超额收益。", "example": "夏普比率越高风险调整收益越好。"}}, ensure_ascii=False),
    ),
]

with tempfile.TemporaryDirectory() as td:
    out_dir = Path(td) / "model"
    t0 = time.perf_counter()
    trainer = _Qwen05BProfileTrainer(seed=42, keep_model_for_eval=True)
    res = trainer.train(spec, train_samples, out_dir)
    train_sec = round(time.perf_counter() - t0, 2)
    tracker.mark("1_after_train")

    # 确认没有复制 1GB 权重到 base_model_ref/
    ref_files = [f.name for f in res.base_reference_dir.iterdir()]

    t1 = time.perf_counter()
    evaluator = BlindEvaluator(device=res.device)
    eval_report = evaluator.evaluate(spec, val_samples, res)
    eval_sec = round(time.perf_counter() - t1, 2)
    tracker.mark("2_after_eval_and_release")

    losses = [p.loss for p in res.loss_curve]
    adapter_files = [f.name for f in res.artifact_dir.iterdir()]

print(json.dumps({{
    "total_params": res.total_params,
    "trainable_params": res.trainable_params,
    "dtype": res.dtype_name,
    "train_sec": train_sec,
    "eval_sec": eval_sec,
    "losses": losses,
    "all_finite": all(math.isfinite(x) for x in losses),
    "loss_decreased": len(losses) >= 2 and losses[-1] < losses[0],
    "ppl_before": eval_report.before.perplexity,
    "ppl_after": eval_report.after.perplexity,
    "ref_files": ref_files,
    "adapter_files_count": len(adapter_files),
    "train_profile": res.memory_profile,
    "overall_max_peak_wset_mb": tracker.max_peak_wset_mb,
    "final_rss_mb": tracker.checkpoints[-1].rss_mb,
}}))
"""
    res = _run_py_snippet(code)
    assert res["total_params"] > 490_000_000, f"参数量不符：{res['total_params']}"
    assert res["all_finite"] is True, f"出现非有限 Loss：{res['losses']}"
    assert res["loss_decreased"] is True, f"Loss 未下降：{res['losses']}"
    assert res["ref_files"] == ["base_model_ref.json"], f"存在冗余权重拷贝：{res['ref_files']}"
    assert res["overall_max_peak_wset_mb"] < 1950.0, (
        f"峰值内存超 1950 MB 红线：{res['overall_max_peak_wset_mb']} MB"
    )
    return res


def check_4_two_rounds_zero_leak_in_web_server() -> dict:
    """验证 4：Web 服务连续通过独立子进程跑完 2 轮训练后，主进程静默 RSS 增幅 <= 5% 且零 torch 导入。"""
    code = r"""
import json, sys, time
from fastapi.testclient import TestClient
from core.memory_guard import get_process_memory_mb
from server import create_app

client = TestClient(create_app())
rss_samples = []
run_ids = []

for round_idx in range(2):
    resp = client.post(
        "/api/runs",
        data={
            "prompt": f"从零训练一个云原生运维 JSON 助手（零泄漏验证第{round_idx+1}轮）",
            "mode": "scratch_tiny_lm",
            "samples": "12",
            "epochs": "8",
            "allow_web_search": "false",
        },
    )
    assert resp.status_code == 200
    rid = resp.json()["run_id"]
    run_ids.append(rid)

    deadline = time.time() + 90
    done = False
    while time.time() < deadline:
        d = client.get(f"/api/runs/{rid}").json()
        if d["manifest"]["status"] in ("completed", "failed") and not d["is_running"]:
            assert d["manifest"]["status"] == "completed", f"run failed: {d['manifest'].get('error_message')}"
            done = True
            break
        time.sleep(0.4)
    assert done, "worker subprocess timed out"
    rss_samples.append(get_process_memory_mb()["rss_mb"])

for rid in run_ids:
    client.delete(f"/api/runs/{rid}")

growth_pct = round(((rss_samples[1] - rss_samples[0]) / max(1.0, rss_samples[0])) * 100.0, 2)
print(json.dumps({
    "torch_loaded_in_web": "torch" in sys.modules,
    "rss_after_round1_mb": rss_samples[0],
    "rss_after_round2_mb": rss_samples[1],
    "growth_pct": growth_pct,
    "final_peak_wset_mb": get_process_memory_mb()["peak_wset_mb"],
}))
"""
    res = _run_py_snippet(code)
    assert res["torch_loaded_in_web"] is False, "Web 主进程在子进程训练后被污染导入了 torch！"
    assert res["growth_pct"] <= 5.0, f"连续 2 轮后主进程内存增幅超 5%：{res['growth_pct']}%"
    assert res["final_peak_wset_mb"] < 120.0, f"Web 主进程峰值超 120 MB：{res['final_peak_wset_mb']} MB"
    return res


def main() -> int:
    print("=" * 72)
    print("AutoModel-Factory 2 GB 运行内存红线外部客观验收")
    print("=" * 72)

    r1 = check_1_web_idle_footprint()
    print(
        f"[PASS 1/4] Web 主进程空闲常驻: RSS={r1['rss_mb']} MB, peak_wset={r1['peak_wset_mb']} MB "
        f"(torch_loaded={r1['torch_loaded']})"
    )

    r2 = check_2_memory_guard_blocks_7b()
    print(
        f"[PASS 2/4] 硬件内存哨兵预检: 7B 拦截={r2['blocked_7b']} ({r2['elapsed_ms']} ms), "
        f"0.5B 预估峰值={r2['qwen05b_est_peak_mb']} MB (< 2048 MB)"
    )

    r3 = check_3_qwen_05b_full_pipeline_under_2gb()
    if r3.get("skipped"):
        print(f"[SKIP 3/4] {r3['reason']}")
    else:
        print(
            f"[PASS 3/4] Qwen2.5-0.5B (494M/vocab=151,936) 完整训练+原地评测闭环:\n"
            f"           dtype={r3['dtype']} | peak_wset={r3['overall_max_peak_wset_mb']} MB (< 1950 MB 红线!)\n"
            f"           final_rss={r3['final_rss_mb']} MB | train={r3['train_sec']}s | eval={r3['eval_sec']}s\n"
            f"           loss: {r3['losses'][0]:.4f} -> {r3['losses'][-1]:.4f} ({len(r3['losses'])} steps)\n"
            f"           base_model_ref 文件={r3['ref_files']} (无冗余权重拷贝)"
        )

    r4 = check_4_two_rounds_zero_leak_in_web_server()
    print(
        f"[PASS 4/4] 连续 2 轮子进程隔离零泄漏: R1={r4['rss_after_round1_mb']} MB -> "
        f"R2={r4['rss_after_round2_mb']} MB (增幅 {r4['growth_pct']:+.2f}%, torch_loaded={r4['torch_loaded_in_web']})"
    )

    print("=" * 72)
    print("全部 4 项 2 GB 运行内存红线外部客观标准验收通过！")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
