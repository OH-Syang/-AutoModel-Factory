"""AutoModel-Factory Web 工作台后端 API 与静态页面端到端测试。"""

from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from server import create_app


def test_static_frontend_and_health() -> None:
    """验证首页 HTML、CSS、JS 静态资源及健康检查接口均正常返回。"""
    client = TestClient(create_app())

    resp_index = client.get("/")
    assert resp_index.status_code == 200
    assert "AutoModel-Factory" in resp_index.text

    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200

    health = client.get("/api/health")
    assert health.status_code == 200
    hdata = health.json()
    assert hdata["status"] == "ok"
    assert "memory" in hdata and "process" in hdata["memory"]
    assert "cached_models" in hdata

    rel = client.post("/api/memory/release")
    assert rel.status_code == 200
    assert "released_models" in rel.json()


def test_plan_preview_api() -> None:
    """验证需求预规划接口返回完整的 TrainingSpec。"""
    client = TestClient(create_app())
    resp = client.post(
        "/api/plan",
        json={
            "prompt": "帮我训一个懂金融量化风控术语、严格 JSON 格式输出的助手",
            "mode": "finetune_lora",
            "samples": 20,
            "allow_web_search": False,
        },
    )
    assert resp.status_code == 200
    spec = resp.json()["spec"]
    assert spec["domain"] == "金融与量化风控"
    assert spec["mode"] == "finetune_lora"
    assert spec["output_format"] == "json"
    assert len(spec["domain_keywords"]) >= 3


def test_list_runs_and_submit_e2e_run_then_cleanup() -> None:
    """验证提交异步任务（含本地语料上传）-> 轮询完成 -> 查详情/样本 -> 删除清理。"""
    client = TestClient(create_app())

    list_resp = client.get("/api/runs")
    assert list_resp.status_code == 200
    assert "runs" in list_resp.json()

    # 提交一次轻量从零训练闭环（附带本地 Markdown 语料）
    submit_resp = client.post(
        "/api/runs",
        data={
            "prompt": "从零训练一个懂人工智能大模型工程术语的 JSON 助手",
            "mode": "scratch_tiny_lm",
            "samples": "16",
            "epochs": "24",
            "allow_web_search": "false",
        },
        files=[
            (
                "files",
                (
                    "sample_notes.md",
                    "LoRA：冻结预训练权重并在旁路注入低秩矩阵的高效微调方法。\n\nRAG：检索增强生成。".encode(
                        "utf-8"
                    ),
                    "text/markdown",
                ),
            )
        ],
    )
    assert submit_resp.status_code == 200
    body = submit_resp.json()
    run_id = body["run_id"]
    assert body["uploaded_files"] == 1

    # 等待后台线程跑完闭环
    final_detail = None
    deadline = time.time() + 90
    while time.time() < deadline:
        detail_resp = client.get(f"/api/runs/{run_id}")
        assert detail_resp.status_code == 200
        detail = detail_resp.json()
        status = detail["manifest"]["status"]
        if status in ("completed", "failed") and not detail["is_running"]:
            final_detail = detail
            break
        time.sleep(0.5)

    assert final_detail is not None, "后台任务超时未结束"
    assert final_detail["manifest"]["status"] == "completed"
    assert len(final_detail["manifest"]["train_loss_curve"]) >= 8
    assert final_detail["manifest"]["eval_report"] is not None
    assert len(final_detail["artifact_files"]) >= 3

    # 抽检 train/val 样本
    samples_resp = client.get(f"/api/runs/{run_id}/samples?limit=10")
    assert samples_resp.status_code == 200
    samples_data = samples_resp.json()
    assert len(samples_data["train"]) > 0
    assert len(samples_data["val"]) > 0

    # 在线试聊（含训练前后对比）—— 严格校验无乱码且输出可读中文结构
    first_val_q = samples_data["val"][0]["instruction"]
    chat_resp = client.post(
        f"/api/runs/{run_id}/chat",
        json={
            "message": first_val_q,
            "compare": True,
            "max_new_tokens": 160,
            "temperature": 0.0,
        },
    )
    assert chat_resp.status_code == 200
    chat_data = chat_resp.json()
    assert chat_data["run_id"] == run_id
    assert chat_data["mode"] == "scratch_tiny_lm"
    assert isinstance(chat_data["after_reply"], str) and len(chat_data["after_reply"]) > 10
    assert isinstance(chat_data["before_reply"], str)
    assert "\ufffd" not in chat_data["after_reply"], "训练后回复包含乱码替换字符"
    assert "\ufffd" not in chat_data["before_reply"], "训练前回复包含乱码替换字符"
    assert '"term"' in chat_data["after_reply"] and '"definition"' in chat_data["after_reply"], (
        f"训练后回复未学到目标 JSON 结构：{chat_data['after_reply']}"
    )
    print(f"\n[STRICT CHAT SCRATCH] Q={first_val_q}\n  BEFORE={chat_data['before_reply'][:120]}\n  AFTER ={chat_data['after_reply'][:220]}")

    # 导出 ZIP 模型包并校验内容
    export_resp = client.get(f"/api/runs/{run_id}/export")
    assert export_resp.status_code == 200
    assert "application/zip" in export_resp.headers.get("content-type", "")
    with zipfile.ZipFile(io.BytesIO(export_resp.content)) as zf:
        names = set(zf.namelist())
        assert "USAGE_EXAMPLE.py" in names
        assert "manifest.json" in names
        assert "model/model.pt" in names

    # 删除本次临时测试运行目录，保持 runs/ 整洁
    del_resp = client.delete(f"/api/runs/{run_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] == run_id
    assert client.get(f"/api/runs/{run_id}").status_code == 404


def test_model_check_and_lora_chat(tmp_path: Path) -> None:
    """验证本地/在线模型路径检测与 LoRA 模式在线对话对比。"""
    client = TestClient(create_app())

    # 1. Hugging Face 在线 ID
    r_hf = client.post("/api/models/check", json={"model_source": "Qwen/Qwen2.5-0.5B-Instruct"})
    assert r_hf.status_code == 200
    assert r_hf.json()["ok"] is True
    assert r_hf.json()["kind"] == "hf_hub"

    # 2. 不支持的 .gguf 文件
    fake_gguf = tmp_path / "tiny.gguf"
    fake_gguf.write_bytes(b"gguf")
    r_gguf = client.post("/api/models/check", json={"model_source": str(fake_gguf)})
    assert r_gguf.status_code == 200
    assert r_gguf.json()["ok"] is False
    assert r_gguf.json()["kind"] == "gguf_unsupported"

    # 3. 真实本地 HF 模型目录校验 + LoRA 在线对话对比（若存在 e2e_test_a_lora）
    lora_base = Path("runs/e2e_test_a_lora/model/base_model_ref")
    if lora_base.exists():
        r_local = client.post("/api/models/check", json={"model_source": str(lora_base.resolve())})
        assert r_local.status_code == 200
        assert r_local.json()["ok"] is True
        assert r_local.json()["kind"] == "local_hf"

        r_chat = client.post(
            "/api/runs/e2e_test_a_lora/chat",
            json={
                "message": "请解释夏普比率。",
                "compare": True,
                "max_new_tokens": 48,
                "temperature": 0.2,
            },
        )
        assert r_chat.status_code == 200
        cdata = r_chat.json()
        assert cdata["mode"] == "finetune_lora"
        assert isinstance(cdata["after_reply"], str)
        assert isinstance(cdata["before_reply"], str)
        assert "\ufffd" not in cdata["after_reply"], "LoRA 训练后输出包含 UTF-8 乱码符"
        assert "\ufffd" not in cdata["before_reply"], "LoRA 训练前输出包含 UTF-8 乱码符"
        assert cdata.get("warning") and "tiny-gpt2" in cdata["warning"]
