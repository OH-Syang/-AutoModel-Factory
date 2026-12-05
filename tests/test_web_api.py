"""AutoModel-Factory Web 工作台后端 API 与静态页面端到端测试。"""

from __future__ import annotations

import time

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
    assert health.json()["status"] == "ok"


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
            "samples": "12",
            "epochs": "8",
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

    # 删除本次临时测试运行目录，保持 runs/ 整洁
    del_resp = client.delete(f"/api/runs/{run_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] == run_id
    assert client.get(f"/api/runs/{run_id}").status_code == 404
