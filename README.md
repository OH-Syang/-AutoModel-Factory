# AutoModel-Factory（对话式自主模型定制极小闭环系统）

基于 Python 3.10+ 构建的状态机驱动多 Agent 自动化模型定制平台，支持一句话自然语言需求直达“语料收集 → 指令合成与 Judge 过滤 → 8:2 防泄露划分 → 双轨训练（LoRA 微调 / 纯 PyTorch 从零训练）→ 独立验证集盲测对比 → 全链路 `manifest.json` 审计快照”。

## 目录结构

```text
.
├── core/
│   ├── state.py          # Pydantic 强类型 TrainingSpec / RunManifest 与 runs/<run_id>/ 目录管理
│   └── llm_client.py     # 可选 OpenAI 兼容 API 封装（缺省自动优雅降级为离线模式）
├── agents/
│   ├── planner.py        # Planner Agent（需求规划官）
│   ├── data_agent.py     # Data Agent（联网检索 + 本地导入 + 指令合成 + Judge 过滤 + 8:2 防泄露划分）
│   └── workflow.py       # 多 Agent 确定性状态机调度与预算重试闭环
├── engine/
│   ├── tiny_lm.py        # 纯 PyTorch 从零实现的字符级因果 Transformer 语言模型
│   ├── trainer.py        # 双轨训练引擎（finetune_lora + scratch_tiny_lm）
│   └── evaluator.py      # 独立验证集盲测对比评测器（格式/关键词/困惑度/拒答边界）
├── tests/
│   ├── test_e2e_mvp.py   # 端到端双闭环实测与单元测试套件
│   └── test_web_api.py   # Web 工作台 API 与静态页面自动化测试
├── frontend/
│   ├── index.html        # 现代可视化 Web 工作台页面
│   ├── styles.css        # 控制台界面样式
│   └── app.js            # 实时进度流、SVG Loss 曲线与交互逻辑
├── server.py             # FastAPI Web 工作台后端与静态前端托管
├── cli.py                # 终端一键闭环命令行入口
├── app.py                # Streamlit 轻量对话与训练评测看板
├── requirements.txt
└── .env.example
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 终端一键运行端到端闭环

```bash
# 开源模型 LoRA 微调路径（默认使用极轻基座 sshleifer/tiny-gpt2，无 GPU 也可秒级跑通）
python cli.py --prompt "帮我训一个懂金融量化风控术语、严格 JSON 格式输出的助手" --mode finetune_lora --samples 20 --auto-approve

# 纯 PyTorch 从零训练路径
python cli.py --prompt "从零训练一个懂云原生 SRE 运维术语的 JSON 助手" --mode scratch_tiny_lm --samples 20 --auto-approve
```

### 3. 启动 Web 交互与评测看板

#### 方式 A：现代 Web 工作台（推荐，支持实时步骤条、本地语料拖拽上传、SVG Loss 曲线与盲测对比）

```bash
python server.py
# 启动后浏览器访问：http://127.0.0.1:8000
```

#### 方式 B：Streamlit 轻量看板

```bash
python -m streamlit run app.py
```

### 4. 运行自动化端到端测试

```bash
python -m pytest tests/test_e2e_mvp.py -v -s
```

## 接入更大开源模型（3B/7B + 云端 GPU）与外部 LLM

1. **切换更大基座模型**：通过 `--base-model` 参数或环境变量 `AUTOMODEL_BASE_MODEL` 指定（如 `Qwen/Qwen2.5-0.5B-Instruct`、`Qwen/Qwen2.5-3B-Instruct`、`Qwen/Qwen2.5-7B-Instruct`）。训练引擎会自动检测 CUDA 并按模型结构自动匹配 `q_proj` / `v_proj` 等 LoRA 目标层。
2. **启用外部 LLM 规划与裁判**：复制 `.env.example` 为 `.env` 并设置 `OPENAI_API_KEY`、`OPENAI_BASE_URL`、`OPENAI_MODEL`。
3. **国内 Hugging Face 加速**：设置环境变量 `HF_ENDPOINT=https://hf-mirror.com`。
