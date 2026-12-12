# AutoModel-Factory（对话式自主模型定制极小闭环系统）

基于 Python 3.10+ 构建的状态机驱动多 Agent 自动化模型定制平台，支持一句话自然语言需求直达“语料收集 → 指令合成与 Judge 过滤 → 8:2 防泄露划分 → 双轨训练（LoRA 微调 / 纯 PyTorch 从零训练）→ 独立验证集盲测对比 → 全链路 `manifest.json` 审计快照”。

## 目录结构

```text
.
├── core/
│   ├── state.py          # Pydantic 强类型 TrainingSpec / RunManifest 与 runs/<run_id>/ 目录管理
│   ├── memory_guard.py   # 硬件内存预算预检、分阶段峰值采样与 2 GB 红线哨兵
│   └── llm_client.py     # 可选 OpenAI 兼容 API 封装（缺省自动优雅降级为离线模式）
├── agents/
│   ├── planner.py        # Planner Agent（需求规划官）
│   ├── data_agent.py     # Data Agent（联网检索 + 本地导入 + 指令合成 + Judge 过滤 + 8:2 防泄露划分）
│   └── workflow.py       # 多 Agent 确定性状态机调度与预算重试闭环
├── engine/
│   ├── tiny_lm.py        # 纯 PyTorch 从零实现的字符级因果 Transformer 语言模型
│   ├── trainer.py        # 双轨低内存训练引擎（BF16 + 激活检查点 + 分块 LM-Head CrossEntropy + 梯度累积）
│   ├── evaluator.py      # 独立验证集盲测对比评测器（原地复用模型 + 分块困惑度）
│   ├── inference.py      # 零主进程顶层 PyTorch 依赖的单槽按需推理与本地模型校验
│   └── worker.py         # 独立子进程训练执行器（退出即由 OS 100% 回收内存）
├── scripts/
│   └── profile_memory.py # 2 GB 运行内存红线外部客观验收脚本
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

### 4. 运行自动化端到端测试与 2 GB 内存红线验收

```bash
python -m pytest tests/test_e2e_mvp.py tests/test_web_api.py -v -s
python scripts/profile_memory.py
```

## 低内存运行与接入更大开源模型（3B/7B + GPU）

1. **2 GB 内存红线模式**：Web 主进程零 PyTorch 常驻（~89 MB），训练与盲测在独立子进程串行执行并采用 `bfloat16` + 激活检查点 + 动态 Padding + 梯度累积 + 大词表分块 CrossEntropy（0.5B 模型纯 CPU 实测 `peak_wset ≈ 1.67 GB`）。可通过环境变量 `AUTOMODEL_MAX_RAM_MB=2048` 强制锁定预算上限。
2. **切换更大基座模型**：通过 `--base-model` 参数或环境变量 `AUTOMODEL_BASE_MODEL` 指定（如 `Qwen/Qwen2.5-0.5B-Instruct`、`Qwen/Qwen2.5-3B-Instruct`、`Qwen/Qwen2.5-7B-Instruct`）。超出现有内存/显存的模型会在启动前被 `core/memory_guard.py` 自动拦截并提示降级建议。
3. **启用外部 LLM 规划与裁判**：复制 `.env.example` 为 `.env` 并设置 `OPENAI_API_KEY`、`OPENAI_BASE_URL`、`OPENAI_MODEL`。
4. **国内 Hugging Face 加速**：设置环境变量 `HF_ENDPOINT=https://hf-mirror.com`。
