(() => {
  "use strict";

  const PIPELINE_STEPS = [
    { key: "planning", label: "需求规划" },
    { key: "data_collection", label: "语料收集" },
    { key: "data_synthesis", label: "样本合成" },
    { key: "data_judging", label: "Judge 过滤" },
    { key: "data_splitting", label: "8:2 划分" },
    { key: "training", label: "双轨训练" },
    { key: "evaluating", label: "盲测对比" },
  ];

  const STAGE_ORDER = {
    init: -1,
    planning: 0,
    data_collection: 1,
    data_synthesis: 2,
    data_judging: 3,
    data_splitting: 4,
    training: 5,
    evaluating: 6,
    completed: 7,
    failed: -2,
  };

  const STAGE_LABEL = {
    init: "准备中",
    planning: "需求规划中",
    data_collection: "收集语料中",
    data_synthesis: "合成样本中",
    data_judging: "质量过滤中",
    data_splitting: "划分数据集中",
    training: "训练中",
    evaluating: "盲测评测中",
    completed: "已完成",
    failed: "失败",
  };

  const MODE_LABEL = {
    finetune_lora: "LoRA 微调",
    scratch_tiny_lm: "从零训练",
  };

  const PRESETS = {
    finance: {
      prompt: "帮我训一个懂金融量化风控术语、严格 JSON 格式输出的助手，拒绝回答越界问题",
      mode: "finetune_lora",
      samples: 20,
      baseModel: "Qwen/Qwen2.5-0.5B-Instruct",
      epochs: "3",
      webSearch: true,
    },
    sre: {
      prompt: "从零训练一个懂云原生 SRE 运维术语并按固定 JSON 格式输出的轻量模型",
      mode: "scratch_tiny_lm",
      samples: 20,
      baseModel: "Qwen/Qwen2.5-0.5B-Instruct",
      epochs: "24",
      webSearch: false,
    },
    medical: {
      prompt: "帮我微调一个懂临床医学适应症与禁忌症术语、结构化 JSON 输出的科普助手",
      mode: "finetune_lora",
      samples: 20,
      baseModel: "Qwen/Qwen2.5-0.5B-Instruct",
      epochs: "3",
      webSearch: true,
    },
    ai: {
      prompt: "从零训练一个懂人工智能大模型工程术语（LoRA/RAG/Transformer）的 JSON 助手",
      mode: "scratch_tiny_lm",
      samples: 20,
      baseModel: "Qwen/Qwen2.5-0.5B-Instruct",
      epochs: "24",
      webSearch: false,
    },
  };

  const state = {
    view: "create",
    runs: [],
    selectedRunId: null,
    selectedDetail: null,
    selectedSamples: { train: [], val: [] },
    activeSampleSplit: "train",
    sampleQuery: "",
    sampleVisibleLimit: 5,
    selectedFiles: [],
    eventSource: null,
    lastOpenedRunId: null,
    chatHistoryByRun: {},
    chatBusy: false,
  };

  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatTime(iso) {
    if (!iso) return "-";
    try {
      return new Date(iso).toLocaleString("zh-CN", { hour12: false });
    } catch {
      return iso;
    }
  }

  function formatShortTime(iso) {
    if (!iso) return "";
    try {
      return new Date(iso).toLocaleTimeString("zh-CN", { hour12: false });
    } catch {
      return "";
    }
  }

  function formatBytes(bytes) {
    if (bytes == null) return "-";
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function showToast(msg, isError = false) {
    const host = $("toastContainer");
    const el = document.createElement("div");
    el.className = `toast${isError ? " error" : ""}`;
    el.textContent = msg;
    host.appendChild(el);
    setTimeout(() => el.remove(), 3000);
  }

  async function apiFetch(url, options = {}) {
    const resp = await fetch(url, options);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      throw new Error(data.detail || `请求失败 (${resp.status})`);
    }
    return data;
  }

  function dotModifier(status, isRunning) {
    if (status === "completed") return "is-ok";
    if (status === "failed") return "is-err";
    if (isRunning || (status && status !== "init")) return "is-run";
    return "";
  }

  /* ========================================================================
     双视图切换与 Hash 路由
     ======================================================================== */
  function showCreateView(updateHash = true) {
    closeStream();
    state.view = "create";
    state.selectedRunId = null;
    $("createView").classList.remove("hidden");
    $("dashboardSection").classList.add("hidden");
    $("btnNewRunView").classList.add("is-active");
    if (updateHash && location.hash !== "#new") {
      history.replaceState(null, "", "#new");
    }
    renderRunsList();
    updateOptionsSummary();
    $("promptInput").focus();
  }

  function showDetailView() {
    state.view = "detail";
    $("createView").classList.add("hidden");
    $("dashboardSection").classList.remove("hidden");
    $("btnNewRunView").classList.remove("is-active");
  }

  /* ========================================================================
     健康状态与历史列表
     ======================================================================== */
  async function checkHealth() {
    const dot = $("healthDot");
    const text = $("healthText");
    try {
      const data = await apiFetch("/api/health");
      dot.className = "status-dot is-ok";
      text.textContent = data.active_tasks > 0 ? `${data.active_tasks} 个任务运行中` : "服务正常";
    } catch {
      dot.className = "status-dot is-err";
      text.textContent = "服务离线";
    }
  }

  async function loadRuns(initialRoute = false) {
    try {
      const data = await apiFetch("/api/runs");
      state.runs = data.runs || [];
      renderRunsList();

      if (initialRoute) {
        await applyHashRoute();
      }
    } catch (err) {
      $("runsList").innerHTML = `<div class="sidebar-empty">加载失败：${escapeHtml(err.message)}</div>`;
    }
  }

  async function applyHashRoute() {
    const h = location.hash || "";
    if (h.startsWith("#run/")) {
      const rid = decodeURIComponent(h.slice(5));
      if (state.runs.some((r) => r.run_id === rid)) {
        await selectRun(rid, false);
        return;
      }
    }
    if (h === "#new" || state.runs.length === 0) {
      showCreateView(false);
    } else {
      await selectRun(state.runs[0].run_id, false);
    }
  }

  function renderRunsList() {
    const listEl = $("runsList");
    if (!state.runs.length) {
      listEl.innerHTML = `<div class="sidebar-empty">暂无运行记录</div>`;
      return;
    }

    listEl.innerHTML = state.runs
      .map((r) => {
        const active = state.view === "detail" && r.run_id === state.selectedRunId ? "active" : "";
        const title = r.domain || r.run_id;
        const sub = MODE_LABEL[r.mode] || "定制任务";
        const rightVal =
          r.ppl_after != null
            ? r.ppl_after < 1000
              ? r.ppl_after.toFixed(1)
              : Math.round(r.ppl_after)
            : STAGE_LABEL[r.status] || "";
        return `
          <div class="run-row ${active}" data-run-id="${escapeHtml(r.run_id)}" title="${escapeHtml(r.user_prompt)}">
            <div class="run-row-left">
              <i class="status-dot ${dotModifier(r.status, r.is_running)}"></i>
              <div class="run-row-text">
                <div class="run-row-title">${escapeHtml(title)}</div>
                <div class="run-row-sub">${escapeHtml(sub)} · ${escapeHtml(r.run_id.slice(-10))}</div>
              </div>
            </div>
            <span class="run-row-metric tabular">${escapeHtml(rightVal)}</span>
          </div>
        `;
      })
      .join("");

    listEl.querySelectorAll(".run-row").forEach((el) => {
      el.addEventListener("click", () => selectRun(el.dataset.runId));
    });
  }

  /* ========================================================================
     详情页加载与实时流
     ======================================================================== */
  function closeStream() {
    if (state.eventSource) {
      state.eventSource.close();
      state.eventSource = null;
    }
  }

  async function selectRun(runId, updateHash = true) {
    closeStream();
    state.selectedRunId = runId;
    state.sampleVisibleLimit = 5;
    showDetailView();
    if (updateHash) {
      const nextHash = `#run/${encodeURIComponent(runId)}`;
      if (location.hash !== nextHash) history.pushState(null, "", nextHash);
    }
    renderRunsList();

    try {
      const detail = await apiFetch(`/api/runs/${encodeURIComponent(runId)}`);
      state.selectedDetail = detail;

      // 智能渐进式披露默认态：切换新运行记录时重置折叠状态
      if (state.lastOpenedRunId !== runId) {
        const st = detail.manifest.status;
        const isLive = detail.is_running || (st !== "completed" && st !== "failed");
        const isFailed = st === "failed";
        $("secChat").open = false;
        $("secPipeline").open = isLive || isFailed;
        $("secRawLogs").open = isLive || isFailed;
        $("secEval").open = false;
        $("secEvalSamples").open = false;
        $("secData").open = false;
        $("secArtifacts").open = false;
        state.lastOpenedRunId = runId;
      }

      renderDetail(detail);
      await loadRunSamples(runId);

      const st = detail.manifest.status;
      if (detail.is_running || (st !== "completed" && st !== "failed")) {
        openRunStream(runId);
      }
    } catch (err) {
      showToast(`读取运行记录失败：${err.message}`, true);
    }
  }

  function openRunStream(runId) {
    closeStream();
    const es = new EventSource(`/api/runs/${encodeURIComponent(runId)}/stream`);
    state.eventSource = es;

    es.onmessage = async (event) => {
      try {
        const payload = JSON.parse(event.data);
        if (payload.run_id !== state.selectedRunId) return;
        const prevFiles = state.selectedDetail ? state.selectedDetail.artifact_files : [];
        state.selectedDetail = {
          manifest: payload.manifest,
          is_running: payload.is_running,
          artifact_files: prevFiles,
        };
        renderDetail(state.selectedDetail);

        if (payload.status === "completed" || payload.status === "failed") {
          closeStream();
          await checkHealth();
          await loadRuns(false);
          const fresh = await apiFetch(`/api/runs/${encodeURIComponent(runId)}`);
          state.selectedDetail = fresh;
          renderDetail(fresh);
          await loadRunSamples(runId);
          showToast(
            payload.status === "completed" ? "训练与盲测闭环已完成" : "任务执行失败",
            payload.status === "failed"
          );
        }
      } catch {
        // 忽略单帧解析异常
      }
    };

    es.onerror = () => {
      closeStream();
      setTimeout(() => {
        if (state.selectedRunId === runId && state.view === "detail") {
          loadRuns(false);
          checkHealth();
        }
      }, 1500);
    };
  }

  async function loadRunSamples(runId) {
    try {
      const data = await apiFetch(`/api/runs/${encodeURIComponent(runId)}/samples?limit=50`);
      state.selectedSamples = data;
      renderDatasetSamples();
      renderChatSuggestions();
    } catch {
      state.selectedSamples = { train: [], val: [] };
      renderDatasetSamples();
      renderChatSuggestions();
    }
  }

  /* ========================================================================
     详情渲染（3 层渐进披露）
     ======================================================================== */
  function renderDetail(detail) {
    const m = detail.manifest;
    const spec = m.spec || {};
    const status = m.status || "init";
    const curve = m.train_loss_curve || [];
    const er = m.eval_report;

    // 第 1 层：页头与一句人话总结
    $("detailRunId").textContent = m.run_id;
    $("detailModeText").textContent = MODE_LABEL[spec.mode] || "自动模式";
    $("detailStatusDot").className = `status-dot ${dotModifier(status, detail.is_running)}`;
    $("detailStatusText").textContent = STAGE_LABEL[status] || status;
    $("detailPrompt").textContent = m.user_prompt || "-";

    $("detailSummaryLine").textContent = buildNaturalSummary(m, detail.is_running);

    const errBanner = $("detailErrorBanner");
    if (m.error_message) {
      errBanner.textContent = m.error_message;
      errBanner.classList.remove("hidden");
    } else {
      errBanner.classList.add("hidden");
    }

    // 第 1 层：3 个核心排版指标
    if (er) {
      const before = er.before.perplexity;
      const after = er.after.perplexity;
      const pct = before > 0 ? ((after - before) / before) * 100 : 0;
      $("kpiPplValue").textContent = after < 1000 ? after.toFixed(2) : Math.round(after).toString();
      const subCls = after < before ? "text-good" : "";
      $("kpiPplSub").innerHTML = `原 ${before < 1000 ? before.toFixed(2) : Math.round(before)} · <span class="${subCls}">${
        pct <= 0 ? "下降 " + Math.abs(pct).toFixed(1) + "%" : "上升 " + pct.toFixed(1) + "%"
      }</span>`;
    } else {
      $("kpiPplValue").textContent = "—";
      $("kpiPplSub").textContent = "盲测完成后生成";
    }

    if (curve.length) {
      const first = curve[0].loss;
      const last = curve[curve.length - 1].loss;
      const pct = first > 0 ? ((last - first) / first) * 100 : 0;
      $("kpiLossValue").textContent = last.toFixed(4);
      const cls = last < first ? "text-good" : "";
      $("kpiLossSub").innerHTML = `起点 ${first.toFixed(3)} · <span class="${cls}">${
        pct <= 0 ? pct.toFixed(1) + "%" : "+" + pct.toFixed(1) + "%"
      }</span>（${curve.length} 步）`;
    } else {
      $("kpiLossValue").textContent = "—";
      $("kpiLossSub").textContent = "等待训练启动";
    }

    $("kpiDataValue").textContent = m.filtered_valid_count ? `${m.filtered_valid_count} 条` : "—";
    $("kpiDataSub").textContent =
      m.train_count || m.val_count
        ? `训练 ${m.train_count} · 验证 ${m.val_count}（合成 ${m.synthesized_count}）`
        : "等待语料合成";

    // 第 1 层：极简墨黑 Loss 曲线
    renderMinimalLossChart(curve);

    // 第 2 层摘要行 + 内容渲染
    renderChatSection(m);
    renderPipelineSection(m);
    renderEvalSection(er);
    renderDataSection(m);
    renderArtifactSection(m, detail.artifact_files || []);

    $("detailMetaLine").textContent = `创建于 ${formatTime(m.created_at)} · 最近更新 ${formatTime(
      m.updated_at
    )} · 领域：${spec.domain || "未识别"}`;
  }

  function buildNaturalSummary(m, isRunning) {
    if (m.status === "failed") {
      return "本次定制流程在执行中途发生错误，已自动展开下方流程与日志供排查。";
    }
    if (isRunning || (m.status !== "completed" && m.status !== "failed")) {
      const lastLog = (m.stage_logs || []).slice(-1)[0];
      return lastLog ? `正在执行：${lastLog.message}` : "正在启动多 Agent 自动化训练流程…";
    }
    const parts = [];
    if (m.spec?.domain) parts.push(`面向「${m.spec.domain}」领域`);
    if (m.eval_report) {
      const b = m.eval_report.before.perplexity;
      const a = m.eval_report.after.perplexity;
      if (a < b) {
        parts.push(`验证集困惑度从 ${b.toFixed(2)} 降至 ${a.toFixed(2)}`);
      } else {
        parts.push(`已完成 ${m.eval_report.val_sample_count} 条独立验证集盲测`);
      }
    }
    if (m.train_loss_curve?.length >= 2) {
      const f = m.train_loss_curve[0].loss;
      const l = m.train_loss_curve[m.train_loss_curve.length - 1].loss;
      if (l < f) {
        parts.push(`训练 Loss 下降 ${(((f - l) / f) * 100).toFixed(1)}%`);
      }
    }
    parts.push("模型权重与审计快照均已保存。");
    return parts.join("，");
  }

  /* 极简瑞士风单色 Loss 折线图（零渐变、细墨线、悬停精简浮标） */
  function renderMinimalLossChart(curve) {
    const container = $("lossChartContainer");
    const rangeEl = $("lossRangeText");

    if (!curve.length) {
      rangeEl.textContent = "暂无数据";
      container.innerHTML = `<div class="empty-line">训练开始后将实时绘制 Loss 收敛轨迹</div>`;
      return;
    }

    const vals = curve.map((c) => c.loss);
    const minV = Math.min(...vals);
    const maxV = Math.max(...vals);
    rangeEl.textContent = `最高 ${maxV.toFixed(4)} · 最低 ${minV.toFixed(4)} · 共 ${curve.length} 步`;

    const W = 780;
    const H = 220;
    const pad = { top: 16, right: 16, bottom: 28, left: 48 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    let yMin = minV;
    let yMax = maxV;
    if (Math.abs(yMax - yMin) < 1e-4) {
      yMin = Math.max(0, yMin - 0.5);
      yMax = yMax + 0.5;
    } else {
      const m = (yMax - yMin) * 0.1;
      yMin = Math.max(0, yMin - m);
      yMax = yMax + m;
    }

    const mapX = (i) =>
      curve.length === 1 ? pad.left + plotW / 2 : pad.left + (i / (curve.length - 1)) * plotW;
    const mapY = (v) => pad.top + ((yMax - v) / (yMax - yMin)) * plotH;

    const pts = curve.map((p, i) => ({
      x: mapX(i),
      y: mapY(p.loss),
      step: p.step,
      epoch: p.epoch,
      loss: p.loss,
    }));

    const linePath = pts
      .map((pt, i) => `${i === 0 ? "M" : "L"} ${pt.x.toFixed(2)} ${pt.y.toFixed(2)}`)
      .join(" ");

    let grid = "";
    for (let i = 0; i <= 3; i++) {
      const r = i / 3;
      const y = pad.top + r * plotH;
      const v = yMax - r * (yMax - yMin);
      grid += `
        <line x1="${pad.left}" y1="${y.toFixed(1)}" x2="${W - pad.right}" y2="${y.toFixed(
        1
      )}" stroke="#efefec" stroke-width="1" />
        <text x="${pad.left - 8}" y="${(y + 4).toFixed(
        1
      )}" text-anchor="end" fill="#91908a" font-size="11" font-family="var(--font-mono)">${v.toFixed(2)}</text>
      `;
    }

    const xMarks = [...new Set([0, Math.floor(curve.length / 2), curve.length - 1])];
    const xSvg = xMarks
      .map(
        (idx) =>
          `<text x="${pts[idx].x.toFixed(1)}" y="${H - 6}" text-anchor="middle" fill="#91908a" font-size="11" font-family="var(--font-mono)">Step ${
            pts[idx].step
          }</text>`
      )
      .join("");

    container.innerHTML = `
      <svg class="loss-svg" id="lossSvgRoot" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">
        ${grid}
        <path d="${linePath}" fill="none" stroke="#141413" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round" />
        <line id="crosshairLine" x1="0" y1="${pad.top}" x2="0" y2="${pad.top + plotH}" stroke="#b8b7b0" stroke-width="1" stroke-dasharray="2 3" opacity="0" />
        <circle id="crosshairDot" cx="0" cy="0" r="3.8" fill="#141413" stroke="#ffffff" stroke-width="1.8" opacity="0" />
        <rect id="chartHitLayer" x="${pad.left}" y="${pad.top}" width="${plotW}" height="${plotH}" fill="transparent" style="cursor: crosshair;" />
        ${xSvg}
      </svg>
      <div class="chart-tip hidden" id="lossTooltip"></div>
    `;

    const svgRoot = $("lossSvgRoot");
    const hit = $("chartHitLayer");
    const chLine = $("crosshairLine");
    const chDot = $("crosshairDot");
    const tip = $("lossTooltip");

    hit.addEventListener("mousemove", (e) => {
      const rect = svgRoot.getBoundingClientRect();
      const relX = ((e.clientX - rect.left) / rect.width) * W;
      const ratio = Math.max(0, Math.min(1, (relX - pad.left) / plotW));
      const pt = pts[Math.round(ratio * (pts.length - 1))];
      if (!pt) return;

      chLine.setAttribute("x1", pt.x.toFixed(2));
      chLine.setAttribute("x2", pt.x.toFixed(2));
      chLine.setAttribute("opacity", "1");
      chDot.setAttribute("cx", pt.x.toFixed(2));
      chDot.setAttribute("cy", pt.y.toFixed(2));
      chDot.setAttribute("opacity", "1");

      tip.textContent = `Step ${pt.step} (Epoch ${pt.epoch}) · Loss ${pt.loss.toFixed(4)}`;
      tip.classList.remove("hidden");
      const pxX = (pt.x / W) * rect.width;
      tip.style.left = pxX > rect.width * 0.6 ? `${Math.max(0, pxX - 210)}px` : `${pxX + 12}px`;
    });

    hit.addEventListener("mouseleave", () => {
      chLine.setAttribute("opacity", "0");
      chDot.setAttribute("opacity", "0");
      tip.classList.add("hidden");
    });
  }

  /* 第 2 层：执行流程与日志 */
  function renderPipelineSection(m) {
    const status = m.status;
    const currentIdx = STAGE_ORDER[status] ?? -1;
    const isFailed = status === "failed";
    const logs = m.stage_logs || [];

    let failedIdx = 0;
    if (isFailed) {
      for (let i = logs.length - 1; i >= 0; i--) {
        const s = logs[i].stage;
        if (s !== "failed" && STAGE_ORDER[s] != null && STAGE_ORDER[s] >= 0) {
          failedIdx = STAGE_ORDER[s];
          break;
        }
      }
    }

    const doneCount =
      status === "completed" ? 7 : isFailed ? failedIdx : Math.max(0, currentIdx);
    $("summaryPipelineMeta").textContent = `${doneCount} / 7 阶段 · ${logs.length} 条日志`;

    const notes = {
      planning: m.spec?.domain ? m.spec.domain.slice(0, 6) : "",
      data_collection: m.corpus_sources?.length ? `${m.corpus_sources.length} 源` : "",
      data_synthesis: m.synthesized_count ? `${m.synthesized_count} 条` : "",
      data_judging: m.filtered_valid_count ? `有效 ${m.filtered_valid_count}` : "",
      data_splitting: m.train_count || m.val_count ? `${m.train_count}/${m.val_count}` : "",
      training: m.train_loss_curve?.length ? `${m.train_loss_curve.length} 步` : "",
      evaluating: m.eval_report ? `得分 ${m.eval_report.after.overall_score.toFixed(2)}` : "",
    };

    $("pipelineStepper").innerHTML = PIPELINE_STEPS.map((step, idx) => {
      let cls = "";
      if (status === "completed") cls = "done";
      else if (isFailed) cls = idx < failedIdx ? "done" : idx === failedIdx ? "failed" : "";
      else if (idx < currentIdx) cls = "done";
      else if (idx === currentIdx) cls = "active";

      return `
        <li class="step-cell ${cls}">
          <div class="step-name">${idx + 1}. ${escapeHtml(step.label)}</div>
          <div class="step-note">${escapeHtml(notes[step.key] || "—")}</div>
        </li>
      `;
    }).join("");

    $("logCountText").textContent = `${logs.length} 条`;
    const term = $("logTerminal");
    if (!logs.length) {
      term.innerHTML = `<div class="muted">暂无日志</div>`;
    } else {
      term.innerHTML = logs
        .map(
          (lg) => `
            <div class="log-row">
              <span class="log-time tabular">${escapeHtml(formatShortTime(lg.timestamp))}</span>
              <span class="log-stage">${escapeHtml(lg.stage || "")}</span>
              <span class="log-text">${escapeHtml(lg.message)}</span>
            </div>
          `
        )
        .join("");
      term.scrollTop = term.scrollHeight;
    }
  }

  /* 第 2 层：盲测对比报告 */
  function renderEvalSection(er) {
    const body = $("evalBodyWrap");
    const samplesWrap = $("secEvalSamples");

    if (!er) {
      $("summaryEvalMeta").textContent = "等待评测";
      body.innerHTML = `<div class="empty-line">训练完成后将自动在独立验证集上运行训练前后对比评测</div>`;
      samplesWrap.classList.add("hidden");
      return;
    }

    $("summaryEvalMeta").textContent = `综合得分 ${er.before.overall_score.toFixed(
      3
    )} → ${er.after.overall_score.toFixed(3)} · 困惑度 ${er.after.perplexity.toFixed(2)}`;

    const rows = [
      {
        name: "验证集困惑度（越低越好）",
        before: er.before.perplexity.toFixed(2),
        after: er.after.perplexity.toFixed(2),
        delta: er.delta?.perplexity_change ?? 0,
        deltaTxt: `${(er.delta?.perplexity_change ?? 0) >= 0 ? "+" : ""}${(
          er.delta?.perplexity_change ?? 0
        ).toFixed(2)}`,
        lowerBetter: true,
        barPct: null,
      },
      {
        name: "格式遵循度",
        before: `${(er.before.format_adherence * 100).toFixed(1)}%`,
        after: `${(er.after.format_adherence * 100).toFixed(1)}%`,
        delta: er.delta?.format_adherence ?? 0,
        deltaTxt: `${(er.delta?.format_adherence ?? 0) >= 0 ? "+" : ""}${(
          (er.delta?.format_adherence ?? 0) * 100
        ).toFixed(1)}%`,
        lowerBetter: false,
        barPct: er.after.format_adherence * 100,
      },
      {
        name: "领域关键词命中率",
        before: `${(er.before.keyword_hit_rate * 100).toFixed(1)}%`,
        after: `${(er.after.keyword_hit_rate * 100).toFixed(1)}%`,
        delta: er.delta?.keyword_hit_rate ?? 0,
        deltaTxt: `${(er.delta?.keyword_hit_rate ?? 0) >= 0 ? "+" : ""}${(
          (er.delta?.keyword_hit_rate ?? 0) * 100
        ).toFixed(1)}%`,
        lowerBetter: false,
        barPct: er.after.keyword_hit_rate * 100,
      },
      {
        name: "拒答边界准确率",
        before: `${(er.before.refusal_accuracy * 100).toFixed(1)}%`,
        after: `${(er.after.refusal_accuracy * 100).toFixed(1)}%`,
        delta: er.delta?.refusal_accuracy ?? 0,
        deltaTxt: `${(er.delta?.refusal_accuracy ?? 0) >= 0 ? "+" : ""}${(
          (er.delta?.refusal_accuracy ?? 0) * 100
        ).toFixed(1)}%`,
        lowerBetter: false,
        barPct: er.after.refusal_accuracy * 100,
      },
      {
        name: "综合评分",
        before: er.before.overall_score.toFixed(3),
        after: er.after.overall_score.toFixed(3),
        delta: er.delta?.overall_score ?? 0,
        deltaTxt: `${(er.delta?.overall_score ?? 0) >= 0 ? "+" : ""}${(
          er.delta?.overall_score ?? 0
        ).toFixed(3)}`,
        lowerBetter: false,
        barPct: er.after.overall_score * 100,
      },
    ];

    body.innerHTML = `
      <table class="minimal-table">
        <thead>
          <tr>
            <th>指标（验证集 ${er.val_sample_count} 条）</th>
            <th>训练前</th>
            <th>训练后</th>
            <th>变化</th>
            <th class="bar-cell">当前水平</th>
          </tr>
        </thead>
        <tbody>
          ${rows
            .map((r) => {
              let cls = "muted";
              if (Math.abs(r.delta) > 1e-6) {
                const ok = r.lowerBetter ? r.delta < 0 : r.delta > 0;
                cls = ok ? "text-good" : "text-bad";
              }
              const barHtml =
                r.barPct != null
                  ? `<div class="thin-bar"><div class="thin-bar-fill" style="width:${Math.max(
                      0,
                      Math.min(100, r.barPct)
                    )}%"></div></div>`
                  : `<span class="muted">—</span>`;
              return `
                <tr>
                  <td>${escapeHtml(r.name)}</td>
                  <td class="tabular muted">${escapeHtml(r.before)}</td>
                  <td class="tabular"><strong>${escapeHtml(r.after)}</strong></td>
                  <td class="tabular ${cls}">${escapeHtml(r.deltaTxt)}</td>
                  <td class="bar-cell">${barHtml}</td>
                </tr>
              `;
            })
            .join("")}
        </tbody>
      </table>
    `;

    const bOut = er.before.sample_outputs || [];
    const aOut = er.after.sample_outputs || [];
    const cnt = Math.max(bOut.length, aOut.length);
    if (!cnt) {
      samplesWrap.classList.add("hidden");
      return;
    }

    samplesWrap.classList.remove("hidden");
    $("evalSampleCountText").textContent = `${cnt} 条`;
    let html = "";
    for (let i = 0; i < cnt; i++) {
      const b = bOut[i] || {};
      const a = aOut[i] || {};
      html += `
        <div class="diff-entry">
          <div class="diff-q">${i + 1}. ${escapeHtml(a.instruction || b.instruction || "验证样例")}</div>
          <div class="diff-pair">
            <div class="diff-col">
              <div class="diff-label">训练前输出</div>
              ${escapeHtml(b.generated_preview || "（空）")}
            </div>
            <div class="diff-col after">
              <div class="diff-label">训练后输出</div>
              ${escapeHtml(a.generated_preview || "（空）")}
            </div>
          </div>
        </div>
      `;
    }
    $("evalSampleDiffs").innerHTML = html;
  }

  /* 第 2 层：语料来源与数据集 */
  function renderDataSection(m) {
    const sources = m.corpus_sources || [];
    $("summaryDataMeta").textContent = `${sources.length} 个来源 · 训练 ${m.train_count || 0} / 验证 ${
      m.val_count || 0
    }`;
    $("searchQueryLine").textContent = (m.search_queries || []).join(" · ") || "未使用联网检索词";

    const wrap = $("corpusSourcesWrap");
    if (!sources.length) {
      wrap.innerHTML = `<div class="empty-line">暂无语料来源记录</div>`;
    } else {
      wrap.innerHTML = `
        <table class="minimal-table">
          <thead>
            <tr>
              <th>类型</th>
              <th>标题</th>
              <th>出处</th>
              <th>字数</th>
            </tr>
          </thead>
          <tbody>
            ${sources
              .map((s) => {
                const isHttp = /^https?:\/\//i.test(s.url_or_path || "");
                const ref = isHttp
                  ? `<a href="${escapeHtml(s.url_or_path)}" target="_blank" rel="noopener noreferrer">${escapeHtml(
                      s.url_or_path
                    )}</a>`
                  : `<span class="muted">${escapeHtml(s.url_or_path)}</span>`;
                return `
                  <tr>
                    <td class="muted">${escapeHtml(s.source_type)}</td>
                    <td>${escapeHtml(s.title)}</td>
                    <td style="word-break: break-all;">${ref}</td>
                    <td class="tabular">${s.char_count}</td>
                  </tr>
                `;
              })
              .join("")}
          </tbody>
        </table>
      `;
    }
  }

  function renderDatasetSamples() {
    const listEl = $("datasetSamplesList");
    const moreRow = $("loadMoreRow");
    const raw = state.selectedSamples[state.activeSampleSplit] || [];
    const q = state.sampleQuery.trim().toLowerCase();
    const filtered = q
      ? raw.filter(
          (s) =>
            (s.instruction || "").toLowerCase().includes(q) ||
            (s.output || "").toLowerCase().includes(q)
        )
      : raw;

    if (!filtered.length) {
      listEl.innerHTML = `<div class="empty-line">暂无可展示样本</div>`;
      moreRow.classList.add("hidden");
      return;
    }

    const slice = filtered.slice(0, state.sampleVisibleLimit);
    listEl.innerHTML = slice
      .map((s, idx) => {
        let out = s.output || "";
        try {
          out = JSON.stringify(JSON.parse(out), null, 2);
        } catch {
          // 保留原格式
        }
        return `
          <div class="sample-entry">
            <div class="sample-entry-head">
              <span>${idx + 1}. ${escapeHtml(s.instruction)}</span>
              <span class="muted tabular">${escapeHtml(s.sample_type || "in_domain")}${
          s.judge_score != null ? ` · ${Number(s.judge_score).toFixed(2)}` : ""
        }</span>
            </div>
            <pre class="code-plain">${escapeHtml(out)}</pre>
          </div>
        `;
      })
      .join("");

    if (filtered.length > state.sampleVisibleLimit) {
      moreRow.classList.remove("hidden");
      $("btnLoadMoreSamples").textContent = `显示更多（已显示 ${slice.length} / ${filtered.length}）`;
    } else {
      moreRow.classList.add("hidden");
    }
  }

  /* 第 2 层：训练规格与模型产物 */
  function renderArtifactSection(m, files) {
    const spec = m.spec || {};
    const engineName =
      spec.mode === "scratch_tiny_lm" ? "TinyCausalTransformerLM" : spec.base_model || "未指定";
    $("summaryArtifactMeta").textContent = `${engineName} · ${files.length} 个产物文件`;

    $("artifactMeta").innerHTML = `
      <dt>运行目录</dt><dd><code>${escapeHtml(m.run_dir || "—")}</code></dd>
      <dt>模型产物</dt><dd><code>${escapeHtml(m.model_artifact_path || "尚未落盘")}</code></dd>
      <dt>训练集文件</dt><dd><code>${escapeHtml(m.train_file_path || "—")}</code></dd>
      <dt>验证集文件</dt><dd><code>${escapeHtml(m.val_file_path || "—")}</code></dd>
    `;

    const filesWrap = $("artifactFilesWrap");
    if (!files.length) {
      filesWrap.innerHTML = `<div class="empty-line">暂无落盘文件</div>`;
    } else {
      filesWrap.innerHTML = `
        <table class="minimal-table">
          <thead><tr><th>文件名</th><th>大小</th></tr></thead>
          <tbody>
            ${files
              .map(
                (f) => `<tr><td><code>${escapeHtml(f.name)}</code></td><td class="tabular muted">${formatBytes(
                  f.size_bytes
                )}</td></tr>`
              )
              .join("")}
          </tbody>
        </table>
      `;
    }

    const notes = spec.clarification_notes || [];
    $("clarificationNotes").innerHTML = notes.length
      ? notes.map((n) => `<li>${escapeHtml(n)}</li>`).join("")
      : `<li>无额外说明</li>`;
    $("specJsonBox").textContent = JSON.stringify(spec, null, 2);
  }

  /* ========================================================================
     创作页：渐进披露设置摘要、本地文件、规划与提交
     ======================================================================== */
  function updateOptionsSummary() {
    const mode = $("modeSelect").value;
    const modeTxt =
      mode === "auto" ? "自动模式" : mode === "finetune_lora" ? "LoRA 微调" : "从零训练";
    const samples = $("samplesInput").value || "20";
    const web = $("webSearchCheckbox").checked ? "联网检索" : "仅离线";
    const filesPart = state.selectedFiles.length ? ` · ${state.selectedFiles.length} 个本地文件` : "";
    const epochsVal = $("epochsInput").value.trim();
    const epochsPart = epochsVal ? ` · ${epochsVal} 轮` : "";
    $("optionsSummaryText").textContent = `设置：${modeTxt} · ${samples} 条样本 · ${web}${epochsPart}${filesPart}`;
  }

  function renderFileTags() {
    const box = $("fileTags");
    if (!state.selectedFiles.length) {
      box.classList.add("hidden");
      box.innerHTML = "";
      updateOptionsSummary();
      return;
    }
    box.classList.remove("hidden");
    box.innerHTML = state.selectedFiles
      .map(
        (f, i) => `
          <span class="file-item">
            ${escapeHtml(f.name)} (${formatBytes(f.size)})
            <button type="button" data-idx="${i}" title="移除">×</button>
          </span>
        `
      )
      .join("");
    box.querySelectorAll("button").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.selectedFiles.splice(Number(btn.dataset.idx), 1);
        renderFileTags();
      });
    });
    updateOptionsSummary();
  }

  function addFiles(fileList) {
    for (const file of fileList) {
      const lower = file.name.toLowerCase();
      if (!lower.endsWith(".txt") && !lower.endsWith(".md")) {
        showToast(`仅支持 .txt 或 .md 文件（已跳过 ${file.name}）`, true);
        continue;
      }
      if (!state.selectedFiles.some((f) => f.name === file.name && f.size === file.size)) {
        state.selectedFiles.push(file);
      }
    }
    renderFileTags();
  }

  function applyPreset(key) {
    const p = PRESETS[key];
    if (!p) return;
    $("promptInput").value = p.prompt;
    $("modeSelect").value = p.mode;
    $("samplesInput").value = String(p.samples);
    $("baseModelInput").value = p.baseModel;
    $("epochsInput").value = p.epochs;
    $("webSearchCheckbox").checked = p.webSearch;
    updateOptionsSummary();
    $("promptInput").focus();
  }

  function cloneCurrentRunToCreate() {
    const m = state.selectedDetail?.manifest;
    if (!m) return;
    const spec = m.spec || {};
    $("promptInput").value = m.user_prompt || "";
    $("modeSelect").value = spec.mode || "auto";
    $("samplesInput").value = String(spec.target_samples || 20);
    if (spec.base_model) $("baseModelInput").value = spec.base_model;
    $("epochsInput").value = spec.epochs ? String(spec.epochs) : "";
    $("webSearchCheckbox").checked = spec.allow_web_search !== false;
    showCreateView();
    showToast("已载入该次运行的需求与参数");
  }

  async function handlePreviewPlan() {
    const prompt = $("promptInput").value.trim();
    if (prompt.length < 2) {
      showToast("请先输入定制需求", true);
      return;
    }
    const btn = $("btnPreviewPlan");
    const fb = $("creatorFeedback");
    btn.disabled = true;
    fb.textContent = "正在拆解需求并生成规划…";
    fb.classList.remove("hidden");

    try {
      const epochsVal = $("epochsInput").value.trim();
      const data = await apiFetch("/api/plan", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt,
          mode: $("modeSelect").value === "auto" ? null : $("modeSelect").value,
          samples: Number($("samplesInput").value || 20),
          base_model: $("baseModelInput").value.trim() || null,
          allow_web_search: $("webSearchCheckbox").checked,
          epochs: epochsVal ? Number(epochsVal) : null,
        }),
      });
      const s = data.spec;
      $("planPreviewContent").innerHTML = `
        <dt>识别领域</dt><dd>${escapeHtml(s.domain)}</dd>
        <dt>训练模式</dt><dd>${escapeHtml(MODE_LABEL[s.mode] || s.mode)}（${escapeHtml(s.base_model)}）</dd>
        <dt>输出格式</dt><dd>${escapeHtml(s.output_format)} · 字段：${escapeHtml((s.required_json_keys || []).join(", "))}</dd>
        <dt>样本与轮数</dt><dd>${s.target_samples} 条有效样本 · ${s.epochs} 轮训练</dd>
        <dt>领域关键词</dt><dd>${escapeHtml((s.domain_keywords || []).join("、"))}</dd>
        <dt>检索词</dt><dd>${escapeHtml((s.search_queries || []).join(" / "))}</dd>
      `;
      $("planPreviewNotes").innerHTML = (s.clarification_notes || [])
        .map((n) => `<li>${escapeHtml(n)}</li>`)
        .join("");
      $("planPreviewBox").classList.remove("hidden");
      fb.classList.add("hidden");
    } catch (err) {
      fb.classList.add("hidden");
      showToast(`预览规划失败：${err.message}`, true);
    } finally {
      btn.disabled = false;
    }
  }

  async function handleStartRun() {
    const prompt = $("promptInput").value.trim();
    if (prompt.length < 2) {
      showToast("请先输入定制需求", true);
      return;
    }
    const btn = $("btnStartRun");
    const fb = $("creatorFeedback");
    btn.disabled = true;
    fb.textContent = "正在创建任务…";
    fb.classList.remove("hidden");

    try {
      const form = new FormData();
      form.append("prompt", prompt);
      const mode = $("modeSelect").value;
      if (mode !== "auto") form.append("mode", mode);
      form.append("samples", String(Number($("samplesInput").value || 20)));
      const baseModel = $("baseModelInput").value.trim();
      if (baseModel) form.append("base_model", baseModel);
      const epochsVal = $("epochsInput").value.trim();
      if (epochsVal) form.append("epochs", epochsVal);
      form.append("allow_web_search", String($("webSearchCheckbox").checked));
      for (const f of state.selectedFiles) form.append("files", f);

      const res = await apiFetch("/api/runs", { method: "POST", body: form });
      $("planPreviewBox").classList.add("hidden");
      fb.classList.add("hidden");
      state.selectedFiles = [];
      renderFileTags();

      await loadRuns(false);
      await checkHealth();
      await selectRun(res.run_id);
      showToast(`已启动任务 ${res.run_id}`);
    } catch (err) {
      fb.classList.add("hidden");
      showToast(`启动失败：${err.message}`, true);
    } finally {
      btn.disabled = false;
    }
  }

  async function handleDeleteCurrentRun() {
    if (!state.selectedRunId) return;
    const rid = state.selectedRunId;
    if (!window.confirm(`确认删除运行记录「${rid}」及其落盘文件吗？`)) return;
    try {
      await apiFetch(`/api/runs/${encodeURIComponent(rid)}`, { method: "DELETE" });
      showToast(`已删除 ${rid}`);
      closeStream();
      state.selectedRunId = null;
      state.lastOpenedRunId = null;
      await loadRuns(false);
      if (state.runs.length) await selectRun(state.runs[0].run_id);
      else showCreateView();
    } catch (err) {
      showToast(`删除失败：${err.message}`, true);
    }
  }

  /* ========================================================================
     在线对话试聊、模型导出与本地模型路径检测
     ======================================================================== */
  function prettyMaybeJson(text) {
    const s = String(text ?? "").trim();
    if (!s) return "（空输出）";
    try {
      return JSON.stringify(JSON.parse(s), null, 2);
    } catch {
      return s;
    }
  }

  function renderChatSection(m) {
    const ready = m.status === "completed" && Boolean(m.model_artifact_path);
    $("btnQuickChat").classList.toggle("hidden", !ready);
    $("btnExportModelZip").disabled = !ready;
    $("btnCopyUsageCode").disabled = !ready;
    $("chatInput").disabled = !ready || state.chatBusy;
    $("btnSendChat").disabled = !ready || state.chatBusy;
    $("btnSendChat").textContent = state.chatBusy ? "生成中…" : "发送";
    $("chatStatusHint").textContent = state.chatBusy
      ? "正在调用模型生成回复，请稍候…"
      : ready
      ? "Enter 发送 · Shift+Enter 换行"
      : "训练完成后可在线对话";

    const noticeEl = $("chatModelNotice");
    const baseLower = String(m.spec?.base_model || "").toLowerCase();
    const pplAfter = m.eval_report?.after?.perplexity;
    if (m.spec?.mode === "finetune_lora" && baseLower.includes("tiny-gpt2")) {
      noticeEl.textContent =
        "提示：当前记录使用的是极轻流程测试基座「sshleifer/tiny-gpt2」（2 维随机权重，不含中文语义），试聊出现随机英文属正常现象。如需真实中文对话，请在「新建 → 设置」中使用 Qwen/Qwen2.5-0.5B-Instruct 或本地中文模型，或试聊左侧「从零训练」记录。";
      noticeEl.classList.remove("hidden");
    } else if (pplAfter != null && pplAfter > 1000) {
      noticeEl.textContent = `提示：当前模型验证集困惑度较高（PPL=${pplAfter.toFixed(
        1
      )}），回复可能不稳定；建议使用预训练中文基座模型或增加训练轮数。`;
      noticeEl.classList.remove("hidden");
    } else {
      noticeEl.classList.add("hidden");
      noticeEl.textContent = "";
    }

    const history = state.chatHistoryByRun[m.run_id] || [];
    $("summaryChatMeta").textContent = ready
      ? history.length
        ? `已对话 ${history.length} 轮 · 支持训练前后同题对比`
        : "模型已就绪 · 直接提问并对比训练前后效果"
      : "训练完成后可在线试聊";

    renderChatThread(m.run_id, ready);
  }

  function renderChatSuggestions() {
    const box = $("chatSuggestions");
    const valList = state.selectedSamples.val || [];
    if (!valList.length) {
      box.classList.add("hidden");
      box.innerHTML = "";
      return;
    }
    const inDomain = valList.filter((s) => s.sample_type !== "refusal").slice(0, 2);
    const refusal = valList.filter((s) => s.sample_type === "refusal").slice(0, 1);
    const picks = [...inDomain, ...refusal];
    if (!picks.length) {
      box.classList.add("hidden");
      return;
    }

    box.classList.remove("hidden");
    box.innerHTML =
      `<span class="muted">试问验证集题：</span>` +
      picks
        .map(
          (s, idx) =>
            `<button class="chat-sugg-btn" type="button" data-idx="${idx}" title="${escapeHtml(
              s.instruction
            )}">${escapeHtml(s.instruction.slice(0, 28))}${s.instruction.length > 28 ? "…" : ""}</button>`
        )
        .join("");

    box.querySelectorAll(".chat-sugg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const picked = picks[Number(btn.dataset.idx)];
        if (picked) {
          $("chatInput").value = picked.instruction;
          handleSendChat(picked.instruction, picked.input || "");
        }
      });
    });
  }

  function renderChatThread(runId, ready) {
    const thread = $("chatThread");
    const turns = state.chatHistoryByRun[runId] || [];
    if (!turns.length) {
      thread.innerHTML = `<div class="empty-line">${
        ready
          ? "在下方输入问题（或点击上方验证集试问），直观对比训练前后的回复差异。"
          : "该运行尚未完成训练，待状态变为「已完成」后即可在线对话。"
      }</div>`;
      return;
    }

    thread.innerHTML = turns
      .map((t) => {
        const meta = t.pending
          ? "生成中…"
          : t.error
          ? "推理出错"
          : `${t.latencyMs} ms · ${t.device}`;
        if (t.pending) {
          return `
            <div class="chat-turn">
              <div class="chat-user-msg">
                <span>问：${escapeHtml(t.question)}</span>
                <span class="chat-latency">${escapeHtml(meta)}</span>
              </div>
              <div class="chat-reply-box">正在加载模型权重并生成回答，首次对话约需数秒…</div>
            </div>
          `;
        }
        if (t.error) {
          return `
            <div class="chat-turn">
              <div class="chat-user-msg">
                <span>问：${escapeHtml(t.question)}</span>
                <span class="chat-latency text-bad">失败</span>
              </div>
              <div class="chat-reply-box text-bad">${escapeHtml(t.error)}</div>
            </div>
          `;
        }
        const hasBefore = t.beforeReply != null;
        return `
          <div class="chat-turn">
            <div class="chat-user-msg">
              <span>问：${escapeHtml(t.question)}</span>
              <span class="chat-latency tabular">${escapeHtml(meta)}</span>
            </div>
            <div class="chat-replies-grid ${hasBefore ? "" : "single"}">
              ${
                hasBefore
                  ? `<div class="chat-reply-box">
                      <div class="chat-reply-label">训练前原模型</div>
                      ${escapeHtml(prettyMaybeJson(t.beforeReply))}
                    </div>`
                  : ""
              }
              <div class="chat-reply-box is-after">
                <div class="chat-reply-label">训练后模型</div>
                ${escapeHtml(prettyMaybeJson(t.afterReply))}
              </div>
            </div>
          </div>
        `;
      })
      .join("");
    thread.scrollTop = thread.scrollHeight;
  }

  async function handleSendChat(overrideMsg = null, contextInput = "") {
    const rid = state.selectedRunId;
    const m = state.selectedDetail?.manifest;
    if (!rid || !m || m.status !== "completed") {
      showToast("当前模型尚未训练完成", true);
      return;
    }
    if (state.chatBusy) return;

    const msg = (overrideMsg !== null ? overrideMsg : $("chatInput").value).trim();
    if (!msg) {
      showToast("请输入你想提问的内容", true);
      return;
    }

    if (!state.chatHistoryByRun[rid]) state.chatHistoryByRun[rid] = [];
    const turn = { question: msg, pending: true };
    state.chatHistoryByRun[rid].push(turn);
    if (overrideMsg === null) $("chatInput").value = "";

    state.chatBusy = true;
    renderChatSection(m);

    try {
      const res = await apiFetch(`/api/runs/${encodeURIComponent(rid)}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: msg,
          context_input: contextInput,
          compare: $("chatCompareCheckbox").checked,
          max_new_tokens: Number($("chatMaxTokens").value || 180),
          temperature: Number($("chatTemperature").value || 0.2),
        }),
      });
      turn.pending = false;
      turn.afterReply = res.after_reply;
      turn.beforeReply = res.before_reply;
      turn.latencyMs = res.latency_ms;
      turn.device = res.device;
    } catch (err) {
      turn.pending = false;
      const isNetworkErr =
        err instanceof TypeError || /failed to fetch|network/i.test(String(err.message || ""));
      turn.error = isNetworkErr
        ? "无法连接后端服务（请确认终端已重启运行 python server.py）。"
        : err.message;
      showToast(`对话失败：${turn.error}`, true);
    } finally {
      state.chatBusy = false;
      renderChatSection(m);
      $("chatInput").focus();
    }
  }

  async function handleCheckModelSource() {
    const raw = $("baseModelInput").value.trim();
    const hint = $("modelCheckHint");
    const btn = $("btnCheckModel");
    btn.disabled = true;
    hint.textContent = "正在检测模型路径…";
    hint.className = "field-hint";
    try {
      const res = await apiFetch("/api/models/check", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_source: raw }),
      });
      hint.textContent = res.message;
      hint.className = `field-hint ${res.ok ? "text-good" : "text-bad"}`;
    } catch (err) {
      hint.textContent = `检测失败：${err.message}`;
      hint.className = "field-hint text-bad";
    } finally {
      btn.disabled = false;
    }
  }

  function handleExportModelZip() {
    const rid = state.selectedRunId;
    if (!rid) return;
    window.location.href = `/api/runs/${encodeURIComponent(rid)}/export`;
    showToast("正在打包并下载模型压缩包…");
  }

  async function handleCopyUsageCode() {
    const m = state.selectedDetail?.manifest;
    if (!m || !m.model_artifact_path) return;
    const mode = m.spec?.mode || "finetune_lora";
    const baseModel = m.spec?.base_model || "sshleifer/tiny-gpt2";
    const artPath = m.model_artifact_path;

    const code =
      mode === "finetune_lora"
        ? `from transformers import AutoModelForCausalLM, AutoTokenizer\nfrom peft import PeftModel\n\nbase_model = r"${baseModel}"\nadapter_dir = r"${artPath}"\ntokenizer = AutoTokenizer.from_pretrained(adapter_dir)\nmodel = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base_model), adapter_dir)\nmodel.eval()\n\nprompt = "### Instruction:\\n请按指定格式回答问题。\\n### Response:\\n"\ninputs = tokenizer(prompt, return_tensors="pt")\nout = model.generate(**inputs, max_new_tokens=64)\nprint(tokenizer.decode(out[0], skip_special_tokens=True))`
        : `from pathlib import Path\nfrom engine.tiny_lm import TinyCausalTransformerLM\n\nmodel, tokenizer = TinyCausalTransformerLM.load_pretrained(Path(r"${artPath}"))\nprompt = "### Instruction:\\n请解释核心术语。\\n### Response:\\n"\nids = tokenizer.encode(prompt, add_bos=True, add_eos=False)\nout = model.generate(ids, max_new_tokens=64, eos_id=tokenizer.eos_id, temperature=0.2)\nprint(tokenizer.decode(out, skip_special_tokens=True))`;

    try {
      await navigator.clipboard.writeText(code);
      showToast("已复制 Python 调用代码到剪贴板");
    } catch {
      showToast("剪贴板不可用，请点击「下载模型包」查看 USAGE_EXAMPLE.py", true);
    }
  }

  /* ========================================================================
     详情页操作事件绑定补全
     ======================================================================== */
  // 下面继续在 bindEvents 中挂载上述交互

  /* ========================================================================
     使用指南抽屉与快捷命令面板 (Ctrl+K)
     ======================================================================== */
  function openHelpDrawer() {
    closeCmdPalette();
    $("helpBackdrop").classList.remove("hidden");
  }

  function closeHelpDrawer() {
    $("helpBackdrop").classList.add("hidden");
  }

  function openCmdPalette() {
    closeHelpDrawer();
    $("cmdBackdrop").classList.remove("hidden");
    $("cmdSearchInput").value = "";
    renderCmdResults("");
    $("cmdSearchInput").focus();
  }

  function closeCmdPalette() {
    $("cmdBackdrop").classList.add("hidden");
  }

  function renderCmdResults(query) {
    const q = query.trim().toLowerCase();
    const items = [
      { label: "新建定制任务", meta: "创作页", action: () => showCreateView() },
      { label: "打开使用指南与帮助文档", meta: "新手帮助", action: () => openHelpDrawer() },
      ...state.runs.map((r) => ({
        label: `${r.domain || r.run_id} — ${r.user_prompt.slice(0, 26)}`,
        meta: STAGE_LABEL[r.status] || r.status,
        action: () => selectRun(r.run_id),
      })),
    ];

    const filtered = q
      ? items.filter(
          (i) => i.label.toLowerCase().includes(q) || i.meta.toLowerCase().includes(q)
        )
      : items;

    const box = $("cmdResultsList");
    if (!filtered.length) {
      box.innerHTML = `<div class="sidebar-empty">无匹配项</div>`;
      return;
    }
    box.innerHTML = filtered
      .slice(0, 10)
      .map(
        (it, i) => `
          <button class="cmd-row" type="button" data-idx="${i}">
            <span>${escapeHtml(it.label)}</span>
            <span class="muted">${escapeHtml(it.meta)}</span>
          </button>
        `
      )
      .join("");
    box.querySelectorAll(".cmd-row").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.dataset.idx);
        closeCmdPalette();
        filtered[idx]?.action();
      });
    });
  }

  /* ========================================================================
     事件绑定与初始化
     ======================================================================== */
  function bindEvents() {
    $("btnNewRunView").addEventListener("click", () => showCreateView());
    $("brandHomeLink").addEventListener("click", (e) => {
      e.preventDefault();
      showCreateView();
    });
    $("btnRefreshRuns").addEventListener("click", () => loadRuns(false));

    // 高级选项折叠切换
    $("btnToggleOptions").addEventListener("click", () => {
      const drawer = $("optionsDrawer");
      const open = drawer.classList.toggle("hidden") === false;
      $("btnToggleOptions").setAttribute("aria-expanded", String(open));
    });

    ["modeSelect", "samplesInput", "epochsInput", "webSearchCheckbox"].forEach((id) => {
      $(id).addEventListener("change", updateOptionsSummary);
      $(id).addEventListener("input", updateOptionsSummary);
    });

    // 示例文字链接
    document.querySelectorAll(".example-link[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => applyPreset(btn.dataset.preset));
    });

    // 上传与拖拽
    const fileInput = $("fileInput");
    $("btnAttachFile").addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", (e) => {
      addFiles(e.target.files);
      fileInput.value = "";
    });

    const dz = $("composerDropzone");
    dz.addEventListener("dragover", (e) => {
      e.preventDefault();
      dz.classList.add("dragover");
    });
    dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
    dz.addEventListener("drop", (e) => {
      e.preventDefault();
      dz.classList.remove("dragover");
      if (e.dataTransfer?.files?.length) addFiles(e.dataTransfer.files);
    });

    $("btnPreviewPlan").addEventListener("click", handlePreviewPlan);
    $("btnStartRun").addEventListener("click", handleStartRun);
    $("btnLaunchFromPlan").addEventListener("click", handleStartRun);
    $("btnClosePlan").addEventListener("click", () => $("planPreviewBox").classList.add("hidden"));

    $("promptInput").addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        e.preventDefault();
        handleStartRun();
      }
    });

    // 本地/在线基座模型路径检测
    $("btnCheckModel").addEventListener("click", handleCheckModelSource);

    // 详情页操作
    $("btnQuickChat").addEventListener("click", () => {
      const sec = $("secChat");
      sec.open = true;
      sec.scrollIntoView({ behavior: "smooth", block: "start" });
      setTimeout(() => $("chatInput").focus(), 120);
    });
    $("btnToggleChatParams").addEventListener("click", () => {
      const box = $("chatParamsDrawer");
      const open = box.classList.toggle("hidden") === false;
      $("btnToggleChatParams").setAttribute("aria-expanded", String(open));
      $("btnToggleChatParams").textContent = open ? "参数 ▴" : "参数 ▾";
    });
    $("btnSendChat").addEventListener("click", () => handleSendChat());
    $("chatInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        handleSendChat();
      }
    });
    $("btnClearChat").addEventListener("click", () => {
      if (!state.selectedRunId) return;
      state.chatHistoryByRun[state.selectedRunId] = [];
      if (state.selectedDetail?.manifest) renderChatSection(state.selectedDetail.manifest);
    });
    $("btnExportModelZip").addEventListener("click", handleExportModelZip);
    $("btnCopyUsageCode").addEventListener("click", handleCopyUsageCode);

    $("btnCloneRun").addEventListener("click", cloneCurrentRunToCreate);
    $("btnReloadDetail").addEventListener("click", () => {
      if (state.selectedRunId) selectRun(state.selectedRunId, false);
    });
    $("btnDeleteRun").addEventListener("click", handleDeleteCurrentRun);
    $("detailRunIdBtn").addEventListener("click", async () => {
      if (!state.selectedRunId) return;
      try {
        await navigator.clipboard.writeText(state.selectedRunId);
        showToast(`已复制 ${state.selectedRunId}`);
      } catch {
        showToast(state.selectedRunId);
      }
    });

    // 折叠箭头文字切换
    document.querySelectorAll(".disclosure-item").forEach((det) => {
      det.addEventListener("toggle", () => {
        const arrow = det.querySelector(".summary-arrow");
        if (arrow) arrow.textContent = det.open ? "收起 ▴" : "展开 ▾";
      });
    });

    // 数据集抽检切换、筛选与渐进加载更多
    $("btnShowTrain").addEventListener("click", () => {
      state.activeSampleSplit = "train";
      state.sampleVisibleLimit = 5;
      $("btnShowTrain").classList.add("active");
      $("btnShowVal").classList.remove("active");
      renderDatasetSamples();
    });
    $("btnShowVal").addEventListener("click", () => {
      state.activeSampleSplit = "val";
      state.sampleVisibleLimit = 5;
      $("btnShowVal").classList.add("active");
      $("btnShowTrain").classList.remove("active");
      renderDatasetSamples();
    });
    $("sampleSearchInput").addEventListener("input", (e) => {
      state.sampleQuery = e.target.value;
      state.sampleVisibleLimit = 5;
      renderDatasetSamples();
    });
    $("btnLoadMoreSamples").addEventListener("click", () => {
      state.sampleVisibleLimit += 10;
      renderDatasetSamples();
    });

    // 使用指南抽屉交互
    $("btnOpenHelp").addEventListener("click", openHelpDrawer);
    $("btnOpenHelpHero").addEventListener("click", openHelpDrawer);
    $("btnCloseHelp").addEventListener("click", closeHelpDrawer);
    $("helpBackdrop").addEventListener("click", (e) => {
      if (e.target === $("helpBackdrop")) closeHelpDrawer();
    });
    $("btnTryBeginnerPreset").addEventListener("click", () => {
      closeHelpDrawer();
      showCreateView();
      applyPreset("sre");
      showToast("已填入新手示例，点击「开始训练」即可体验完整闭环");
    });

    // 快捷面板与路由监听
    $("btnCmdPalette").addEventListener("click", openCmdPalette);
    $("cmdBackdrop").addEventListener("click", (e) => {
      if (e.target === $("cmdBackdrop")) closeCmdPalette();
    });
    $("cmdSearchInput").addEventListener("input", (e) => renderCmdResults(e.target.value));
    document.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        if ($("cmdBackdrop").classList.contains("hidden")) openCmdPalette();
        else closeCmdPalette();
      } else if (e.key === "Escape") {
        closeCmdPalette();
        closeHelpDrawer();
      }
    });
    window.addEventListener("hashchange", () => applyHashRoute());
  }

  async function init() {
    bindEvents();
    updateOptionsSummary();
    await checkHealth();
    await loadRuns(true);
    setInterval(checkHealth, 15000);
  }

  init();
})();
