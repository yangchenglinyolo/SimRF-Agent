(() => {
  "use strict";
  let current = 0, timer;
  const layers = { L1: "基础物理", L2: "设计方法", L3: "工程经验", L4: "实测校准" };
  const cardStates = { published:"已发布", candidate:"候选", raw:"原始", reviewed:"已审核", deprecated:"已弃用" };
  const kinds = { build:"参数化建模", repair:"物理修正", design:"DSH 多角色设计", standalone:"独立电桥设计",
    wilkinson:"Wilkinson 三端口功分器", wilkinson_1to4:"一分四 Wilkinson 功分器", rat_race:"180° 环形电桥", bench:"基准实验" };
  const jobStates = { queued:"等待执行", running:"运行中", completed:"已完成", failed:"执行失败", timed_out:"已超时", interrupted:"已中断" };

  function leave() { current++; clearTimeout(timer); }
  function epoch() { leave(); return current; }
  function date(value) {
    if (!value || !Number.isFinite(Date.parse(value))) return "—";
    return new Date(value).toLocaleString("zh-CN", { year:"numeric", month:"2-digit", day:"2-digit", hour:"2-digit", minute:"2-digit", hour12:false });
  }
  function webSources(ui, items) {
    return (Array.isArray(items) ? items : []).map(it => {
      try {
        const url = new URL(it.url);
        if (!["http:", "https:"].includes(url.protocol)) return "";
        return '<a href="' + ui.esc(url.href) + '" rel="noopener noreferrer" target="_blank">' + ui.esc(it.title || url.hostname) + ui.icon("external") + "</a>";
      } catch { return ""; }
    }).join("");
  }
  function knowledgeCard(ui, card) {
    const esc = ui.esc, details = card.details || {};
    const c = card.status === "candidate" ? " warn" : " neutral";
    const source = '<p class="source"><strong>本地来源</strong>　' + esc(card.source) + (card.locator ? " · " + esc(card.locator) : "") + "</p>";
    const refs = webSources(ui, details.web_sources);
    const adsFiles = [details.installation_symbol, ...(Array.isArray(details.installation_help) ? details.installation_help : [])].filter(Boolean);
    const evidence = [details.project, ...(Array.isArray(details.exports) ? details.exports : [])].filter(Boolean);
    const methods = [["principle","原理"],["initialize","起始条件"],["geometry","建模步骤"],["repair","修正方法"],["validation","验证方法"]]
      .filter(([key]) => typeof details[key] === "string")
      .map(([key,name]) => '<p class="scope"><strong>' + name + "</strong>　" + esc(details[key]) + "</p>").join("");
    const versions = '<p class="source"><strong>卡片版本</strong>　' + esc(card.revision) + '</p><p class="source"><strong>来源 SHA-256</strong>　' + esc(card.source_sha256) + "</p>";
    return '<article class="card knowledge-card"><span class="chip">' + esc(card.layer) + " · " + esc(layers[card.layer] || card.kind) +
      '</span> <span class="chip' + c + '">' + esc(cardStates[card.status] || card.status) + '</span>' +
      (details.topic === "ads" ? ' <span class="chip neutral">ADS</span>' : "") + '<h3>' + esc(card.title) + "</h3><p>" + esc(card.summary) +
      '</p>' + (details.notice ? '<p class="scope"><strong>' + esc(details.notice) + '</strong></p>' : '') +
      '<p class="scope"><strong>适用条件</strong>　' + esc(card.scope || "未记录") + '</p>' + source +
      (evidence.length ? '<p class="source"><strong>工程与导出</strong><br>' + evidence.map(esc).join("<br>") + "</p>" : "") +
      (adsFiles.length ? '<p class="source"><strong>ADS 安装库定位</strong><br>' + adsFiles.map(esc).join("<br>") + '</p>' : '') +
      (refs ? '<p class="source">' + refs + '</p>' : "") +
      '<details class="source"><summary>查看方法与版本</summary>' + methods + versions + "</details></article>";
  }

  function knowledge(ui) {
    const page = epoch(), main = ui.main;
    const defaultQuery = "史密斯圆图怎么调匹配";
    const examples = [
      [defaultQuery,"","published"],["三频 DMS 滤波器如何嵌入耦合器","L2","published"],
      ["开路点与槽中心偏移","L3","candidate"],["MCLIN 耦合线端口与间距","","published","ads"],["同板 VNA 实测配对","L4","published"]
    ];
    main.innerHTML = ui.header("射频知识库","检索物理规则、设计方法与工程证据，按卡片定位原始来源。") +
      '<section class="card"><form class="search-bar" id="kb-search"><label class="search-field">' + ui.icon("search") +
      '<input name="query" aria-label="检索问题" type="search" required maxlength="600" value="' + defaultQuery + '"></label>' +
      '<select class="filter-field" name="layer" aria-label="知识层级"><option value="">全部层级</option>' +
      Object.entries(layers).map(([k,v]) => '<option value="' + k + '">' + k + ' · ' + v + '</option>').join("") + '</select>' +
      '<select class="filter-field" name="topic" aria-label="检索专题"><option value="">全部专题</option><option value="ads">ADS</option></select>' +
      '<select class="filter-field" name="status" aria-label="卡片发布状态"><option value="published">已发布</option><option value="candidate">仅候选</option></select>' +
      '<button class="btn primary" type="submit">检索知识库</button></form><div class="search-prompts">' +
      examples.map(([q],i) => '<button type="button" data-example="' + i + '">' + q + '</button>').join("") + '</div></section>' +
      '<div id="kb-results" aria-busy="true"><p class="loading">正在检索…</p></div>';
    main.setAttribute("aria-busy","false");
    const form = main.querySelector("#kb-search"), result = main.querySelector("#kb-results");
    let requestId = 0;
    async function search() {
      const request = ++requestId;
      const fields = new FormData(form);
      const query = fields.get("query").trim();
      if (!query) {
        form.elements.query.focus();
        result.innerHTML = '<div class="results-line" role="status">请输入检索问题。</div>';
        result.setAttribute("aria-busy","false");
        return;
      }
      result.setAttribute("aria-busy","true");
      result.innerHTML = '<div class="loading" role="status">正在检索本地索引…</div>';
      try {
        const params = {query, layer:fields.get("layer") || null, status:fields.get("status"), limit:6};
        if (fields.get("topic")) params.topic = fields.get("topic");
        const boardQuery = /整板|同板|板级/.test(query) && /实测|配对|测量|VNA/i.test(query);
        const requestsMethod = /怎么|如何|怎样|流程|规程|步骤|建立|方法|原理|教程|指南|准备/.test(query);
        const requestsEvidence = query === "同板 VNA 实测配对" || /结果|多少|几[条套份组块]|有无|有没有|是否有|已有|记录|数据|证据|偏差|误差|实测值/.test(query);
        const boardEvidence = (!params.layer || params.layer === "L4") && boardQuery && requestsEvidence && !requestsMethod;
        if (boardEvidence) {
          params.kind = "paired_calibration";
          params.layer = "L4";
          form.elements.layer.value = "L4";
        }
        const response = await ui.api("/api/knowledge", params);
        if (page !== current || request !== requestId) return;
        const cards = response.cards, inv = response.inventory;
        const totals = inv ? ' · 索引共 ' + ui.esc(inv.records) + ' 张卡片，覆盖 ' + ui.esc(inv.source_files) + ' 个来源文件' : '';
        let emptyMessage = "当前筛选条件没有匹配卡片。可更换关键词或层级后再检索。";
        if (boardEvidence && response.layer === "L4" && response.kind === "paired_calibration" && response.status_filter === "published") {
          emptyMessage = inv?.published_board_pairs === 0 ?
            "当前索引缺少整板实测证据，已发布的同板 HFSS 与 VNA 配对记录为 0。整板配对需要可追溯的样机、校准参考面和实测文件。" :
            "本次检索未匹配已发布的同板 HFSS 与 VNA 配对记录，缺少可供本次引用的整板实测证据。";
        }
        result.innerHTML = '<p class="results-line" role="status">显示 ' + cards.length + ' 条结果' + totals + '</p>' + (cards.length ?
          '<div class="stack">' + cards.map(c => knowledgeCard(ui,c)).join("") + '</div>' :
          '<div class="card empty">' + emptyMessage + '</div>');
      } catch (e) {
        if (page === current && request === requestId) result.innerHTML = '<p class="error-block" role="alert">检索失败 · ' + ui.esc(e.message) + '</p>';
      } finally {
        if (page === current && request === requestId) result.setAttribute("aria-busy","false");
      }
    }
    form.addEventListener("submit", e => { e.preventDefault(); search(); });
    form.addEventListener("change", e => { if (e.target.tagName === "SELECT") search(); });
    main.querySelectorAll("[data-example]").forEach(btn => btn.addEventListener("click", () => {
      const [q,l,s,t] = examples[Number(btn.dataset.example)];
      form.elements.query.value=q; form.elements.layer.value=l; form.elements.status.value=s; form.elements.topic.value=t || ""; search();
    }));
    return search();
  }

  function jobChip(ui, state) {
    const cls = state === "completed" || state === "running" ? "" : state === "queued" ? " neutral" : " warn";
    return '<span class="chip' + cls + '">' + ui.esc(jobStates[state] || state) + '</span>';
  }
  function detail(ui, job) {
    const esc = ui.esc, p = job.payload || {};
    const fields = [
      ["作业编号",job.id], ["工作流",kinds[job.kind] || job.kind],["状态",jobStates[job.state] || job.state],
      ["提交时间",date(job.submitted)],["开始时间",date(job.started)],["结束时间",date(job.finished)],
      ["基线案例",p.baseline_run_id],["修正预算",p.max_repairs == null ? null : p.max_repairs + " 次"],
      ["超时预算",job.timeout_s + " 秒"],["上次作业",job.previous_job],["退出码",job.exit_code],["运行信息",job.message],
      ["任务目录",job.job_dir],["结果文件",job.result_path],["结果 SHA-256",job.result_sha256]
    ];
    const body = (p.task ? '<p>' + esc(p.task) + '</p>' : "") +
      '<dl class="kv">' + fields.filter(([,v]) => v != null).map(([k,v]) => '<div><dt>' + k + '</dt><dd>' + esc(String(v)) + '</dd></div>').join("") +
      '</dl><details class="section-space"><summary>任务输入</summary><pre class="job-json">' + esc(JSON.stringify(p,null,2)) + '</pre></details>';
    const hasNative = job.device && job.state === "completed" && job.run_id;
    const resultHref = job.device === 'branchline' ? '?run='+encodeURIComponent(job.run_id)+'#overview' :
      '?device='+encodeURIComponent(job.device)+'&amp;run='+encodeURIComponent(job.run_id)+'#device';
    ui.modal("作业详情",body + (hasNative ? '<p><a class="btn" href="' + resultHref + '">查看器件全波求解结果</a></p>' : ""));
  }

  async function nativeResult(ui, device, runId) {
    const page = epoch(), esc = ui.esc;
    if (!runId || !device) throw Error("缺少器件或归档编号。请从已完成的作业详情进入。");
    const base = "/api/devices/" + encodeURIComponent(device) + "/runs/" + encodeURIComponent(runId);
    const [catalog,result] = await Promise.all([ui.api("/api/devices"),ui.api(base)]);
    if (page !== current) return;
    const family = catalog.devices.find(d => d.device === device);
    const ring = device === "rat_race";
    const labels = {excess_il_db:"额外插入损耗 / dB", return_loss_db:"回波损耗 / dB", isolation_db:"输出隔离 / dB",
      split_ratio_error_db:"功分比误差 / dB", phase_imbalance_deg:"同相输出相位误差 / °", fbw_pct:"相对带宽 / %",
      reflection_db:"端口反射 / dB", excess_loss_db:"额外损耗 / dB", imbalance_db:"输出幅度不平衡 / dB",
      phase_error_deg:"同相输出相位误差 / °"};
    if (ring) Object.assign(labels, {reflection_db:"端口反射 / dB", isolation_db:"隔离端口传输 / dB",
      difference_split_error_db:"差端分配误差 / dB", sum_split_error_db:"和端分配误差 / dB",
      difference_imbalance_db:"差端幅度不平衡 / dB", sum_imbalance_db:"和端幅度不平衡 / dB",
      difference_phase_error_deg:"差端反相误差 / °", sum_phase_error_deg:"和端同相误差 / °"});
    const metrics = Array.isArray(result.metrics) ? result.metrics
      : Object.entries(result.metrics).map(([metric, row]) => ({metric, status:row.passed ? "PASS" : "FAIL", role:"hard", ...row}));
    const detailed = metrics.some(row => Number.isFinite(row.frequency_ghz) || row.channel);
    const band = result.band_ghz || family.native_band_ghz;
    const files = result.artifacts || Object.fromEntries(["model", "touchstone"].map(key =>
      [key, {path:result[key + "_path"], sha256:result[key + "_sha256"]}]));
    const artifacts = [["model","HFSS 工程"],["touchstone","原生导出 S" + family.ports + "P"]];
    if (files.acceptance) artifacts.push(["acceptance","离散验收 S" + family.ports + "P"]);
    const rows = metrics.map(m => {
      const limit = (m.direction === "higher_is_better" ? "≥ " : "≤ ") + m.limit;
      const cells = [labels[m.metric] || m.metric,m.role === "hard" ? "硬约束" : "软目标",limit,
        Number.isFinite(m.value) ? Number(m.value.toFixed(4)) : "—"];
      if (detailed) cells.push(m.frequency_ghz ?? "—", m.channel ?? "—");
      cells.push(({PASS:"达标", FAIL:"超限"})[m.status] || m.status);
      return '<tr>' + cells.map(x => '<td>' + esc(x) + '</td>').join('') + '</tr>';
    }).join("");
    ui.main.innerHTML = ui.header(family.name + "求解结果", runId + " · " + band.join("–") + " GHz",
      '<a class="btn" href="#jobs">返回任务队列</a>') + '<section class="card"><div class="card-header"><h2>' +
      (result.passed ? '硬约束全部通过' : '存在未通过的硬约束') + '</h2></div><div class="table-wrap"><table><thead><tr>' +
      '<th>指标</th><th>属性</th><th>目标</th><th>结果</th>' + (detailed ? '<th>最差频点 / GHz</th><th>通道</th>' : '') +
      '<th>判定</th></tr></thead><tbody>' + rows +
      '</tbody></table></div></section><div class="evidence"><strong>同次全波求解证据</strong><span class="path-base">' +
      esc("runs/rf_agent/" + device + "/" + runId + "/") + '</span><span class="evidence-links">' +
      artifacts.map(([key,label]) => {
        const a = files[key], file = a.path.split(/[\\/]/).pop();
        return '<a href="' + base + '/files/' + key + '" title="' + esc(a.path + ' · SHA-256 ' + a.sha256) +
          '" download>' + ui.icon("download") + esc(label + ' · ' + file) + '</a>';
      }).join('') + '</span></div>';
  }
  function jobs(ui) {
    const page = epoch(), main = ui.main;
    main.innerHTML = ui.header("任务队列","查看本机的建模、设计与修正任务。",'<button class="btn" id="queue-refresh">' + ui.icon("refresh") +
      '刷新</button><button class="btn" id="queue-new">' + ui.icon("plus") + '从模板提交</button>') +
      '<section class="card"><div class="card-header"><div class="card-title">' + ui.icon("queue") + '<h2>作业记录</h2></div>' +
      '<span class="minor" id="job-count"></span></div><div id="job-list" class="table-wrap"><p class="loading">正在读取作业…</p></div></section>';
    main.setAttribute("aria-busy","false");
    const list = main.querySelector("#job-list"), refresh = main.querySelector("#queue-refresh");
    let previous = null, detailRequest = 0;
    async function load() {
      clearTimeout(timer);
      if (page !== current) return;
      refresh.disabled = true;
      let active = false;
      try {
        const data = await ui.api("/api/jobs");
        if (page !== current) return;
        const rows = data.jobs.slice().reverse();
        active = rows.some(x => x.state === "running" || x.state === "queued");
        const rendered = rows.length ? '<table><thead><tr><th>作业编号</th><th>工作流</th><th>基线案例</th><th>状态</th><th>提交时间</th></tr></thead><tbody>' +
          rows.map(j => '<tr class="job-row" data-job="' + ui.esc(j.id) + '"><td><button type="button" class="link-btn" aria-label="查看作业 ' +
            ui.esc(j.id) + '">' + ui.esc(j.id) + '</button></td><td>' + ui.esc(kinds[j.kind] || j.kind) + '</td><td class="mono">' +
            ui.esc(j.payload?.baseline_run_id || "—") + '</td><td>' + jobChip(ui,j.state) + '</td><td class="mono">' + date(j.submitted) + '</td></tr>').join("") +
          '</tbody></table>' : '<div class="empty">还没有任务。点击「新建设计」可以提交第一个本机作业。</div>';
        if (rendered !== previous) { list.innerHTML = rendered; previous = rendered; }
        main.querySelector("#job-count").textContent = rows.length + " 个作业";
      } catch (e) {
        if (page === current) { previous = null; list.innerHTML = '<div class="error-block" role="alert">队列读取失败 · ' + ui.esc(e.message) + '</div>'; }
      } finally {
        if (page === current) { refresh.disabled = false; timer = setTimeout(load, active ? 4500 : 20000); }
      }
    }
    list.addEventListener("click", async e => {
      const row = e.target.closest("[data-job]");
      if (!row) return;
      const request = ++detailRequest;
      try {
        const record = await ui.api("/api/jobs/" + encodeURIComponent(row.dataset.job));
        if (page === current && request === detailRequest) detail(ui,record);
      } catch (error) {
        if (page === current && request === detailRequest) ui.notify("作业读取失败 · " + error.message);
      }
    });
    main.querySelector("#queue-new").addEventListener("click", () => ui.openDesign());
    refresh.addEventListener("click",load);
    return load();
  }
  window.RFSecondary = Object.freeze({ knowledge, jobs, nativeResult, leave });
})();
