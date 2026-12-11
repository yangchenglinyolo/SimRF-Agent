(() => {
  "use strict";

  const dimensions = [
    ["arm_length_mm", "支臂长度"],
    ["series_width_mm", "串联臂宽"],
    ["shunt_width_mm", "并联臂宽"],
    ["feed_width_mm", "馈线宽度"],
    ["feed_length_mm", "馈线长度"]
  ];
  const priorities = {
    match: "优先改善匹配和隔离",
    balance: "优先改善幅度平衡和正交相位"
  };

  window.openRFSubmission = function (ui, run, runs) {
    const esc = ui.esc;
    const geometry = run?.geometry;
    const cases = (runs || []).map(item =>
      `<option value="${esc(item.id)}" ${item.id === run?.id ? "selected" : ""}>${esc(item.id)}</option>`
    ).join("");
    const selectBase = (includeSeed) => `<label class="field">起始工程
      <select name="baseline" ${includeSeed ? "" : "required"}>
        ${cases}${includeSeed ? '<option value="">新建参考几何</option>' : ""}
      </select></label>`;
    const budget = `<label class="field">最大修正次数
      <input type="number" name="budget" min="0" step="1" value="1" required></label>`;
    const topology = "四端口微带分支线电桥";
    const band = (run?.band_ghz || [3.1, 3.9]).join("–") + " GHz";
    const substrate = geometry?.substrate?.name || "RO4350B";
    const scope = `${topology} · ${band} · ${substrate}`;
    const devices = ui.multiDevice ? ui.devices : [];
    const hasDevices = devices.length > 0;
    const native = devices.filter(d => d.device !== "branchline" && d.operations.includes("build"));
    ui.modal("新建任务", `<form id="rf-submit-form">
      ${hasDevices ? `<label class="field">器件<select name="device">${devices.map(d =>
        `<option value="${esc(d.device)}">${esc(d.name)} · ${esc(d.ports)} 端口</option>`).join("")}</select></label>` : ""}
      <p class="small-note" data-device-scope>${esc(scope)}</p>
      <label class="field">任务类型<select name="kind">
        ${ui.standaloneDesign ? '<option value="standalone">独立智能体 · 综合、建模与全波验证</option>' : ""}
        <option value="design">DSH 多角色设计</option>
        <option value="build" ${geometry ? "" : "disabled"}>参数化建模</option>
        <option value="repair" ${cases ? "" : "disabled"}>定向修正</option>
        ${native.map(d => `<option value="${esc(d.device)}">独立智能体 · ${esc(d.name)}全波验证</option>`).join("")}
        ${hasDevices ? '<option value="size">尺寸预览</option>' : ""}
      </select></label>
      ${hasDevices ? `<div data-kind="size" hidden><div class="field-pair">
        <label class="field">中心频率 / GHz<input type="number" name="f0" value="3.5" min="0.000001" step="any" required></label>
        <label class="field" data-load hidden>负载阻抗 / Ω<input type="number" name="load" value="100" min="0.000001" step="any" required></label>
        </div><p class="small-note">RO4350B · 板厚 0.762 mm · 参考阻抗 50 Ω。电路级预测，未经 HFSS 验证。</p>
        <div data-size-result aria-live="polite"></div></div>
      ${native.map(d => `<div data-kind="${esc(d.device)}" hidden>${budget}
        <p class="small-note">在固定频带 ${esc(d.native_band_ghz.join("–"))} GHz 创建 ${esc(d.ports)} 端口 HFSS 工程并按器件协议评价。另计一次初始求解。</p></div>`).join("")}` : ""}
      <div data-kind="standalone" hidden>
        <label class="field">用于综合初始几何的 HFSS 参考工程<select name="synthesis">
          ${runs.map(item => `<option value="${esc(item.id)}" ${item.id === 'baseline_002' ? 'selected' : ''}>${esc(item.id)}</option>`).join("")}
        </select></label>
        ${budget}
        <p class="small-note">创建新的 AEDT 工程，按全带约束决定是否修正。修正预算以外另计一次初始求解。</p>
      </div>
      <div data-kind="design">
        ${selectBase(true)}
        <label class="field">设计优先级<select name="priority">
          <option value="match">匹配与隔离</option><option value="balance">幅度平衡与正交相位</option>
        </select></label>
        ${budget}
        <label class="check-field"><input type="checkbox" name="knowledge">使用本地知识库支持规划</label>
      </div>
      <div data-kind="build" hidden>
        <p class="small-note">起始工程 ${esc(run?.id || "未选择")}，尺寸单位为 mm，栅格为 0.1 mm。</p>
        <div class="field-pair">${dimensions.map(([name, label]) =>
          `<label class="field">${label}<input type="number" name="${name}" value="${esc(geometry?.parameters[name] ?? "")}" min="0.1" max="45" step="0.1" required></label>`
        ).join("")}</div>
      </div>
      <div data-kind="repair" hidden>${selectBase(false)}${budget}
        <p class="small-note">修正次数设为 0 时，仅评价基准工程。</p>
      </div>
      <p class="small-note" data-queue-note>作业由本机队列执行。新建几何或验证修正时会调用 HFSS。</p>
      <div class="form-msg" role="alert"></div>
      <div class="dialog-actions"><button class="btn" type="button" data-cancel>取消</button>
        <button class="btn primary" type="submit">${ui.icon("play")}提交任务</button>
      </div></form>`);
    const form = document.getElementById("rf-submit-form");
    const kind = form.elements.kind;
    const device = form.elements.device;
    const message = form.querySelector(".form-msg");
    const submitButton = form.querySelector('[type="submit"]');
    const cancelButton = form.querySelector("[data-cancel]");

    function showKind() {
      for (const panel of form.querySelectorAll("[data-kind]")) {
        panel.hidden = panel.dataset.kind !== kind.value;
        for (const field of panel.querySelectorAll("input, select")) field.disabled = panel.hidden;
      }
      if (hasDevices) {
        const loadField = form.querySelector("[data-load]");
        loadField.hidden = device.value !== "quarter_wave_transformer";
        form.elements.load.disabled = kind.value !== "size" || loadField.hidden;
        form.querySelector("[data-queue-note]").hidden = kind.value === "size";
        submitButton.innerHTML = kind.value === "size" ? "计算候选尺寸" : ui.icon("play") + "提交任务";
      }
      message.textContent = "";
    }
    function selectDevice() {
      const selected = devices.find(d => d.device === device.value);
      const band = selected.native_band_ghz;
      form.querySelector("[data-device-scope]").textContent = band
        ? "原生 HFSS 模板 · " + band.join("–") + " GHz · RO4350B"
        : "仅支持尺寸预览 · 此拓扑尚未接入原生 HFSS 求解";
      for (const option of kind.options) {
        const allowed = option.value === "size" || (native.some(d => d.device === option.value)
          ? device.value === option.value : device.value === "branchline");
        option.hidden = !allowed;
        option.disabled = !allowed || (option.value === "build" && !geometry)
          || (option.value === "repair" && !cases);
      }
      if (kind.selectedOptions[0]?.disabled) kind.value = [...kind.options].find(o => !o.disabled).value;
      form.querySelector("[data-size-result]").replaceChildren();
      showKind();
    }
    kind.addEventListener("change", showKind);
    device?.addEventListener("change", selectDevice);
    form.addEventListener("input", () => {
      message.textContent = "";
      form.querySelector("[data-size-result]")?.replaceChildren();
    });
    cancelButton.addEventListener("click", () => ui.closeModal());
    if (hasDevices) selectDevice(); else showKind();

    function payloadFor(data) {
      if (kind.value === "build") {
        const parameters = {};
        for (const [name, label] of dimensions) {
          const value = Number(data.get(name));
          if (!Number.isFinite(value) || value <= 0 || value > 45 || !Number.isInteger(value * 10)) {
            throw new Error(label + "应在 0.1–45 mm 之间并落在 0.1 mm 栅格上。");
          }
          parameters[name] = value;
        }
        const {arm_length_mm, series_width_mm, shunt_width_mm, feed_width_mm, feed_length_mm} = parameters;
        if (arm_length_mm <= 2 * Math.max(series_width_mm, shunt_width_mm, feed_width_mm)) {
          throw new Error("支臂长度须大于最大线宽的两倍，以分隔支臂和输出端口。");
        }
        if (feed_length_mm <= shunt_width_mm / 2) {
          throw new Error("馈线长度须大于并联臂宽的一半，使馈线端点伸出连接处。");
        }
        return {ir: {design_id: run.design_id, revision: geometry.revision + 1,
          topology: geometry.topology, units: "mm", parameters}};
      }
      const count = Number(data.get("budget"));
      if (!Number.isSafeInteger(count) || count < 0) throw new Error("修正次数须为非负整数。");
      const payload = {max_repairs: count};
      if (native.some(d => d.device === kind.value)) return payload;
      if (kind.value === "standalone") return {...payload, synthesis_run_id: data.get("synthesis")};
      const baseline = data.get("baseline");
      if (baseline) payload.baseline_run_id = baseline;
      if (kind.value === "design") {
        payload.task = `设计并验证${scope.replaceAll(" · ", "，")}，${priorities[data.get("priority")]}。`;
        payload.knowledge = data.has("knowledge");
      } else if (!baseline) {
        throw new Error("请选择已注册的起始工程。");
      }
      return payload;
    }

    let pending = false;
    form.addEventListener("submit", async event => {
      event.preventDefault();
      if (pending || !form.reportValidity()) return;
      try {
        const data = new FormData(form);
        pending = true;
        submitButton.disabled = cancelButton.disabled = kind.disabled = true;
        if (device) device.disabled = true;
        if (kind.value === "size") {
          const args = {device: data.get("device"), f0_ghz: Number(data.get("f0"))};
          if (data.has("load")) args.load_ohm = Number(data.get("load"));
          message.textContent = "正在计算候选尺寸…";
          const report = await ui.api("/api/size", args);
          if (Number(form.elements.f0.value) === args.f0_ghz &&
              (args.load_ohm == null || Number(form.elements.load.value) === args.load_ohm)) {
            showSize(report);
          }
          message.textContent = "";
          return;
        }
        const payload = payloadFor(data);
        message.textContent = "正在提交到本机队列…";
        const job = await ui.api("/api/jobs", {kind: kind.value, payload});
        if (!job?.id) throw new Error("服务未返回作业编号。请到任务队列核对提交记录。");
        ui.closeModal();
        ui.notify("已提交作业 " + job.id);
        ui.setRoute("jobs");
      } catch (error) {
        message.textContent = error.message || "提交失败，请查看本地服务状态。";
      } finally {
        pending = false;
        if (device) device.disabled = false;
        submitButton.disabled = cancelButton.disabled = kind.disabled = false;
      }
    });

    function showSize(report) {
      const rows = [];
      const add = (name, value) => {
        if (Number.isFinite(value)) rows.push([name, Number(value.toFixed(3))]);
      };
      if (report.geometry_ir) {
        const labels = Object.fromEntries(dimensions);
        Object.assign(labels, {w50_mm:"馈线宽度", w70_mm:"分支宽度", arm_end_x_mm:"分支终点 X", ysep_mm:"分支中心偏移",
          radius_mm:"环中心线半径",ring_width_mm:"环线宽度",branch_width_mm:"功分支路宽度",
          stage1_arm_length_mm:"一级支路中心线长度",stage2_arm_length_mm:"二级支路中心线长度"});
        for (const [key,value] of Object.entries(report.geometry_ir.parameters)) {
          if (key.endsWith("_mm")) add(labels[key] || key, value);
        }
      } else if (report.device === "branchline") {
        for (const [key,label] of [["series","串联臂"],["shunt","并联臂"]]) {
          add(label + "宽度", report.arms[key].width_mm);
          add(label + "理论四分之一波长", report.arms[key].quarter_wave_mm);
        }
      } else if (report.device === "wilkinson" || report.device === "wilkinson_1to4") {
        add("馈线宽度", report.feed.width_mm); add("分支宽度", report.branch.width_mm);
        add("分支理论中心线长", report.quarter_wave_centerline_mm);
      } else if (report.device === "rat_race") {
        add("环线宽度", report.ring.width_mm); add("环中心线半径", report.centerline_radius_mm);
        add("馈线宽度", report.feed.width_mm);
      } else {
        add("变换段宽度", report.section.width_mm); add("变换段长度", report.section_length_mm);
      }
      form.querySelector("[data-size-result]").innerHTML = '<p><b>候选尺寸 / mm</b></p><dl class="kv">' +
        rows.map(([name,value]) => '<div><dt>' + esc(name) + '</dt><dd>' + esc(value) + '</dd></div>').join('') +
        '</dl><p class="small-note">' + (report.native_template_matches_inputs ? '当前频点与原生模板一致。' : '当前输入仅用于尺寸综合。') +
        '</p><details><summary>完整尺寸工作表</summary><pre class="job-json">' + esc(JSON.stringify(report,null,2)) + '</pre></details>';
    }
  };
})();
