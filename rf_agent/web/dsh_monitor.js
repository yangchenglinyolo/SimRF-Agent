(() => {
  'use strict';

  let timer = null;
  let active = false;
  let autoPoll = true;
  let selectedSessionId = '';
  let lastSnapshotKey = '';

  const pretty = value => {
    if (typeof value === 'string') return value;
    try { return JSON.stringify(value, null, 2); } catch { return String(value); }
  };

  function badgeClass(status) {
    const s = String(status || '').toUpperCase();
    if (['PASS', 'VALID_PASS', 'COMPLETED', 'TRUE', 'SUPPORTED'].includes(s)) return 'chip';
    if (['FAIL', 'INVALID_FAIL', 'VALID_FAIL', 'FAILED', 'CONTRADICTED', 'ERROR'].includes(s)) return 'chip warn';
    return 'chip neutral';
  }

  function renderDeviceMatrix(m4, esc) {
    const devices = m4?.devices || [];
    if (!devices.length) return '<p class="empty">暂无 M4 器件记录。</p>';
    return `
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>器件 ID</th><th>端口</th><th>频段 GHz</th><th>HFSS 复现</th>
              <th>ΔS / 收敛</th><th>PVS</th><th>M1 门禁 (Model / Phys / Spec)</th><th>M4 3D 审计</th>
            </tr>
          </thead>
          <tbody>
            ${devices.map(d => {
              const m1 = d.m1 || {};
              const m1Text = m1.gate_verdict
                ? `${m1.gate_verdict} (${m1.model_validity || '?'}/${m1.physical_consistency || '?'}/${m1.spec_compliance || '?'})`
                : '待检';
              const a3Badge = d.audit_3d_passed === true
                ? '<span class="chip">PASS</span>'
                : d.audit_3d_passed === false
                  ? '<span class="chip warn">FAIL</span>'
                  : '<span class="chip neutral">UNKNOWN</span>';
              const thumbs = (d.audit_images || []).map(img =>
                `<a href="${esc(img.url)}" target="_blank" class="dsh-thumb-link">${esc(img.filename.includes('iso') ? '等轴测' : img.filename.includes('side') ? '侧视图' : '俯视图')}</a>`
              ).join(' ');
              return `
                <tr>
                  <td><strong>${esc(d.device_id)}</strong><br><small class="muted">${esc(d.title)}</small></td>
                  <td class="mono">${esc(d.n_ports)}P</td>
                  <td class="mono">${esc((d.target_band_ghz || []).join('–'))}</td>
                  <td><span class="${d.reproduced ? 'chip' : 'chip neutral'}">${d.reproduced ? 'SOLVED' : 'PENDING'}</span></td>
                  <td class="mono">${d.delta_s != null ? Number(d.delta_s).toFixed(4) : '—'} / ${d.converged ? 'YES' : 'NO'}</td>
                  <td class="mono">${d.pvs != null ? Number(d.pvs).toFixed(4) : '—'}</td>
                  <td><span class="${badgeClass(m1.gate_verdict)}">${esc(m1Text)}</span></td>
                  <td>${a3Badge} ${thumbs}</td>
                </tr>`;
            }).join('')}
          </tbody>
        </table>
      </div>
      <p class="tagline">范围说明：已严格排除 4 款阵列器件（${esc((m4?.excluded_array_devices || []).join(', '))}）。</p>
    `;
  }

  function renderModelCompare(compare, esc) {
    const rows = compare?.rows || [];
    if (!rows.length) {
      return '<p class="muted" style="padding:0 20px 16px;">三模型（auto/deepseek-v4.1-flash、auto/gpt-6.2-sol、auto/glm-5.3-flash）对照实验将在器件归档后陆续写入。</p>';
    }
    return `
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>器件</th><th>模型</th><th>M1 门禁判定</th><th>M2 未消除假设数</th><th>M3 原子声明审计</th><th>会话 ID</th>
            </tr>
          </thead>
          <tbody>
            ${rows.map(r => `
              <tr>
                <td class="mono">${esc(r.device_id)}</td>
                <td><span class="chip neutral mono">${esc(r.model)}</span></td>
                <td><span class="${badgeClass(r.m1_verdict)}">${esc(r.m1_verdict)}</span></td>
                <td class="mono">${esc(r.unresolved_count ?? '—')}</td>
                <td class="mono">${esc(pretty(r.m3_counts || r.status || '—'))}</td>
                <td class="mono"><button class="link-btn" data-pick-session="${esc(r.session_id)}">${esc(r.session_id)}</button></td>
              </tr>`).join('')}
          </tbody>
        </table>
      </div>`;
  }

  function renderStream(sessionData, esc) {
    if (!sessionData) return '<p class="empty">暂无 DSH 会话，启动任务后将实时显示所有提示词、思考与工具调用输出。</p>';
    const meta = sessionData.meta || {};
    const events = sessionData.events || [];
    const headerBar = `
      <div class="dsh-session-meta">
        <span><strong>会话</strong> <code class="mono">${esc(sessionData.session_id)}</code></span>
        <span><strong>模型</strong> <span class="chip">${esc(meta.model || 'default')}</span></span>
        ${meta.device_id ? `<span><strong>器件</strong> <code class="mono">${esc(meta.device_id)}</code></span>` : ''}
        <span><strong>状态</strong> <span class="${badgeClass(meta.status)}">${esc(meta.status || 'running')}</span></span>
        ${meta.job_id ? `<span><strong>HFSS 作业</strong> <code class="mono">${esc(meta.job_id)} (${esc(meta.job_state || 'queued')})</code></span>` : ''}
      </div>`;
    if (!events.length) return headerBar + '<p class="empty">等待 DSH 首条输出…</p>';
    const itemsHtml = events.map(ev => {
      if (ev.kind === 'director_prompt') {
        return `<article class="dsh-msg dsh-director">
          <header><strong>指挥指令 -> DSH</strong><span class="chip neutral mono">${esc(ev.model || meta.model || '')}</span>${ev.timestamp ? `<small class="mono">${esc(ev.timestamp)}</small>` : ''}</header>
          <pre class="dsh-pre">${esc(ev.prompt)}</pre>
        </article>`;
      }
      if (ev.kind === 'thinking') {
        return `<details class="dsh-msg dsh-thinking" data-ev-seq="${esc(ev.seq)}">
          <summary>DSH 思考过程 (${ev.text.length} 字)</summary>
          <pre class="dsh-pre">${esc(ev.text)}</pre>
        </details>`;
      }
      if (ev.kind === 'tool_call') {
        return `<details class="dsh-msg dsh-tool-call" data-ev-seq="${esc(ev.seq)}">
          <summary><strong>DSH 调用工具</strong> · <code class="mono">${esc(ev.tool)}</code> <small class="mono">${esc(ev.call_id || '')}</small></summary>
          <pre class="dsh-pre">${esc(pretty(ev.input))}</pre>
        </details>`;
      }
      if (ev.kind === 'tool_result') {
        const ok = ev.status === 'completed';
        return `<details class="dsh-msg dsh-tool-result" data-ev-seq="${esc(ev.seq)}">
          <summary><strong>工具返回</strong> · <span class="${ok ? 'chip' : 'chip warn'}">${esc(ev.status || 'done')}</span> <small class="mono">${esc(ev.call_id || '')}</small></summary>
          <pre class="dsh-pre">${esc(pretty(ev.result))}</pre>
        </details>`;
      }
      if (ev.kind === 'assistant_text' || ev.kind === 'final') {
        return `<article class="dsh-msg dsh-assistant">
          <header><strong>${ev.kind === 'final' ? 'DSH 最终答复' : 'DSH 输出消息'}</strong>${ev.reason ? `<span class="chip mono">${esc(ev.reason.kind || '')}</span>` : ''}</header>
          <div class="dsh-text">${esc(ev.text)}</div>
        </article>`;
      }
      if (ev.kind === 'hfss_job') {
        return `<article class="dsh-msg dsh-job">
          <header><strong>HFSS 后台求解状态</strong> <code class="mono">${esc(ev.job_id || '')}</code> <span class="${badgeClass(ev.state)}">${esc(ev.state)}</span></header>
          <div class="dsh-text">${esc(ev.detail)}</div>
        </article>`;
      }
      if (ev.kind === 'director_audit') {
        return `<article class="dsh-msg ${ev.passed ? 'dsh-audit-pass' : 'dsh-audit-fail'}">
          <header><strong>独立核验结论 · ${esc(ev.device_id || '')}</strong> <span class="${ev.passed ? 'chip' : 'chip warn'}">${ev.passed ? 'AUDIT PASS' : 'NEEDS FIX'}</span></header>
          <div class="dsh-text">${esc(ev.summary)}</div>
          ${ev.data ? `<details><summary>核验细节 JSON</summary><pre class="dsh-pre">${esc(pretty(ev.data))}</pre></details>` : ''}
        </article>`;
      }
      if (ev.kind === 'status') {
        return `<div class="dsh-status-line mono">[Turn ${esc(ev.turn ?? '')}] ${esc(ev.phase)} ${ev.reason ? esc(pretty(ev.reason)) : ''}</div>`;
      }
      return '';
    }).join('');
    return `${headerBar}<div class="dsh-timeline" id="dsh-timeline">${itemsHtml}</div>`;
  }

  async function refresh(ui, force = false) {
    if (!active) return;
    const esc = ui.esc;
    try {
      const [sessList, m4] = await Promise.all([ui.api('/api/dsh/sessions'), ui.api('/api/m4/status')]);
      const sessions = sessList.sessions || [];
      if (!selectedSessionId || !sessions.some(s => s.session_id === selectedSessionId)) {
        selectedSessionId = sessions[0]?.session_id || '';
      }
      let sessionData = null;
      if (selectedSessionId) {
        sessionData = await ui.api('/api/dsh/sessions/' + encodeURIComponent(selectedSessionId));
      }
      const key = JSON.stringify({
        s: sessions.map(x => [x.session_id, x.status, x.job_state, x.event_count]),
        sel: selectedSessionId,
        evLen: sessionData?.events?.length || 0,
        lastSeq: sessionData?.events?.slice(-1)?.[0] || null,
        dev: (m4?.devices || []).map(d => [d.device_id, d.reproduced, d.audit_3d_passed, d.m1?.gate_verdict]),
        cmpLen: m4?.compare?.rows?.length || 0,
      });
      if (!force && key === lastSnapshotKey) return;
      lastSnapshotKey = key;

      const openIds = new Set();
      document.querySelectorAll('#dsh-timeline details[open]').forEach(el => {
        if (el.dataset.evSeq) openIds.add(el.dataset.evSeq);
      });
      const prevTl = document.querySelector('#dsh-timeline');
      const wasNearBottom = !prevTl || (prevTl.scrollHeight - prevTl.scrollTop - prevTl.clientHeight < 60);

      const body = document.querySelector('#dsh-monitor-root');
      if (!body) return;
      body.innerHTML = `
        <div class="dsh-grid">
          <section class="card">
            <div class="card-header">
              <div class="card-title">${ui.icon('list')}<h2>DSH 会话列表 (${sessions.length})</h2></div>
              <button class="btn" id="dsh-toggle-poll">${autoPoll ? '暂停自动刷新 (1.5s)' : '恢复自动刷新'}</button>
            </div>
            <div class="dsh-session-list">
              ${sessions.map(s => `
                <button class="dsh-session-item ${s.session_id === selectedSessionId ? 'selected' : ''}" data-pick-session="${esc(s.session_id)}">
                  <div class="dsh-session-top">
                    <strong class="mono">${esc(s.session_id)}</strong>
                    <span class="${badgeClass(s.status)}">${esc(s.status)}</span>
                  </div>
                  <div class="dsh-session-sub">
                    <span>${esc(s.model)}</span> · <span>${esc(s.device_id || 'general')}</span> · <span>${esc(s.tool_calls_count)} 次工具</span>
                  </div>
                </button>`).join('') || '<p class="empty">尚无会话</p>'}
            </div>
          </section>
          <section class="card">
            <div class="card-header">
              <div class="card-title">${ui.icon('chat')}<h2>实时指挥消息与 DSH 工具输出</h2></div>
              <span class="minor mono">${autoPoll ? 'LIVE POLLING 1.5s' : 'PAUSED'}</span>
            </div>
            ${renderStream(sessionData, esc)}
          </section>
        </div>
        <section class="card section-space">
          <div class="card-header">
            <div class="card-title">${ui.icon('dashboard')}<h2>7 款非阵列 v4 器件 M1–M4 全波复现与 3D 审计看板</h2></div>
            <span class="minor mono">NON-ARRAY PORTFOLIO · 7 DEVICES</span>
          </div>
          ${renderDeviceMatrix(m4, esc)}
        </section>
        <section class="card section-space">
          <div class="card-header">
            <div class="card-title">${ui.icon('pulse')}<h2>三模型 M1–M3 对照记录 (DeepSeek V4.1 Flash / GPT-6.2 Sol / GLM-5.3-Flash)</h2></div>
          </div>
          ${renderModelCompare(m4?.compare, esc)}
        </section>`;

      const tl = document.querySelector('#dsh-timeline');
      if (tl) {
        tl.querySelectorAll('details[data-ev-seq]').forEach(el => {
          if (openIds.has(el.dataset.evSeq)) el.setAttribute('open', '');
        });
        if (wasNearBottom) tl.scrollTop = tl.scrollHeight;
      }
    } catch (err) {
      const body = document.querySelector('#dsh-monitor-root');
      if (body && !body.innerHTML) body.innerHTML = `<div class="error-block">${ui.esc(err.message)}</div>`;
    }
  }

  window.RFDshMonitor = {
    async open(ui) {
      active = true;
      lastSnapshotKey = '';
      ui.main.innerHTML = ui.header(
        'DSH 实时对话与 M1–M4 审计台',
        '实时查看下发给 Stock DSH 的全部指令、DSH 思考/工具调用/输出结果，以及 7 款非阵列器件全波验收与三模型对照进度。',
        '<button class="btn primary" id="dsh-refresh-now">立即刷新</button>'
      ) + '<div id="dsh-monitor-root"><div class="loading">正在载入 DSH 会话与 M4 状态…</div></div>';

      ui.main.onclick = event => {
        const pick = event.target.closest('[data-pick-session]');
        if (pick) {
          selectedSessionId = pick.dataset.pickSession;
          lastSnapshotKey = '';
          refresh(ui, true);
          return;
        }
        if (event.target.id === 'dsh-toggle-poll') {
          autoPoll = !autoPoll;
          lastSnapshotKey = '';
          refresh(ui, true);
        } else if (event.target.id === 'dsh-refresh-now') {
          lastSnapshotKey = '';
          refresh(ui, true);
        }
      };

      await refresh(ui, true);
      clearInterval(timer);
      timer = setInterval(() => { if (active && autoPoll) refresh(ui, false); }, 1500);
    },
    leave() {
      active = false;
      clearInterval(timer);
      timer = null;
    },
  };
})();
