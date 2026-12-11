(() => {
  'use strict';

  const storageKey = 'rf-workbench-conversation-v1';
  const newChat = () => ({
    id: crypto.randomUUID(), state: null, turns: [], draft: '', plan: null,
    candidate: null, geometry: null, job: null, jobGeometry: null, systemPlan: null,
    feedback: null, research: null,
  });
  const starters = [
    {icon: 'box', title: '设计一分四功分器', text: '我想设计一个 2.45 GHz 的一分四功分器，四路等幅同相。'},
    {icon: 'sliders', title: '设计带通滤波器', text: '我想做一个中心频率 2.45 GHz 的带通滤波器，先讨论结构、带宽和尺寸。'},
    {icon: 'pulse', title: '设计正交电桥', text: '我想设计一个四端口正交电桥，请先根据工作频率和叠层帮我确定方案。'},
  ];
  const devices = {
    branchline: '90° 分支线电桥',
    wilkinson: 'Wilkinson 两路等分功分器',
    wilkinson_1to4: '一分四 Wilkinson 功分器',
    rat_race: '180° 环形电桥',
    quarter_wave_transformer: '四分之一波阻抗变换器',
  };
  const dimensionLabels = {
    w50_mm: '馈线宽度', w70_mm: '支路宽度', arm_end_x_mm: '支路终点横坐标',
    ysep_mm: '支路纵向偏移', radius_mm: '中心线半径', ring_width_mm: '环宽',
    feed_width_mm: '馈线宽度', feed_length_mm: '馈线长度', series_width_mm: '串联臂宽',
    shunt_width_mm: '并联臂宽', arm_length_mm: '支臂长度',
    section_length_mm: '变换段长度', width_mm: '变换段宽度',
    branch_width_mm: '功分支路宽度', stage1_arm_length_mm: '一级支路中心线长度',
    stage2_arm_length_mm: '二级支路中心线长度',
  };
  const jobStates = {
    queued: '等待执行', running: '运行中', completed: '已完成',
    failed: '执行失败', interrupted: '已中断', timed_out: '已超时',
  };

  let chat;
  try { chat = JSON.parse(sessionStorage.getItem(storageKey)); } catch {}
  chat = chat && Array.isArray(chat.turns) && typeof chat.id === 'string'
    ? {...newChat(), ...chat}
    : newChat();
  let view = null;
  let incoming = null;
  let timer;

  function persist() {
    try { sessionStorage.setItem(storageKey, JSON.stringify(chat)); } catch {}
  }
  function leave() {
    clearTimeout(timer);
    view = null;
  }
  function replyText(text, esc) {
    return esc(text).replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>');
  }
  function engineeringValue(value, unit = '') {
    if (value === null || value === undefined || value === '') return '';
    if (typeof value === 'object') {
      return Array.isArray(value)
        ? value.filter(part => typeof part !== 'object').join(' / ')
        : Object.values(value).filter(part => typeof part !== 'object').join(' · ');
    }
    return String(value) + unit;
  }
  function summaryRows(rows, esc) {
    return rows.filter(([, value]) => value !== '').map(([name, value]) =>
      '<div><dt>' + esc(name) + '</dt><dd>' + esc(value) + '</dd></div>').join('');
  }
  function notes(items, label, esc) {
    if (!Array.isArray(items) || !items.length) return '';
    const entries = items.map(item => typeof item === 'string'
      ? item
      : engineeringValue(item?.text || item?.question || item?.title || item));
    const content = entries.filter(Boolean).map(item => '<li>' + esc(item) + '</li>').join('');
    return content ? '<div class="design-notes"><h4>' + esc(label) + '</h4><ul>' + content + '</ul></div>' : '';
  }
  function architectureChoices(systemPlan, esc) {
    if (!Array.isArray(systemPlan?.architectures) || !systemPlan.architectures.length) return '';
    const choices = systemPlan.architectures.map(item =>
      '<li><code>' + esc(item.architecture_id) + '</code> · ' +
      (item.structural_status === 'VALID' ? '连接结构检查通过' : '待检查连接结构') +
      '</li>').join('');
    return '<details class="design-notes"><summary>候选架构</summary><ul>' + choices + '</ul></details>';
  }
  function proposal(esc, icon) {
    const candidate = chat.candidate, geometry = chat.geometry, plan = chat.plan;
    if (!candidate && !plan) {
      return '<div class="design-empty"><p>提出设计需求后，可以在这里查看规格、候选几何和求解结果。</p></div>';
    }
    const device = candidate?.device;
    const title = candidate?.name || devices[device] || plan?.title || '当前器件';
    const specifications = summaryRows([
      ['工作频率', engineeringValue(candidate?.f0_ghz ?? plan?.frequency_ghz, ' GHz')],
      ['参考阻抗', engineeringValue(candidate?.reference_ohm, ' Ω')],
      ['端口', engineeringValue(plan?.port_count ?? candidate?.ports ??
        (candidate?.port_roles ? Object.keys(candidate.port_roles).length : null))],
      ['拓扑', engineeringValue(plan?.topology)],
      ['叠层', engineeringValue(plan?.stackup || (candidate?.stack
        ? [candidate.stack.material === 'unspecified' ? '未指定板材' : candidate.stack.material?.toUpperCase(),
          engineeringValue(candidate.stack.height_mm, ' mm'),
          candidate.stack.er ? 'εr ' + candidate.stack.er : ''].filter(Boolean).join(' · ')
        : ''))],
    ], esc);
    const dimensions = geometry?.parameters || (candidate?.section
      ? {section_length_mm: candidate.section_length_mm, width_mm: candidate.section.width_mm}
      : {});
    const values = summaryRows(Object.entries(dimensions).filter(([name]) => name.endsWith('_mm'))
      .map(([name, value]) => [dimensionLabels[name] || name, engineeringValue(value, ' mm')]), esc);
    const detail = candidate
      ? '<details class="design-dimensions"><summary>' + icon('list') + (geometry ? '几何参数 JSON' : '查看尺寸计算') + '</summary>' +
        '<pre class="job-json">' + esc(JSON.stringify(geometry || candidate, null, 2)) + '</pre></details>'
      : '';
    return '<div class="design-current"><div class="design-title"><h3>' + esc(title) + '</h3></div>' +
      (specifications ? '<dl class="design-specs">' + specifications + '</dl>' : '') +
      (values ? '<dl class="design-specs design-dimensions">' + values + '</dl>' : '') +
      notes(plan?.steps, '设计步骤', esc) + notes(plan?.questions, '待确认', esc) +
      architectureChoices(chat.systemPlan, esc) +
      (candidate ? '<p class="design-caveat">' + esc(candidate.notice || '电路级预测，未经 HFSS 验证') + '</p>' : '') +
      detail + '</div>';
  }
  function priorJob() {
    return Boolean(chat.jobGeometry && chat.jobGeometry !== JSON.stringify(chat.geometry));
  }
  function workflow(icon) {
    const job = priorJob() ? null : chat.job;
    const archived = Boolean(job?.state === 'completed' && job?.run_id);
    const stages = [
      ['尺寸与参数', chat.candidate ? '已生成候选' : '待生成', Boolean(chat.candidate)],
      ['原生几何自检', archived ? '已归档' : job?.state === 'running' ? '等待核验' : '待建模', archived],
      ['HFSS 求解与验收', archived ? '可查看结果'
        : job?.state === 'completed' ? '核验归档中' : jobStates[job?.state] || '未提交', archived],
    ];
    return '<ol class="workflow" aria-label="设计进度">' + stages.map(([label, status, ready]) =>
      '<li>' + icon(ready ? 'check' : 'clock') + '<span>' + label + '</span><small>' + status +
      '</small></li>').join('') + '</ol>';
  }
  function archiveLink(device, runId) {
    if (!device || !runId) return '';
    return device === 'branchline'
      ? '?run=' + encodeURIComponent(runId) + '#overview'
      : '?device=' + encodeURIComponent(device) + '&amp;run=' + encodeURIComponent(runId) + '#device';
  }
  function renderJob(esc, icon) {
    const job = chat.job;
    if (!job) return '';
    const oldGeometry = priorJob();
    const link = job.state === 'completed' ? archiveLink(job.device, job.run_id) : '';
    const detail = job.delivery_passed === true ? ' · 验收通过' : job.delivery_passed === false ? ' · 有待达标项' : '';
    const tone = job.delivery_passed === true ? 'verified' :
      ['queued', 'running'].includes(job.state) ? 'progress' : 'notice';
    return '<section class="chat-job"><div class="job-header"><h3>' + (oldGeometry ? '上一版 HFSS 作业' : 'HFSS 作业') +
      '</h3><span class="job-phase ' + tone + '">' + esc(jobStates[job.state] || job.state) + esc(detail) +
      '</span></div><p class="mono job-id">' + esc(job.id) + '</p>' +
      (job.message ? '<p class="job-message">' + esc(job.message) + '</p>' : '') +
      '<a class="job-open" href="' + (link || '#jobs') + '">' +
      (link ? '打开工程与验收结果' : '查看任务队列') + icon('arrow') + '</a></section>';
  }
  function feedbackEvidence(esc, icon) {
    const feedback = chat.feedback;
    const link = archiveLink(feedback?.device, feedback?.run_id);
    if (!link) return '';
    const isOld = feedback.job_id !== chat.job?.id || priorJob();
    const evidence = [['model', 'HFSS 工程'], ['touchstone', 'Touchstone']].map(([key, label]) => {
      const artifact = feedback.artifacts?.[key];
      const path = typeof artifact === 'object' ? artifact?.path : artifact;
      return path ? '<div><dt>' + label + '</dt><dd title="' + esc(path) + '">' +
        esc(path.split(/[\\/]/).pop()) + '</dd></div>' : '';
    }).join('');
    const status = feedback.passed === true ? '验收通过' : feedback.passed === false ? '有待达标项' : '已取得归档';
    return '<section class="chat-job"><div class="job-header"><h3>' +
      (isOld ? '上一版物理反馈' : '物理反馈证据') +
      '</h3><span class="job-phase ' + (feedback.passed ? 'verified' : 'notice') + '">' + status + '</span></div>' +
      (evidence ? '<dl class="design-specs">' + evidence + '</dl>' : '') +
      '<a class="job-open" href="' + link + '">查看同次 HFSS 工程与数据' + icon('arrow') + '</a></section>';
  }
  function researchSources(esc) {
    const items = Array.isArray(chat.research) ? chat.research : chat.research?.cards;
    if (!Array.isArray(items)) return '';
    const sources = items.map(card => {
      const title = card.title || card.id;
      if (!title) return '';
      const source = [engineeringValue(card.source), engineeringValue(card.locator)].filter(Boolean).join(' · ');
      return '<li><strong>' + esc(title) + '</strong>' +
        (card.summary ? '<p>' + esc(card.summary) + '</p>' : '') +
        (source ? '<p class="muted">' + esc(source) + '</p>' : '') +
        (card.scope ? '<p class="muted">' + esc(engineeringValue(card.scope)) + '</p>' : '') + '</li>';
    }).join('');
    return sources ? '<details class="design-notes"><summary>知识库来源</summary><ul>' + sources + '</ul></details>' : '';
  }

  function drawBoard() {
    if (!view) return;
    const canvas = view.main.querySelector('#draft-illustration');
    const ctx = canvas.getContext('2d');
    const width = canvas.width, height = canvas.height;
    ctx.clearRect(0, 0, width, height);
    ctx.save();
    ctx.scale(width / 420, height / 186);
    const count = Number(chat.plan?.port_count || chat.candidate?.ports ||
      Object.keys(chat.candidate?.port_roles || {}).length);
    const device = chat.candidate?.device || '';
    const powerDivider = /wilkinson|divider|功分/i.test(device + ' ' + (chat.plan?.topology ?? ''));
    const dividerDiagram = powerDivider && (count === 3 || count === 5);
    const divisions = powerDivider && (count === 5 || /1to4|四路/.test(device)) ? 4 : 2;
    view.main.querySelector('#draft-diagram-label').hidden = !dividerDiagram;

    ctx.strokeStyle = '#65918738';
    ctx.lineWidth = 1;
    ctx.strokeRect(40.5, 21.5, 339, 143);
    [[40,21],[380,21],[40,165],[380,165]].forEach(([x,y]) => {
      ctx.beginPath();
      ctx.moveTo(x - 4, y); ctx.lineTo(x + 4, y);
      ctx.moveTo(x, y - 4); ctx.lineTo(x, y + 4);
      ctx.stroke();
    });
    function track(points) {
      ctx.beginPath();
      ctx.moveTo(...points[0]);
      points.slice(1).forEach(point => ctx.lineTo(...point));
      ctx.stroke();
    }
    function contact(x, y) {
      ctx.beginPath();
      ctx.arc(x, y, 5.5, 0, 2 * Math.PI);
      ctx.fillStyle = '#13262c';
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = '#e9bc80';
      ctx.stroke();
      ctx.lineWidth = 4;
    }
    ctx.lineJoin = 'round';
    ctx.lineWidth = 4;
    ctx.strokeStyle = '#dca96e';
    if (dividerDiagram) {
      track([[77,93],[143,93],[171,65],[212,65]]);
      track([[143,93],[171,122],[212,122]]);
      if (divisions === 4) {
        for (const y of [65,122]) {
          for (const delta of [-17,17]) {
            track([[212,y],[243,y],[262,y+delta],[345,y+delta]]);
          }
        }
      } else {
        track([[212,65],[345,65]]);
        track([[212,122],[345,122]]);
      }
      contact(77,93);
      (divisions === 4 ? [48,82,105,139] : [65,122]).forEach(y => contact(345,y));
    } else {
      ctx.beginPath();
      ctx.moveTo(73, 99);
      for (let x = 74; x <= 348; x++) {
        const envelope = Math.exp(-Math.pow((x - 217) / 59, 2));
        ctx.lineTo(x, 99 + Math.sin((x - 74) / 13.8) * (envelope * 37 + 2));
      }
      ctx.stroke();
      contact(73,99);
      contact(348,99);
    }
    ctx.restore();
  }
  function panel() {
    if (!view) return;
    const {main, esc, icon} = view;
    main.querySelector('#chat-proposal').innerHTML = proposal(esc, icon) + researchSources(esc);
    main.querySelector('#draft-stage').textContent = chat.candidate ? '候选尺寸' : chat.plan ? '规格草案' : '等待输入';
    drawBoard();
    updateJob();
  }
  function updateJob() {
    if (!view) return;
    view.main.querySelector('#chat-status').innerHTML = renderJob(view.esc, view.icon) + feedbackEvidence(view.esc, view.icon);
    view.main.querySelector('#chat-workflow').innerHTML = workflow(view.icon);
  }
  const waitingForJob = job => job && (['running', 'queued'].includes(job.state) ||
    (job.state === 'completed' && !job.run_id));

  async function poll() {
    clearTimeout(timer);
    if (!view || !waitingForJob(chat.job)) return;
    const jobId = chat.job.id, current = view;
    try {
      const result = await current.api('/api/jobs/' + encodeURIComponent(jobId));
      if (view !== current || chat.job?.id !== jobId) return;
      const {id, state, device, run_id, delivery_passed, message} = result;
      chat.job = {id, state, device, run_id, delivery_passed, message};
      persist();
      updateJob();
    } catch (error) {
      if (view === current) current.notify(error.message);
    }
    if (view === current && waitingForJob(chat.job) && chat.job.id === jobId) timer = setTimeout(poll, 4000);
  }
  function formattedTurn(turn, esc, icon) {
    const user = turn.role === 'user';
    return '<article class="chat-turn ' + (user ? 'chat-user' : 'chat-agent') + '">' +
      (user ? '' : '<span class="turn-icon">' + icon('wave') + '</span>') +
      '<div><div class="turn-name">' + (user ? '你' : 'RF-Agent') + '</div><p>' +
      replyText(turn.text, esc) + '</p></div></article>';
  }
  function turns() {
    if (!view) return;
    const {main, esc, icon} = view;
    const log = main.querySelector('#chat-log');
    const pendingText = incoming?.chat === chat ? incoming.message : '';
    const visibleTurns = pendingText ? [...chat.turns, {role: 'user', text: pendingText}] : chat.turns;
    const welcome = main.querySelector('#chat-welcome');
    welcome.hidden = Boolean(visibleTurns.length);
    log.hidden = !visibleTurns.length;
    log.innerHTML = visibleTurns.map(turn => formattedTurn(turn, esc, icon)).join('') +
      (pendingText ? '<article class="chat-turn chat-agent chat-pending"><span class="turn-icon">' +
        icon('wave') + '</span><div role="status"><span class="pending-dots" aria-hidden="true"><i></i><i></i><i></i>' +
        '</span> 正在整理设计</div></article>' : '');
    if (visibleTurns.length) log.scrollTop = log.scrollHeight;
  }
  function syncComposer() {
    if (!view) return;
    const form = view.main.querySelector('#chat-form');
    form.elements.message.readOnly = Boolean(incoming);
    form.querySelector('#chat-send').disabled = Boolean(incoming) || !form.elements.message.value.trim();
    form.closest('.design-dialogue').classList.toggle('in-progress', Boolean(incoming));
    view.main.querySelector('#chat-new').disabled = Boolean(incoming);
  }
  async function send(ui, form) {
    const field = form.elements.message;
    const message = field.value.trim();
    if (!message || incoming) return;
    const current = chat;
    incoming = {chat: current, message};
    chat.draft = field.value;
    persist();
    field.value = '';
    syncComposer();
    turns();
    try {
      const result = await ui.api('/api/conversation', {
        conversation_id: current.id, state: current.state, message,
        ...(current.job?.id ? {job_id: current.job.id} : {}),
      });
      if (chat !== current) return;
      if (result.reset) chat = newChat();
      chat.turns.push({role: 'user', text: message}, {role: 'assistant', text: result.reply});
      chat.turns = chat.turns.slice(-64);
      chat.state = result.state;
      if (result.feedback) chat.feedback = result.feedback;
      if (result.research) chat.research = result.research;
      if (!result.feedback || result.draft || result.geometry_ir || result.job) {
        chat.plan = result.draft || null;
        chat.systemPlan = result.system_plan || null;
        const candidateStage = result.stage === 'candidate' || result.stage === 'submitted';
        chat.candidate = candidateStage ? result.candidate || null : null;
        chat.geometry = candidateStage ? result.geometry_ir || null : null;
      }
      if (result.job) {
        chat.job = result.job;
        chat.jobGeometry = JSON.stringify(chat.geometry);
      }
      chat.draft = '';
      persist();
      if (view) {
        view.main.querySelector('#chat-message').value = '';
        panel();
        poll();
      }
    } catch (error) {
      field.value = chat.draft;
      if (view) view.main.querySelector('#chat-message').value = chat.draft;
      ui.notify(error.message);
    } finally {
      incoming = null;
      syncComposer();
      turns();
      view?.main.querySelector('#chat-message').focus();
    }
  }

  function open(ui) {
    view = {...ui};
    const {main, icon, esc} = ui;
    const examples = starters.map((example, index) =>
      '<button type="button" class="chat-example" data-starter="' + index + '">' +
      '<span class="example-icon">' + icon(example.icon) + '</span><span>' + esc(example.title) +
      '</span><span class="example-arrow">' + icon('arrow') + '</span></button>').join('');
    main.innerHTML =
      '<div class="chat-page-head"><div><h1>射频设计</h1><p>在同一段对话中提出需求、改尺寸和复核 HFSS 结果。</p></div>' +
      '<button class="btn new-conversation" id="chat-new" type="button">' + icon('plus') + '新对话</button></div>' +
      '<div class="chat-layout"><section class="design-dialogue" aria-label="设计对话">' +
      '<div id="chat-welcome"><div class="welcome-mark">' + icon('wave') + '</div>' +
      '<h2>你想设计什么？</h2><p>直接描述器件、频率或遇到的问题。需要补充的条件，我会在对话里问你。</p>' +
      '<div class="chat-examples" aria-label="示例需求">' + examples + '</div></div>' +
      '<div id="chat-log" role="log" aria-label="设计消息" aria-live="polite" tabindex="0" hidden></div>' +
      '<form id="chat-form"><label for="chat-message" class="sr-only">设计要求或修改意见</label>' +
      '<div class="compose-box"><textarea id="chat-message" name="message" maxlength="1200" required rows="2"' +
      ' placeholder="描述你的器件，或继续调整当前设计…"></textarea><div class="compose-actions">' +
      '<span class="compose-help"><kbd>Enter</kbd> 发送 <span>·</span> <kbd>Shift + Enter</kbd> 换行</span>' +
      '<button class="chat-send" id="chat-send" type="submit">发送' + icon('arrow') + '</button></div></div></form></section>' +
      '<aside class="design-inspector" aria-label="当前设计"><div class="inspector-header"><h2>' + icon('layers') +
      '当前设计</h2><span id="draft-stage"></span></div>' +
      '<div class="design-canvas"><canvas id="draft-illustration" width="840" height="372" aria-hidden="true"></canvas>' +
      '<span id="draft-diagram-label" hidden>拓扑草图</span></div>' +
      '<div id="chat-draft"><div id="chat-proposal"></div><div id="chat-workflow"></div>' +
      '<div id="chat-status"></div></div></aside></div>';
    const form = main.querySelector('#chat-form');
    const field = form.elements.message;
    field.value = incoming?.chat === chat ? '' : chat.draft || '';
    field.oninput = () => {
      chat.draft = field.value;
      persist();
      syncComposer();
    };
    form.onsubmit = event => { event.preventDefault(); send(ui, form); };
    field.onkeydown = event => {
      if (event.key !== 'Enter' || event.shiftKey || event.isComposing || event.keyCode === 229) return;
      event.preventDefault();
      form.requestSubmit();
    };
    main.querySelectorAll('[data-starter]').forEach(button => {
      button.onclick = () => {
        if (incoming) return;
        field.value = starters[Number(button.dataset.starter)].text;
        field.oninput();
        field.focus();
      };
    });
    main.querySelector('#chat-new').onclick = () => {
      if (incoming) return;
      chat = newChat();
      persist();
      leave();
      open(ui);
      view.main.querySelector('#chat-message').focus();
    };
    syncComposer();
    turns();
    panel();
    poll();
  }
  window.RFConversation = {open, leave};
})();
