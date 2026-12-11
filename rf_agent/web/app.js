(() => {
  'use strict';
  const main = document.querySelector('main'), dialog = document.querySelector('#dialog');
  const names = {dsh:'DSH 实时对话与 M1-M4 审计台',overview:'设计总览',chat:'对话设计',feedback:'物理反馈',jobs:'任务队列',knowledge:'射频知识库',device:'器件全波验收'};
  const metrics = {return_loss_db:'回波损耗',coupling_error_db:'耦合误差',isolation_db:'端口隔离度',amplitude_imbalance_db:'幅度不平衡',phase_imbalance_deg:'正交相位误差'};
  const parameters = {arm_length_mm:'支臂长度',series_width_mm:'串联臂宽',shunt_width_mm:'并联臂宽',feed_length_mm:'馈线长度',feed_width_mm:'馈线宽度'};
  const icon = window.rfIcon;
  const esc = v => String(v ?? '').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const num = (v,d=2) => Number.isFinite(v) ? v.toFixed(d) : '—';
  const unit = v => v==='deg'?'°':esc(v);
  const query = new URL(location.href).searchParams;
  const family = query.get('device');
  const nativeRun = family && family !== 'branchline' ? query.get('run') : null;
  let runs=[],token='',picked=(nativeRun ? '' : query.get('run')) || '',run=null,route='',generation=0,view='iso',noticeTimer;
  let visible = new Set(['S11','S21','S31','S41']);
  function setConnection(ok) {
    const el=document.querySelector('#connection');
    el.innerHTML='<span></span>'+(ok?'本机已连接':'本机离线');
    el.classList.toggle('online',ok);
  }
  async function api(path,body) {
    let response;
    try { response = await fetch(path,body===undefined ? {cache:'no-store'} : {method:'POST',cache:'no-store',headers:{'Content-Type':'application/json','X-RF-CSRF':token},body:JSON.stringify(body)}); }
    catch { setConnection(false); throw Error('本机服务未连接，请运行 RF-Agent-UI.cmd 后刷新。'); }
    setConnection(true);
    const data=await response.json();
    if(!response.ok) throw Error(data.error?.message || '本机接口返回 '+response.status);
    return data;
  }
  function notify(msg) {
    const el=document.querySelector('#notice'); el.textContent=msg;
    clearTimeout(noticeTimer);noticeTimer=setTimeout(()=>el.textContent='',4500);
  }
  function closeModal(){if(dialog.open) dialog.close();}
  function modal(title,body){
    document.querySelector('#dialog-body').innerHTML=`<div class="dialog-head"><h2 id="dialog-title">${esc(title)}</h2><button class="icon-btn" data-close aria-label="关闭">${icon('x')}</button></div><div class="dialog-body">${body}</div>`;
    dialog.setAttribute('aria-labelledby','dialog-title');
    if(!dialog.open)dialog.showModal();
  }
  dialog.addEventListener('click',e=>{if(e.target.closest('[data-close]') || e.target===dialog)closeModal();});
  document.querySelector('#help').onclick=()=>modal('工作台使用说明',`<p>在「对话设计」直接描述器件、频率和目标。可以继续补充板材与叠层，或用自然语言修改候选尺寸。</p><p>确认候选几何后，发送“开始 HFSS 求解”。「当前设计」和「任务队列」会显示作业进度。核验归档后，可打开同次 HFSS 工程和 Touchstone，也可以继续询问物理反馈。</p><p>「设计总览」保留已登记的电桥案例。「射频知识库」支持离线检索。双击项目根目录的 <code>RF-Agent-UI.cmd</code> 可启动工作台。</p>`);
  function setRoute(name){
    if(location.hash==='#'+name) render();
    else location.hash=name;
  }
  function header(title,subtitle,actions=''){
    return `<div class="page-head"><div><h1>${esc(title)}</h1><p>${esc(subtitle)}</p></div><div class="actions">${actions}</div></div>`;
  }
  function cardTitle(glyph,title){return `<div class="card-title">${icon(glyph)}<h2>${title}</h2></div>`;}
  function picker(){return `<label class="run-picker">${icon('folder')}<select id="run-picker" aria-label="选择 HFSS 运行">${runs.map(r=>`<option value="${esc(r.id)}" ${r.id===picked?'selected':''}>${esc(r.id)}</option>`).join('')}</select>${icon('caret')}</label>`;}
  function runHeader(title,subtitle){
    return header(title,subtitle,picker()+`<button class="btn primary" data-act="new">${icon('plus')}新建任务</button>`);
  }
  function artifactLink(a,label,ico='file'){
    if(!a) return '';
    return `<a href="${esc(a.download_url)}" download title="${esc(a.path)} · SHA-256 ${esc(a.sha256)}">${icon(ico)}${esc(label)}</a>`;
  }
  function evidence(a,caption='求解证据'){
    const base=a.model.path.slice(0,a.model.path.lastIndexOf('/')+1);
    return `<div class="evidence"><strong>${esc(caption)}</strong><span class="path-base">${esc(base)}</span><span class="evidence-links">${artifactLink(a.model,a.model.path.split('/').pop())}${artifactLink(a.touchstone,a.touchstone.path.split('/').pop(),'chart')}${artifactLink(a.report,'FeedbackReport.json','download')}</span></div>`;
  }
  function overview() {
    const g=run.geometry, m=run.metrics, n=m.filter(x=>x.passed).length;
    main.innerHTML=runHeader('设计总览','四端口分支线电桥 · '+run.solver)+`
    <div class="overview-top">
      <section class="card"><div class="card-header">${cardTitle('box','电桥几何')}<div class="view-switch" aria-label="模型视角">${['iso','top'].map((id,i)=>`<button data-view="${id}" aria-pressed="${id===view}">${['等轴测','俯视'][i]}</button>`).join('')}</div></div>
      <div class="model-stage"><canvas id="geometry" role="img"></canvas><span class="stage-label">GEOMETRY IR · REV ${esc(g.revision)}</span></div>
      <div class="geom-foot"><span><strong>${esc(g.substrate.name)}</strong> · 微带结构</span><span class="mono">${g.ports.length} PORTS &nbsp; / &nbsp; ${esc(run.f0_ghz)} GHz</span></div></section>
      <section class="card"><div class="card-header">${cardTitle('target','约束评价')}<a class="subtle-link" href="#feedback">查看反馈 ${icon('arrow')}</a></div>
      <div class="score-inner"><div class="score-line"><div class="metric-major"><span class="big">${n}</span><span class="total">/ ${m.length}</span><small class="muted">项达标</small></div><span class="chip ${run.passed?'':'warn'}">${run.passed?'全部达标':'存在超限'}</span></div>
      <div class="score-bars" aria-hidden="true">${m.map(x=>`<span class="${x.passed?'ok':''}"></span>`).join('')}</div>
      <dl class="score-list">${m.map(x=>`<div class="score-row ${x.passed?'':'fail'}"><dt>${icon(x.passed?'check':'caution')}${metrics[x.metric]??esc(x.metric)}</dt><dd>${num(x.worst_value)} ${unit(x.unit)}</dd></div>`).join('')}</dl><div class="pvs-row"><span>约束评分 <b>PVS</b> · 越高越好</span><strong>${num(run.pvs,4)}</strong></div></div></section>
    </div><div class="overview-bottom">
      <section class="card"><div class="card-header">${cardTitle('chart','S 参数频响')}<div class="legend">${Object.keys(run.curves.series).map(k=>`<button data-trace="${esc(k)}" aria-pressed="${visible.has(k)}"><span style="background:${RFPlots.colors[k]}" class="swatch"></span>${esc(k)}</button>`).join('')}</div></div>
      <div class="chart-stage"><canvas id="chart" tabindex="0" role="img" aria-label="四端口频响，左右方向键查看采样值"></canvas></div><p class="tagline">端口 1 激励 · ${run.curves.frequencies_ghz.length} 个采样点 · 目标频带 ${esc(run.band_ghz.join('–'))} GHz</p></section>
      <section class="card"><div class="card-header">${cardTitle('sliders','模型参数')}<span class="minor">mm</span></div>
      <dl class="params-list">${Object.entries(parameters).map(([key,name])=>`<div class="params-row"><dt>${name}</dt><dd>${num(g.parameters[key],1)} <small>mm</small></dd></div>`).join('')}</dl></section>
    </div>${evidence(run.artifacts)}`;
    RFPlots.geometry(document.querySelector('#geometry'),g,{view});
    drawChart();
  }
  function drawChart(){RFPlots.sparameters(document.querySelector('#chart'),run.curves,{visible:[...visible]});}
  function feedback(){
    const m=run.metrics,roles=run.roles,history=run.feedback_trajectory;
    const roleNames={Planner:'规划',Builder:'建模',Diagnostician:'诊断',Repair:'修正'};
    main.innerHTML=runHeader('物理反馈','全带约束、修正试验与原生角色会话')+`<section class="card"><div class="card-header">${cardTitle('pulse','带内最差值')}<button class="btn" data-act="evaluate">${icon('refresh')}从 S4P 复算</button></div>
    <div class="table-wrap"><table><thead><tr><th>指标</th><th>约束目标</th><th>最差值</th><th>频点 / GHz</th><th>违反量</th><th>判定</th></tr></thead><tbody>${m.map(x=>`<tr><td>${metrics[x.metric]??esc(x.metric)}</td><td class="mono">${x.operator==='gte'?'≥':'≤'} ${esc(x.threshold)} ${unit(x.unit)}</td><td class="mono">${num(x.worst_value)} ${unit(x.unit)}</td><td class="mono">${num(x.worst_frequency_ghz,3)}</td><td class="mono">${num(x.violation,3)} ${unit(x.unit)}</td><td><span class="chip ${x.passed?'':'warn'}">${x.passed?'达标':'超限'}</span></td></tr>`).join('')}</tbody></table></div></section>
    ${evidence(run.artifacts)}
    ${(run.warnings||[]).map(w=>`<p class="error-block">${esc(w)}</p>`).join('')}
    <div class="feedback-grid section-space"><section class="card"><div class="card-header">${cardTitle('flag','修正轨迹')}<span class="minor">${history.length} 轮</span></div><div class="timeline">${history.length?history.map((e,i)=>`<div class="timeline-item"><strong>第 ${i+1} 轮 · ${parameters[e.parameter]||esc(e.parameter)}</strong> <span class="chip ${e.decision==='accept'?'':'warn'}">${e.decision==='accept'?'接受修正':e.decision==='rollback'?'回滚':esc(e.decision)}</span><p>几何 ${num(e.old_mm,1)} → ${num(e.new_mm,1)} mm &nbsp; · &nbsp; PVS ${num(e.pvs_before,4)} → ${num(e.pvs_after,4)}</p>${evidence(e.parent_artifacts,'修正前')+evidence(e.artifacts,'重新求解')}</div>`).join(''):'<p class="muted">此案例没有已登记的修正轨迹。</p>'}</div></section>
    <section class="card"><div class="card-header">${cardTitle('list','角色执行记录')}<span class="minor">DSH SESSION</span></div><div class="role-list">${roles.length?roles.map(r=>`<details class="role-item"><summary><strong>${roleNames[r.role]||esc(r.role)}</strong> · ${esc(r.choice)}</summary><p>工具　${esc(r.operation)}</p><p>模型　${esc(r.model)}</p><p>Session　${esc(r.session_id)}</p><p>Call　${esc(r.call_id)}</p></details>`).join(''):'<p class="muted">此案例没有已归档的角色会话。</p>'}</div></section></div>`;
  }
  function errorView(e) {
    main.innerHTML=header(names[route] || '工作台','本地 RF-Agent')+`<div class="error-block"><p>${esc(e.message)}</p><button class="btn" data-act="retry">${icon('refresh')}重试</button></div>`;
  }
  async function init(){
    const init=await api('/api/bootstrap');
    ui.standaloneDesign=init.standalone_design===true;
    ui.multiDevice=init.multi_device===true;
    ui.supportsConversation=init.device_api_version>=4;
    token=init.csrf_token;runs=init.runs;
    if(!runs.some(r=>r.id===picked)){
      if(picked)notify('指定的归档不存在，已显示默认工程。');
      picked=init.default_run_id;
    }
  }
  async function ensureRun(){
    if(!picked)throw Error('尚无已登记的 HFSS 电桥归档。');
    if(run?.id===picked)return run;
    const id=picked, result=await api('/api/runs/'+encodeURIComponent(id));
    if(id===picked)run=result;
    return result;
  }
  async function openDesign(){
    try {
      if(!token)await init();
      if(ui.multiDevice){
        const catalog=await api('/api/devices');
        ui.devices=catalog.devices;
      }
      if(picked)await ensureRun();
      window.openRFSubmission(ui,run,runs);
    }
    catch(e){notify(e.message);}
  }
  const ui={main,api,esc,icon,header,modal,closeModal,notify,setRoute,openDesign};
  async function render(){
    const pass=++generation;
    const key=location.hash.slice(1);route=Object.hasOwn(names,key)?key:(nativeRun?'device':query.get('run')?'overview':'chat');
    document.body.dataset.route=route;
    window.RFSecondary?.leave();
    window.RFConversation?.leave();
    window.RFDshMonitor?.leave();
    document.title=names[route]+' · RF-Agent';
    document.querySelector('#crumb').textContent=names[route];
    document.querySelectorAll('nav [data-route]').forEach(a=>a.dataset.route===route?a.setAttribute('aria-current','page'):a.removeAttribute('aria-current'));
    main.setAttribute('aria-busy','true');main.innerHTML='<div class="loading">正在读取本地数据…</div>';
    try{
      if(!token || route==='overview' || route==='feedback')await init();
      if(pass!==generation)return;
      if(route==='dsh'){await window.RFDshMonitor.open(ui);}
      else if(route==='device'){await RFSecondary.nativeResult(ui,family,nativeRun);}
      else if(route==='chat'){
        if(!ui.supportsConversation)throw Error('当前地址对应旧版服务，请双击项目根目录的 RF-Agent-UI.cmd 打开支持对话设计的工作台。');
        RFConversation.open(ui);
      }
      else if(route==='knowledge' || route==='jobs'){await RFSecondary[route](ui);}
      else{
        await ensureRun();if(pass!==generation)return;
        if(route==='overview')overview();else feedback();
      }
    }catch(e){if(pass===generation)errorView(e);}
    finally{if(pass===generation)main.removeAttribute('aria-busy');}
  }
  main.addEventListener('change',e=>{
    if(e.target.id==='run-picker'){
      picked=e.target.value;
      const url=new URL(location.href);
      url.searchParams.set('run',picked);
      url.searchParams.delete('device');
      history.replaceState(null,'',url);
      render();
    }
  });
  main.addEventListener('click',async e=>{
    const b=e.target.closest('button');if(!b)return;
    if(b.dataset.view){view=b.dataset.view;RFPlots.geometry(document.querySelector('#geometry'),run.geometry,{view});main.querySelectorAll('[data-view]').forEach(x=>x.setAttribute('aria-pressed',x.dataset.view===view));}
    if(b.dataset.trace){const t=b.dataset.trace;if(visible.has(t))visible.delete(t);else visible.add(t);b.setAttribute('aria-pressed',visible.has(t));drawChart();}
    if(b.dataset.act==='new')openDesign();
    if(b.dataset.act==='retry'){token='';run=null;render();}
    if(b.dataset.act==='evaluate'){
      const id=run.id;b.disabled=true;
      try{
        const result=await api('/api/evaluate',{run_id:id});
        const data=await api('/api/runs/'+encodeURIComponent(id));
        if(result.status!=='OK' || result.pvs!==data.pvs || result.passed!==data.passed)throw Error('复算结果与归档不一致，请检查数据版本。');
        if(route==='feedback' && picked===id){run=data;feedback();}
        notify('复算完成，约束结果与归档一致。');
      }catch(err){notify(err.message);}finally{b.disabled=false;}
    }
  });
  window.addEventListener('hashchange',()=>{closeModal();render();window.scrollTo(0,0);});
  document.querySelector('.skip').addEventListener('click', event=>{
    event.preventDefault();
    main.focus();
  });
  render();
})();
