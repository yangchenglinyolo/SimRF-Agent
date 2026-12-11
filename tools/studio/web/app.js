'use strict';
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const icons = {
  settings:'<circle cx="12" cy="12" r="3"/><path d="m9 3 1-1h4l1 3 3 1 3 2-1 3v3l1 3-3 2-3 1-1 2h-4l-1-3-3-1-3-2 1-3v-3L2 8l3-2 3-1Z"/>',
  play:'<path d="m9 5 10 7-10 7Z"/>', layers:'<path d="m3 8 9-5 9 5-9 5Z"/><path d="m3 12 9 5 9-5M3 16l9 5 9-5"/>',
  history:'<path d="M3 10a9 9 0 1 1 2 8M3 4v6h6M12 7v6l4 2"/>',folder:'<path d="M3 6h7l2 2h9v12H3Z"/>',
  plus:'<path d="M12 5v14M5 12h14"/>',arrow:'<path d="m7 12 5-5 5 5M12 7v12"/>',download:'<path d="M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5"/>',
  cube:'<path d="m12 2 9 5v10l-9 5-9-5V7Zm0 10 9-5M12 12 3 7m9 5v10"/>',expand:'<path d="M8 3H3v5m13-5h5v5M3 16v5h5m13-5v5h-5"/>',
  reset:'<path d="M4 9a8 8 0 1 1 0 6M4 3v6h6"/>',info:'<circle cx="12" cy="12" r="9"/><path d="M12 11v6m0-10v1"/>',
  circuit:'<path d="M2 12h6m0-7v14m0-14h7m-7 14h7m0-14v14m0-14h7m-7 14h7"/><path d="M13 10h4v4h-4Z" fill="currentColor"/>',
  activity:'<path d="M2 12h5l3-8 4 16 3-8h5"/>',chevron:'<path d="m9 5 7 7-7 7"/>',chart:'<path d="M3 3v18h18M6 15l4-5 4 3 6-8"/>'
};
function icon(name){return `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true">${icons[name]||icons.info}</svg>`;}
function decorate(root=document){root.querySelectorAll('[data-icon]').forEach(el=>el.innerHTML=icon(el.dataset.icon));}
decorate();
let token='', state=null, files=[], activeTab='model', selectedCurve='', pollTimer, rendering=false;
let messageSignature='', paramSignature='', artifactSignature='', viewSignature='';
function toast(text){$('#toast').textContent=text;$('#toast').hidden=false;clearTimeout(toast.timer);toast.timer=setTimeout(()=>$('#toast').hidden=true,5500);}
async function api(path,payload){
  const res=await fetch(path,{headers:{'Content-Type':'application/json','X-Studio-Token':token},...(payload!==undefined?{method:'POST',body:JSON.stringify(payload)}:{})});
  const value=await res.json();if(!res.ok)throw Error(value.error||`HTTP ${res.status}`);return value;
}
const endpoint=()=>`/api/sessions/${state.id}`;
const fileURL=path=>`${endpoint()}/file?path=${encodeURIComponent(path)}`;
function localTime(t){return new Date(t).toLocaleTimeString('zh-CN',{hour:'2-digit',minute:'2-digit',hour12:false});}
function badge(s){return `<span class="badge ${/FAIL|ERROR|INVALID|INTERRUPTED/.test(s)?'fail':/CONFIRM|WARN|QUEUED/.test(s)?'warn':''}">${esc(s)}</span>`;}
function showSettings(){const c=state.config;$('#base-url').value=c.base_url;$('#model-name').value=c.model;$('#api-key').value='';$('#config-state').textContent=c.has_key?'已有密钥，留空会保留。保存配置不会自动发送测试请求。':'尚未配置密钥。密钥通过本机后端调用模型，不写入会话文件。';$('#settings-dialog').showModal();}
function resetSignatures(){messageSignature=paramSignature=artifactSignature=viewSignature='';selectedCurve='';}
async function selectSession(sid){state=await api(`/api/sessions/${sid}`);files=await api(endpoint()+'/artifacts');resetSignatures();history.replaceState({},'',`/?session=${state.id}`);render();}
async function createSession(){const data=await api('/api/sessions',{});await selectSession(data.id);toast('已创建新的设计会话');}
async function refresh(){
  if(!state||rendering)return;rendering=true;
  try {const sid=state.id;const data=await api(`/api/sessions/${sid}`);const artifacts=await api(`/api/sessions/${sid}/artifacts`);if(state.id===sid){state=data;files=artifacts;render();}}
  catch(e){$('#save-status').textContent='连接中断：'+e.message;}finally{rendering=false;}
}
function render(){
  $('#project-name').textContent=state.title;$('#revision-label').textContent=`r${state.revision}`;
  $('#api-label').textContent=state.config.ready?state.config.model:'配置你的模型 API';$('#api-dot').classList.toggle('ready',state.config.ready);
  $('#send-button').disabled=state.busy;$('#apply-params').disabled=state.busy;$('#run-button').disabled=state.busy;
  $('#cancel-button').hidden=!state.busy;
  $('#cancel-button').disabled=state.jobs.at(-1)?.status==='CANCELLING';
  $('#cancel-button').textContent=state.jobs.at(-1)?.status==='CANCELLING'?'正在取消…':'取消任务';
  $('#activity').hidden=!state.busy;const current=state.events.at(-1);
  $('#activity span').textContent=current?`${current.role} · ${current.status==='RUNNING'?'正在处理任务…':current.status}`:'任务已进入队列…';
  $('#team-state').textContent=state.busy?'协作进行中 · '+(current?.role||'准备中'):'分析 · 设计 · 审核 · 总控';
  $('#design-source').textContent=state.plan.source==='API_TEAM'?'多智能体已接受方案 · 参数化模型':state.plan.source==='PROJECT_TEMPLATE'?'项目初始方案 · 参数化模型':'已保存参数版本 · 证据按参数匹配';
  $('#hash-label').textContent=state.spec.parameter_hash.slice(0,10);
  $('#save-status').textContent='已保存 '+localTime(state.updated);$('#artifact-count').textContent=files.length;
  const unsupported=state.simulation_eligible===false;$('#scope-notice').hidden=!unsupported;
  $('#scope-notice').textContent='当前讨论涉及尚未接入的器件或设计条件。此处仍显示原 Wilkinson 模型，不能作为新需求的建模结果；仿真入口暂停。';
  const ms=JSON.stringify(state.messages);
  if(ms!==messageSignature){
    const nearBottom=$('#messages').scrollHeight-$('#messages').scrollTop-$('#messages').clientHeight<80;
    $('#messages').innerHTML=state.messages.map(m=>`<article class="message ${esc(m.role)}"><div class="message-label"><span class="mini-logo">${m.role==='user'?'你':'RF'}</span>${m.role==='user'?'你':'设计团队'}</div><div class="message-body">${esc(m.content)}</div><div class="message-time">${localTime(m.time)}</div></article>`).join('')+
      (state.messages.length===1?'<div class="getting-started"><h3>开始一次设计探索</h3><ol><li>连接自己的模型 API</li><li>讨论方案，检查初步几何</li><li>确认参数后运行真实仿真</li></ol></div>':'');
    if(nearBottom||!messageSignature)$('#messages').scrollTop=$('#messages').scrollHeight;
    messageSignature=ms;
  }
  const ps=state.id+JSON.stringify(state.params);
  if(ps!==paramSignature){
    const fields=[['w50_mm','50 Ω 线宽','mm',.2,3,.1],['w70_mm','70.7 Ω 臂宽','mm',.2,2.5,.1],['arm_end_x_mm','臂端位置 x','mm',14,26.5,.1],['resistor_ohm','隔离电阻','Ω',10,500,1]];
    $('#parameter-fields').innerHTML=fields.map(([key,label,unit,min,max,step])=>`<div class="param-field"><label for="param-${key}">${label}</label><input id="param-${key}" name="${key}" type="number" min="${min}" max="${max}" step="${step}" value="${state.params[key]}" required><small>${unit}</small></div>`).join('');
    model.layout=state.layout;model.draw();paramSignature=ps;
  }
  const simJobs=state.jobs.filter(j=>j.kind==='simulation');const job=simJobs.at(-1);
  $('#solver-status').textContent=job?(job.result_status||({QUEUED:'运行中',RUNNING:'运行中',FAILED:'运行失败',INTERRUPTED:'已中断'}[job.status]||job.status)):'未运行';
  $('#solver-detail').textContent=job?(job.verdict?.reason||job.error||`正在处理 r${job.revision} 的仿真任务；日志会保存到产物库。`):'确认初步设计后，启动 ADS，或运行 ADS → HFSS → ADS 闭环。';
  const vs=JSON.stringify([state.id,state.revision,state.plan,state.events.length,state.jobs,files.map(f=>[f.path,f.size])]);
  if(vs!==viewSignature){viewSignature=vs;renderView();}
}
function setTab(tab){activeTab=tab;$('#tabs').querySelectorAll('button').forEach(b=>{const selected=b.dataset.tab===tab;b.classList.toggle('active',selected);b.setAttribute('aria-pressed',String(selected));if(selected)b.scrollIntoView({block:'nearest',inline:'nearest',behavior:'smooth'});});renderView();}
const names={model:'参数化三维模型',plan:'设计初步设想',layout:'参数化结构版图',circuit:'电路拓扑与参数',stackup:'材料层叠与剖面',metrics:'真实仿真结果',dfm:'制造与工艺检查',files:'全部设计产物',agents:'多智能体协作记录'};
function empty(title,desc,tags=[]){return `<div class="empty-state">${icon('chart')}<h3>${esc(title)}</h3><p>${esc(desc)}</p><div class="feature-tags">${tags.map(t=>`<span>${esc(t)}</span>`).join('')}</div></div>`;}
function renderView(){
  if(!state)return;$('#view-title').textContent=names[activeTab];$('#source-tag').textContent=['model','layout','circuit','stackup'].includes(activeTab)?'PARAMETRIC PREVIEW':activeTab==='metrics'?'SOLVER EVIDENCE':activeTab==='agents'?'AUDIT TRAIL':'DESIGN WORKSPACE';
  const footers={model:'参数化几何 · 尚未验证 CAD',layout:'结构版图 · 来自当前参数',circuit:'电路拓扑 · 非 ADS 软件导出',stackup:'层叠示意 · 待确认实际工艺',plan:'初步方案 · 性能等待真实仿真验证',metrics:'真实数据文件 · 验收以独立判定为准',dfm:'项目 DFM 规则 · 按当前几何检查',files:'设计与运行产物 · 按版本独立保存',agents:'模型调用与仿真动作 · 全过程记录'};
  $('#geometry-label').textContent=`r${state.revision} · ${footers[activeTab]}`;
  $('#model-view').hidden=activeTab!=='model';$('#other-view').hidden=activeTab==='model';
  $('#other-view').classList.toggle('diagram',['layout','circuit','stackup'].includes(activeTab));
  if(activeTab==='model'){model.resize();return;}
  const out=$('#other-view');
  if(['layout','circuit','stackup'].includes(activeTab))out.innerHTML=`<img src="${endpoint()}/svg?kind=${activeTab}&r=${state.revision}" alt="${names[activeTab]}，来自当前设计参数">`;
  if(activeTab==='plan'){
    const p=state.plan;out.innerHTML=`<div class="plan-source">${p.source==='API_TEAM'?'模型 API · 多智能体已接受方案':p.source==='PROJECT_TEMPLATE'?'PROJECT TEMPLATE · 项目默认方案':'PARAMETER REVISION · 已保存参数版本'} / r${state.revision}</div><h2 class="subheading">${esc(p.summary)}</h2><p class="text-muted">${p.parameters_applied===false?'本轮方案未应用新的参数，显示的几何沿用当前版本。':'方案与参数图示用于设计前核对，性能等待真实仿真验证。'}</p>${(Array.isArray(p.steps)?p.steps:[]).map((s,i)=>`<div class="plan-step"><b>${String(i+1).padStart(2,'0')}</b><span>${esc(s)}</span></div>`).join('')}<div class="flow"><span>需求分析</span><span>参数建模</span><span>独立审核</span><span>ADS / HFSS</span><span>证据回验证</span></div>${p.review?`<div class="dialog-note">审核意见：${esc(p.review.reason)}</div>`:''}${(Array.isArray(p.questions)&&p.questions.length)?`<div class="dialog-note">待确认：${p.questions.map(esc).join('；')}</div>`:''}<p class="text-muted" style="margin-top:22px">已接入自动建模：3.5 GHz Wilkinson。其他设计可在对话中讨论，工具接入范围会单独说明。</p>`;
  }
  if(activeTab==='dfm'){
    out.innerHTML=`<h2 class="subheading">工艺检查 ${badge(state.dfm.status)}</h2><p class="text-muted">来自项目 DFM 规则引擎 · ${esc(state.dfm.profile_id)}</p><table class="data-table"><thead><tr><th>检查项</th><th>状态</th><th>依据</th></tr></thead><tbody>${state.dfm.checks.map(c=>`<tr><td>${esc(c.title||c.name||c.label||c.id)}</td><td>${badge(c.status)}</td><td>${esc(c.message||c.reason||c.note||'—')}</td></tr>`).join('')}</tbody></table>`;
  }
  if(activeTab==='agents'){
    out.innerHTML=state.events.length?`<div class="text-muted" style="margin-bottom:20px">所有角色的原始输入与输出可在产物库中下载。</div>${state.events.slice().reverse().map(e=>`<div class="event-row"><div class="event-head"><strong>${esc(e.role)}</strong>${badge(e.status)}<time>${localTime(e.time)}</time></div><pre>${esc(e.detail)}</pre></div>`).join('')}`:empty('团队准备就绪','配置自己的 API 并发送消息后，这里会显示分析、设计、审核与总控的实时协作记录。',['角色消息','原始调用记录','仿真动作']);
  }
  if(activeTab==='files'){
    const substantive=files.filter(f=>f.path!=='session.json');
    out.innerHTML=`<h2 class="subheading">设计产物库 <span class="tiny-tag">${files.length} FILES</span></h2><p class="text-muted">每次对话与仿真分别保存，可查看图片、下载工程和完整日志。</p>${substantive.length?substantive.map(f=>`<div class="file-row"><a href="${fileURL(f.path)}" target="_blank" rel="noopener">${esc(f.path)}</a><small>${f.size<1024?f.size+' B':(f.size/1024).toFixed(1)+' KB'}</small>${f.kind==='image'?`<button data-preview="${esc(f.path)}">查看</button>`:''}</div>`).join(''):empty('产物会随着设计过程生成','方案讨论、真实求解和导出工程都会在此留下独立文件。',['三维 / CAD','场分布与网格','Touchstone','日志与报告'])}<div id="file-preview"></div>`;
    out.querySelectorAll('[data-preview]').forEach(b=>b.onclick=()=>{$('#file-preview').innerHTML=`<img class="artifact-image" src="${fileURL(b.dataset.preview)}" alt="软件导出产物 ${esc(b.dataset.preview)}"><p class="text-muted">文件来源：${esc(b.dataset.preview)}</p>`;$('#file-preview').scrollIntoView({behavior:'smooth',block:'nearest'});});
  }
  if(activeTab==='metrics'){
    const ts=files.filter(f=>f.kind==='sparameters');
    if(!ts.length){out.innerHTML=empty('还没有真实仿真曲线','运行 ADS/HFSS 后，读取求解器导出的 Touchstone 文件。这里不会使用合成数据填充结果。',['S 参数','幅相与隔离','场分布','网格与收敛'])+state.jobs.filter(j=>j.kind==='simulation').map(j=>`<div class="dialog-note">r${j.revision} · ${esc(j.result_status||j.status)}<br>${esc(j.error||j.verdict?.reason||'任务运行中，可在产物库查看日志')}</div>`).join('');}
    else{
      if(!ts.some(f=>f.path===selectedCurve))selectedCurve=ts.at(-1).path;
      out.innerHTML=`<label class="text-muted" for="curve-file">选择真实数据文件</label><select class="curve-select" id="curve-file">${ts.map(f=>`<option value="${esc(f.path)}" ${selectedCurve===f.path?'selected':''}>${esc(f.path)}</option>`).join('')}</select><div id="curve-output"></div>`;
      $('#curve-file').onchange=e=>{selectedCurve=e.target.value;drawCurves();};drawCurves();
    }
  }
}
async function drawCurves(){
  try{
    const data=await api(endpoint()+'/curves?path='+encodeURIComponent(selectedCurve));if(activeTab!=='metrics'||!$('#curve-output'))return;
    const all=data.series.flatMap(s=>s.points);const xs=all.map(p=>p[0]);let xmin=Math.min(...xs),xmax=Math.max(...xs);if(xmax===xmin)xmax=xmin+1;
    const ymin=Math.min(-40,...all.map(p=>Math.floor(p[1]/10)*10)), ymax=5, W=660,H=310,L=45,R=18,T=15,B=35;
    const px=x=>L+(x-xmin)/(xmax-xmin)*(W-L-R),py=y=>T+(ymax-y)/(ymax-ymin)*(H-T-B),colors=['#bd785c','#447d6c','#939e65','#7b83aa'];
    let svg=`<svg class="curve-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="真实求解器 S 参数曲线">`;
    for(let i=0;i<=5;i++){let y=ymin+(ymax-ymin)*i/5;svg+=`<line x1="${L}" x2="${W-R}" y1="${py(y)}" y2="${py(y)}" stroke="#e5ecdf"/><text x="${L-8}" y="${py(y)+3}" text-anchor="end" font-size="9" fill="#98a58c">${y.toFixed(0)}</text>`;}
    for(let i=0;i<=5;i++){let x=xmin+(xmax-xmin)*i/5;svg+=`<text x="${px(x)}" y="${H-15}" text-anchor="middle" font-size="9" fill="#98a58c">${x.toFixed(2)}</text>`;}
    data.series.forEach((s,i)=>svg+=`<polyline points="${s.points.map(p=>`${px(p[0])},${py(p[1])}`).join(' ')}" fill="none" stroke="${colors[i]}" stroke-width="1.7"/>`);
    svg+='<text x="12" y="12" font-size="9" fill="#98a58c">dB</text><text x="625" y="307" font-size="9" fill="#98a58c">GHz</text></svg>';
    $('#curve-output').innerHTML=svg+`<div class="legend">${data.series.map((s,i)=>`<span><i style="background:${colors[i]}"></i>${esc(s.label)}</span>`).join('')}</div><p class="text-muted" style="margin-top:15px">来源：${esc(data.source)}。完整判定与收敛证据请查看同次运行的 verdict / evaluation 文件；曲线本身不代表通过验收。</p>`;
  }catch(e){if($('#curve-output'))$('#curve-output').textContent=e.message;}
}

// Orthographic 3D solid renderer. Every box uses the shared, validated geometry.
// Copper is slightly exaggerated in height for visibility, never in XY dimensions.
const model={canvas:$('#model-canvas'),layout:null,yaw:-.63,pitch:.94,zoom:1,explode:false,
  resize(){const r=this.canvas.getBoundingClientRect();if(!r.width||!r.height)return;this.width=r.width;this.height=r.height;const dpr=window.devicePixelRatio||1;this.canvas.width=r.width*dpr;this.canvas.height=r.height*dpr;this.ctx=this.canvas.getContext('2d');this.ctx.setTransform(dpr,0,0,dpr,0,0);this.draw();},
  point(x,y,z){const b=this.layout.board;const dx=x-(b.x0+b.x1)/2,dy=y-(b.y0+b.y1)/2;const u=dx*Math.cos(this.yaw)-dy*Math.sin(this.yaw),v=dx*Math.sin(this.yaw)+dy*Math.cos(this.yaw);const scale=Math.min(this.width/55,this.height/43)*this.zoom;return [this.width*.5+u*scale,this.height*.55-(v*Math.cos(this.pitch)+z*Math.sin(this.pitch))*scale,v*Math.sin(this.pitch)-z*Math.cos(this.pitch)];},
  draw(){
    if(!this.ctx||!this.layout||!this.width)return;const c=this.ctx,W=this.width,H=this.height;c.clearRect(0,0,W,H);
    const p=(x,y,z)=>this.point(x,y,z);const line=(a,b,col,width=1)=>{c.beginPath();c.moveTo(a[0],a[1]);c.lineTo(b[0],b[1]);c.strokeStyle=col;c.lineWidth=width;c.stroke();};
    // Construction grid in the XY plane.
    for(let i=-40;i<=50;i+=2){line(p(-24,i,-1.3),p(52,i,-1.3),'#a7bea51c',.6);line(p(i,-40,-1.3),p(i,40,-1.3),'#a7bea51c',.6);}
    c.save();c.translate(W*.51,H*.64);c.scale(1,.28);const shade=c.createRadialGradient(0,0,5,0,0,W*.38);shade.addColorStop(0,'#2f624c23');shade.addColorStop(1,'#2f624c00');c.fillStyle=shade;c.beginPath();c.ellipse(0,0,W*.41,H*.7,0,0,Math.PI*2);c.fill();c.restore();
    const faces=[];
    const box=(x0,y0,z0,x1,y1,z1,colors)=>{const verts=[[x0,y0,z0],[x1,y0,z0],[x1,y1,z0],[x0,y1,z0],[x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1]].map(a=>p(...a));
      [[0,1,2,3],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7],[4,5,6,7]].forEach((ids,i)=>faces.push({v:ids.map(k=>verts[k]),layer:z0,depth:ids.reduce((s,k)=>s+verts[k][2],0)/4,fill:colors[i===5?0:i%2?1:2],edge:colors[3]}));};
    const b=this.layout.board;const gap=this.explode?4:0;
    box(b.x0,b.y0,-.16-gap,b.x1,b.y1,0-gap,['#b8a37d','#938564','#a39777','#8b916155']);
    box(b.x0,b.y0,0,b.x1,b.y1,.762,['#659681','#497964','#527c65','#38715860']);
    this.layout.traces.forEach(t=>box(t.x0,t.y0,.762+gap,t.x1,t.y1,.9+gap,['#d0a96d','#9d7a43','#b48c51','#a07c4650']));
    const r=this.layout.resistor;box(r.x0,r.y0,.9+gap,r.x1,r.y1,1.36+gap,['#d8d9c9','#9caa99','#b3bba7','#73876b70']);
    faces.sort((a,b)=>a.layer-b.layer||b.depth-a.depth);faces.forEach(f=>{c.beginPath();f.v.forEach((v,i)=>i?c.lineTo(v[0],v[1]):c.moveTo(v[0],v[1]));c.closePath();c.fillStyle=f.fill;c.fill();c.strokeStyle=f.edge;c.lineWidth=.6;c.stroke();});
    c.font='10px "Segoe UI", "Microsoft YaHei", sans-serif';
    this.layout.ports.forEach((port,i)=>{const a=p(port.x,port.y,1.1+gap),dx=i===0?-35:28,dy=i===1?-21:i===2?24:-10;line(a,[a[0]+dx,a[1]+dy],'#74a08a',.7);c.beginPath();c.arc(a[0],a[1],2,0,Math.PI*2);c.fillStyle='#e3f0e6';c.fill();c.strokeStyle='#729d81';c.stroke();c.fillStyle='#6c8b71';c.textAlign=i===0?'right':'left';c.fillText(`${port.name}  50 Ω`,a[0]+dx+(i===0?-4:4),a[1]+dy+3);});
    const center=p((r.x0+r.x1)/2,0,1.7+gap);c.fillStyle='#7a886c';c.textAlign='center';c.font='9px "Segoe UI",sans-serif';c.fillText(`${r.ohm} Ω`,center[0],center[1]-10);
    // Orientation triad.
    const base=[W-42,H-65];[[0,'#b8856f','X'],[Math.PI/2,'#77a184','Y']].forEach(([angle,color,label])=>{const a=angle+this.yaw;const end=[base[0]+Math.cos(a)*22,base[1]-Math.sin(a)*Math.cos(this.pitch)*22];line(base,end,color,1);c.fillStyle=color;c.font='8px sans-serif';c.fillText(label,end[0]+4,end[1]+3);});line(base,[base[0],base[1]-25],'#8d9bb0');c.fillStyle='#8d9bb0';c.fillText('Z',base[0],base[1]-29);
  }
};
let drag=null;
model.canvas.addEventListener('pointerdown',e=>{drag=[e.clientX,e.clientY];model.canvas.setPointerCapture(e.pointerId);});
model.canvas.addEventListener('pointermove',e=>{if(!drag)return;model.yaw+=(e.clientX-drag[0])*.008;model.pitch=Math.max(.12,Math.min(1.57,model.pitch+(e.clientY-drag[1])*.008));drag=[e.clientX,e.clientY];model.draw();});
model.canvas.addEventListener('pointerup',()=>drag=null);model.canvas.addEventListener('pointercancel',()=>drag=null);
model.canvas.addEventListener('wheel',e=>{e.preventDefault();model.zoom=Math.max(.5,Math.min(2.8,model.zoom*Math.exp(-e.deltaY*.001)));model.draw();},{passive:false});
new ResizeObserver(()=>model.resize()).observe($('#model-view'));
$('#view-top').onclick=()=>{model.pitch=.03;model.yaw=0;model.draw();};
$('#view-iso').onclick=()=>{model.pitch=.94;model.yaw=-.63;model.draw();};
$('#view-explode').onclick=()=>{model.explode=!model.explode;$('#view-explode').classList.toggle('active',model.explode);model.draw();};
$('#view-reset').onclick=()=>{model.pitch=.94;model.yaw=-.63;model.zoom=1;model.explode=false;$('#view-explode').classList.remove('active');model.draw();};
$('#expand-button').onclick=()=>{$('.viewer-card').classList.toggle('expanded');requestAnimationFrame(()=>model.resize());};
function toggleInspector(collapsed){
  $('.workbench').classList.toggle('inspector-collapsed',collapsed);
  const button=$('#panel-toggle'),label=collapsed?'展开参数面板':'收起参数面板';
  button.setAttribute('aria-expanded',String(!collapsed));button.setAttribute('aria-label',label);button.title=label;
  requestAnimationFrame(()=>model.resize());
}
$('#panel-toggle').onclick=()=>toggleInspector(!$('.workbench').classList.contains('inspector-collapsed'));
toggleInspector(window.matchMedia('(max-width:980px)').matches);
document.querySelectorAll('[data-surface]').forEach(button=>button.onclick=()=>{
  document.body.dataset.surface=button.dataset.surface;
  document.querySelectorAll('[data-surface]').forEach(b=>b.classList.toggle('active',b===button));
  requestAnimationFrame(()=>model.resize());
});
document.addEventListener('keydown',e=>{if(e.key==='Escape'){$('.viewer-card').classList.remove('expanded');requestAnimationFrame(()=>model.resize());}});
$('#tabs').querySelectorAll('button').forEach(b=>b.onclick=()=>setTab(b.dataset.tab));
$('#settings-button').onclick=showSettings;
$('#cancel-button').onclick=async()=>{try{await api(endpoint()+'/cancel',{});await refresh();toast('已请求取消；当前 API 请求返回或超时后停止，仿真会停止所属进程树');}catch(e){toast(e.message);}};
document.querySelectorAll('[data-close]').forEach(b=>b.onclick=()=>document.getElementById(b.dataset.close).close());
$('#settings-form').onsubmit=async e=>{e.preventDefault();try{await api('/api/config',{base_url:$('#base-url').value,model:$('#model-name').value,api_key:$('#api-key').value});$('#api-key').value='';$('#settings-dialog').close();await refresh();toast('连接配置已保存，发送消息时将调用你的 API');}catch(e){toast(e.message);}};
$('#chat-form').onsubmit=async e=>{e.preventDefault();if(state.busy)return;const message=$('#message-input').value.trim();if(!message)return;if(!state.config.ready){showSettings();return;}try{await api(endpoint()+'/chat',{message});$('#message-input').value='';await refresh();}catch(e){toast(e.message);}};
$('#message-input').addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();$('#chat-form').requestSubmit();}});
$('#suggestions').querySelectorAll('button').forEach(b=>b.onclick=()=>{$('#message-input').value=b.dataset.prompt;$('#message-input').focus();});
$('#params-form').onsubmit=async e=>{e.preventDefault();try{const patch=Object.fromEntries([...new FormData(e.target)].map(([k,v])=>[k,Number(v)]));await api(endpoint()+'/params',{patch});await refresh();toast('参数已更新，所有几何视图已同步');}catch(e){toast(e.message);}};
$('#run-button').onclick=()=>{if(!state.config.ready){showSettings();return;}if(state.simulation_eligible===false){toast('当前讨论尚未接入建模工具，请新建已支持任务或继续讨论 Wilkinson');return;}$('#run-dialog').showModal();};
$('#run-form').onsubmit=async e=>{e.preventDefault();try{await api(endpoint()+'/run',{ads_rounds:Number($('#run-rounds').value),with_hfss:$('#run-mode').value==='hfss',acknowledge_dfm:$('#dfm-ack').checked,task_hash:state.task_binding.task_hash});$('#run-dialog').close();setTab('agents');await refresh();toast('真实仿真任务已创建');}catch(e){toast(e.message);}};
$('#new-session').onclick=()=>createSession().catch(e=>toast(e.message));
$('#home-button').onclick=()=>setTab('model');$('#files-shortcut').onclick=$('#artifact-card').onclick=()=>setTab('files');
$('#history-button').onclick=async()=>{try{const boot=await api('/api/bootstrap');$('#session-list').innerHTML=boot.sessions.map(s=>`<button class="session-row" data-session="${s.id}">${esc(s.title)}<small>r${s.revision} · ${new Date(s.updated).toLocaleString('zh-CN')}${s.busy?' · 运行中':''}</small></button>`).join('');$('#session-list').querySelectorAll('button').forEach(b=>b.onclick=async()=>{try{await selectSession(b.dataset.session);$('#history-dialog').close();}catch(e){toast(e.message);}});$('#history-dialog').showModal();}catch(e){toast(e.message);}};
$('#export-button').onclick=()=>{const payload={spec:state.spec,plan:state.plan,discussion:state.discussion,source:'RFDesignBench Studio',geometry_status:'PARAMETRIC_CONCEPT_NOT_CAD_VERIFIED'};const url=URL.createObjectURL(new Blob([JSON.stringify(payload,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download=`wilkinson_r${state.revision}_design.json`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);toast('已导出设计方案与 DesignSpec');};
async function boot(){
  try{const b=await api('/api/bootstrap');token=b.token;const sid=new URLSearchParams(location.search).get('session')||b.sessions[0]?.id;if(sid)await selectSession(sid);else{const s=await api('/api/sessions',{});await selectSession(s.id);}pollTimer=setInterval(refresh,1800);}
  catch(e){toast('加载失败：'+e.message);$('#save-status').textContent=e.message;}
}
boot();
