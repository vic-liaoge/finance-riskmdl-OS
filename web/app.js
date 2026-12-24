'use strict';
const $=id=>document.getElementById(id);
const h=value=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt=(x,d=4)=>Number.isFinite(x)?x.toLocaleString('zh-CN',{maximumFractionDigits:d}):'—';
const pct=x=>Number.isFinite(x)?fmt(x*100,3)+'%':'—';
const encodeArgs=new URLSearchParams(location.hash.slice(1));
if(encodeArgs.has('auth'))sessionStorage.setItem('session',encodeArgs.get('auth'));
history.replaceState(null,'',location.pathname);
const token=sessionStorage.getItem('session');
let guided=encodeArgs.get('guided')==='1';
const titles=['样本探索','特征分析','模型训练','模型验证','评审报告'];
const subtitles=['确认数据来源、目标事件与样本划分。','仅在训练段计算画像和分箱。点击字段名调整处理规则。','选择入模变量与参数，用开发验证段比较候选。','检查排序、校准、稳定性和特征贡献，最后解封测试。','将当次分析与限制说明固化为只读评审草稿。'];
const stages={imported:'已导入',frozen:'已冻结',analyzed:'已分析',trained:'已训练',locked:'已锁定',evaluated:'已评估',reported:'已出报告'};
const parts={train:'训练段',validation:'开发验证段',test:'测试段'};
let init,state=null,step=0,chosen=new Set(),tipsTimer,provider='',model='',suppliedKey='',monitor=0;
const riskKey=()=>crypto.randomUUID();
const field=(label,id,value='',type='text',extra='')=>`<label class="field">${h(label)}<input id="${id}" type="${type}" value="${h(value)}" ${extra}></label>`;
const opts=(list,current)=>list.map(o=>{const [v,t]=Array.isArray(o)?o:[o,o];return `<option value="${h(v)}" ${current===v?'selected':''}>${h(t)}</option>`}).join('');
const select=(label,id,list,v)=>`<label class="field">${h(label)}<select id="${id}">${opts(list,v)}</select></label>`;
const btn=(text,id='',cls='primary')=>`<button type="button" id="${id}" class="${cls}">${h(text)}</button>`;
const card=(title,html)=>`<section class="card"><h2>${h(title)}</h2>${html}</section>`;
const info=(text,kind='note')=>`<div class="${kind}">${h(text)}</div>`;
const tips=a=>(a||[]).map(x=>info(x,'alert')).join('');
const table=(head,rows)=>`<div class="table"><table><thead><tr>${head.map(t=>`<th>${h(t)}</th>`).join('')}</tr></thead><tbody>${rows.map(row=>`<tr>${row.map(t=>`<td>${t}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
const stats=items=>`<div class="stats">${items.map(([k,v])=>`<div><small>${h(k)}</small><strong>${h(v)}</strong></div>`).join('')}</div>`;
function bars(items,perc=false){
 const max=Math.max(...items.map(r=>r[1]||0),1e-9);
 return `<div class="bars">${items.map(([label,x])=>`<div class="bar"><span title="${h(label)}">${h(label)}</span><div class="track"><i style="width:${100*(x||0)/max}%"></i></div><span>${perc?pct(x):fmt(x)}</span></div>`).join('')}</div>`;
}
function niceCeil(x){
 if(!(x>0)||!Number.isFinite(x))return 1;
 const p=Math.pow(10,Math.floor(Math.log10(x))),q=x/p;
 return (q<=1?1:q<=2?2:q<=2.5?2.5:q<=5?5:10)*p;
}
function binChart(f){
 const bins=f.bins||[];
 if(!bins.length)return info('当前规则没有可展示的分箱。');
 const W=840,H=310,L=64,R=66,T=28,B=88,width=W-L-R,height=H-T-B;
 const countMax=niceCeil(Math.max(0,...bins.map(b=>Number.isFinite(b.n)?b.n:0)));
 const rateMax=niceCeil(Math.max(0,...bins.map(b=>Number.isFinite(b.rate)?b.rate:0)));
 const slot=width/Math.max(1,bins.length),barWidth=Math.max(4,Math.min(30,slot*.54));
 const yCount=n=>T+height*(1-n/countMax),yRate=r=>T+height*(1-r/rateMax);
 let grid='',marks='',line=[],labels='';
 for(const k of [0,.25,.5,.75,1]){
  const y=T+height*(1-k);
  grid+=`<line x1="${L}" x2="${W-R}" y1="${y}" y2="${y}" stroke="#dce6e9"/><text x="${L-8}" y="${y+4}" text-anchor="end" font-size="11" fill="#526776">${h(fmt(countMax*k,countMax<20?1:0))}</text><text x="${W-R+8}" y="${y+4}" font-size="11" fill="#8a5a16">${h(pct(rateMax*k))}</text>`;
 }
 bins.forEach((b,i)=>{
  const cx=L+slot*(i+.5),title=`${b.label}：记录 ${b.n==null?'已抑制':fmt(b.n)}，事件率 ${b.rate==null?'已抑制':pct(b.rate)}`;
  if(Number.isFinite(b.n)){
   const top=yCount(b.n);
   marks+=`<rect x="${cx-barWidth/2}" y="${top}" width="${barWidth}" height="${Math.max(0,T+height-top)}" rx="2" fill="#249879"><title>${h(title)}</title></rect>`;
  }else marks+=`<text x="${cx}" y="${T+height-6}" text-anchor="middle" font-size="10" fill="#8a5a16">抑制</text>`;
  if(Number.isFinite(b.rate))line.push([cx,yRate(b.rate),b]);
  const short=b.label.length>15?b.label.slice(0,14)+'…':b.label;
  labels+=`<text x="${cx}" y="${T+height+22}" text-anchor="end" font-size="11" fill="#526776" transform="rotate(-32 ${cx} ${T+height+22})"><title>${h(b.label)}</title>${h(short)}</text>`;
 });
 const points=line.map(p=>`${p[0]},${p[1]}`).join(' ');
 const dots=line.map(([x,y,b])=>`<circle cx="${x}" cy="${y}" r="3.5" fill="#d88718" stroke="#fff" stroke-width="1.2"><title>${h(b.label+'：事件率 '+pct(b.rate))}</title></circle>`).join('');
 return `<div class="combo-chart"><div class="chart-legend"><span><i class="legend-bar"></i>记录数（左轴）</span><span><i class="legend-line"></i>事件率（右轴）</span></div>
 <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${h(f.name)} 分箱记录数与事件率组合图">${grid}${marks}<polyline fill="none" stroke="#d88718" stroke-width="2.2" points="${points}"/>${dots}${labels}</svg></div>`;
}
function notice(text){$('notice').hidden=false;$('notice').textContent=text;clearTimeout(tipsTimer);tipsTimer=setTimeout(()=>$('notice').hidden=true,6500)}
function fault(e){if($('modal').open)$('modal-error').textContent=e.message;else notice(e.message)}
const on=(id,fn,event='click')=>{if($(id))$(id).addEventListener(event,async e=>{try{await fn(e)}catch(err){fault(err)}})};
async function api(path,data={},file=false){
 const res=await fetch('/api/'+path,{method:'POST',headers:{Authorization:'Bearer '+token,'Content-Type':file?'text/csv':'application/json'},body:file?data:JSON.stringify(data)});
 const obj=await res.json();
 if(!res.ok)throw Error(obj.error||'请求失败');
 return obj;
}
function dialog(title,body,action,cb,cancel='取消'){
 $('modal-title').textContent=title;$('modal-body').innerHTML=body;$('modal-error').textContent='';
 $('modal-footer').innerHTML=btn(cancel,'dismiss','')+(action?btn(action,'accept'):'');
 on('dismiss',()=>$('modal').close());
 on('accept',async e=>{const b=e.currentTarget;b.disabled=true;try{await cb();if(b.isConnected)$('modal').close()}finally{b.disabled=false}});
 if(!$('modal').open)$('modal').showModal();
}
on('close',()=>$('modal').close());
function confirmRun(action,args,body,dest=step){
 const prev=state.training&&['analyze','train','freeze'].includes(action)?info('此次更改将使当前候选和下游结果失效。可在版本记录中查看旧结果，已使用的测试集不会重置。','alert'):'';
 const req={project:state.id,revision:state.revision,key:riskKey(),action,args,approved:true};
 dialog('确认本次操作',body+prev,'确认执行',async()=>{const j=await api('run',req);watch(j.id,dest,state.id)});
}
async function watch(id,dest,pid){
 const ticket=++monitor;
 while(ticket===monitor){
  try{
   const j=await api('job',{id});
   if(ticket!==monitor)return;
   if(['succeeded','failed','cancelled'].includes(j.status)){
    $('status').innerHTML='';
    await loadProject(pid,j.status==='succeeded'?dest:step);
    if(j.status!=='succeeded')$('status').innerHTML=info(j.message,'alert');
    return;
   }
   $('status').innerHTML=`<div class="card"><div class="row"><b>${h(j.message)}　${fmt(j.progress*100,0)}%</b>${btn('取消任务','cancelJob','')}</div><progress max="1" value="${j.progress}"></progress></div>`;
   on('cancelJob',async()=>{await api('cancel',{id});notice('已请求取消，将在下一个安全点停止。')});
   await new Promise(resolve=>setTimeout(resolve,650));
  }catch(err){fault(err);return}
 }
}
function latest(s){return s?.report?4:s?.training?3:s?.features?2:s?.summary?1:0}
async function loadProject(id,dest){
 monitor++;
 const s=await api('state',{project:id});
 state=s;step=dest??latest(s);chosen=new Set(s.selected||[]);
 init=await api('init');
 render();
 if(s.job&&['queued','running','cancelling'].includes(s.job.status))watch(s.job.id,step,s.id);
 else if(guided&&(!s.job||s.job.status==='succeeded'))guide();
}
function guide(){
 const s=state;
 if(!s)return;
 const a=s.summary,t=s.training,v=t?.validation.metrics;
 let title,body,next,dest;
 if(!a){
  title='确认建模口径';body='已识别 '+s.dataset.columns.length+' 列。核对事件值和客户键，日期可不选。确认后才会划分。';next='配置字段';dest=0;
 }else if(!s.features){
  title='划分已冻结';body='当前可见 '+fmt(a.profile.n)+' 条，事件率 '+pct(a.profile.rate)+'。接下来只在训练段拟合分箱。';next='进入特征分析';dest=1;
 }else if(!t){
  title='核对入模变量';body='已分析 '+s.features.length+' 项，建议保留 '+chosen.size+' 项。请复核缺失、异常高 IV 及特征取值时点。';next='检查特征';dest=1;
 }else if(s.report){
  title='评审草稿已生成';body='请在本机查看，核对证据缺口与有效期。';next='查看报告入口';dest=4;
 }else{
  title=s.test?'测试评估完成':s.locked?'候选已锁定':s.shap?'贡献加和已校验':'开发验证已完成';
  body='开发验证 AUC '+fmt(v.auc)+'，AP '+fmt(v.ap)+'，事件率 '+pct(v.rate)+'。'+(s.test?'可检查测试表现与解释，或生成报告。':s.locked?'解封只允许使用一次，确认前请完成选优。':s.shap?'可先整理草稿，也可在确认所有选优完成后锁定。':'请检查校准及月度表现，并选择 SHAP 样本范围。');
  next=s.test?'整理报告':'查看验证';dest=s.test?4:3;
 }
 dialog(title,info(body),next,()=>navigate(dest),'留在当前页');
}
function nav(){
 $('context').textContent=state?state.name+'　/　版本 '+state.revision+' · '+stages[state.stage]:'个人工作区　/　新建实验';
 $('mode').innerHTML=`<span class="tag">${state?(state.synthetic?'合成数据':state.strict?'严格模式':'探索模式'):'本机处理'}</span>`;
 $('flow').innerHTML=titles.map((t,i)=>`<button data-step="${i}" aria-current="${step===i}"><b>${i+1}</b>${t}</button>`).join('');
 $('steps').innerHTML=titles.map((t,i)=>`<button data-step="${i}" class="${step===i?'current':latest(state)>i?'done':''}"><b>${i+1}</b>${t}</button>`).join('<i></i>');
 $('recent').innerHTML=init.projects.map(p=>`<button data-id="${p.id}" title="${h(p.name)}" aria-current="${state?.id===p.id}">${h(p.name)}</button>`).join('')||'<span class="tiny">　暂无实验</span>';
 $('title').textContent=titles[step];$('subtitle').textContent=subtitles[step];
}
function render(){
 nav();const ready=latest(state);
 if(step>ready&&!(step===4&&state?.training)){$('content').innerHTML=card('先完成上一步',`<p>${h(subtitles[ready])}</p><div class="actions">${btn('前往'+titles[ready],'go')}</div>`);on('go',()=>navigate(ready));return}
 [explore,featurePage,trainPage,validationPage,reportPage][step]();
}
function navigate(i){step=i;render();window.scrollTo(0,0)}
document.addEventListener('click',e=>{
 const target=e.target.closest('button');if(!target)return;
 if(target.dataset.step!==undefined)navigate(+target.dataset.step);
 if(target.dataset.id)loadProject(target.dataset.id).catch(fault);
});
on('guided',()=>{guided=!guided;$('guided').textContent=guided?'关闭引导':'分步引导';if(guided&&state)guide();else notice(guided?'导入后自动提示下一步。':'已关闭引导。')});
$('guided').textContent=guided?'关闭引导':'分步引导';
on('new',()=>{monitor++;state=null;chosen.clear();$('status').innerHTML='';navigate(0)});
on('history',()=>{
 if(!state)return notice('创建实验后即可查看版本。');
 dialog('版本记录 · '+state.name,table(['版本','状态','快照'],state.versions.map(v=>[v.rev,stages[v.stage],btn('查看','ver'+v.rev,'link')]))+
 '<h3>最近操作</h3>'+table(['操作','本机时间'],state.audit.map(r=>[h(r.action),new Date(r.at*1000).toLocaleString()])),null,null,'关闭');
 state.versions.forEach(v=>on('ver'+v.rev,async()=>{
  const s=await api('state',{project:state.id,revision:v.rev});
  dialog('版本 '+v.rev+' · '+stages[s.stage],info('历史版本只读，不会覆盖当前方案。')+
   (s.training?metricsView(s.training.validation):'')+comparison(s,state)+
   (s.features?table(['特征','IV','缺失率'],s.features.map(f=>[h(f.name),fmt(f.iv),pct(f.missing_rate)])):'')+
   `<pre>${h(JSON.stringify({划分:s.config,调整:s.rules,入模:s.selected,算法:s.training?.algo,参数:s.training?.params},null,2))}</pre>`+
   (s.report?.inactive?info("报告已撤销或已过期。"):s.report?reviewLink(s.report)+btn('撤销此报告','revokeOld',''):''),null,null,'关闭');
  if(s.report&&!s.report.inactive)on('revokeOld',()=>revokeReport(s.report.id));
 }));
});
function comparison(old,now){
 if(!old.training||!now.training||old.revision===now.revision)return '';
 if(JSON.stringify(old.config)!==JSON.stringify(now.config))return info('两个版本的样本划分配置不同，不能直接比较表现。','alert');
 const a=old.training,b=now.training;
 const x=a.validation.metrics,y=b.validation.metrics;
 const delta=(p,q)=>Number.isFinite(p)&&Number.isFinite(q)?fmt(q-p,6):'—';
 return '<h3>开发验证对比 · 当前减历史</h3>'+table(['指标','版本 '+old.revision,'当前版本 '+now.revision,'变化'],[
  ['算法',h(init.catalog[a.algo].label),h(init.catalog[b.algo].label),'—'],
  ...['auc','ks','ap','brier','logloss'].map(k=>[k.toUpperCase(),fmt(x[k],6),fmt(y[k],6),delta(x[k],y[k])])
 ])+info('开发集反复选优可能高估表现。差值未做显著性检验，Brier 与 LogLoss 越低越好。','callout');
}
function interpretSample(){
 const p=state.summary?.profile||{};
 dialog('样本结果解读',info('本机规则解读')+`<p>当前可见记录 ${fmt(p.n)}，事件率 ${pct(p.rate)}，候选字段 ${fmt(state.summary?.features?.length)}。</p>`+tips(state.summary?.warnings),null,null,'关闭');
}
function explore(){
 if(!state)return upload();
 if(!state.summary)return splitForm();
 const a=state.summary,p=a.profile;
 $('content').innerHTML=stats([[p.scope==='development'?'开发段记录':'探索记录',fmt(p.n)],['客户数',fmt(p.customers)],['事件率',pct(p.rate)],['候选变量',a.features.length]])+
 `<div class="cols">${card('分区统计',table(['分区','记录','事件','事件率'],Object.entries(a.counts).map(([k,r])=>[parts[k],fmt(r.n),fmt(r.events),pct(r.rate)]))+info(state.strict?'测试段已封存。开发期间不展示测试标签统计。':'探索模式可见测试分布，不构成独立验证。'))}
 ${card('样本结构',`<p>数值变量 <b>${p.types.numeric}</b>　分类变量 <b>${p.types.category}</b></p><h3>月度事件率</h3>`+(p.month_counts?.length?bars(p.month_counts.map(m=>[m.month,m.rate]),true):'<p class="muted">未指定日期，无跨期证据。</p>'))}</div>`+
 card('口径与下一步',`<p>目标　<b>${h(state.config.target)}</b>　事件值　${h(state.config.positive??'1')}　客户键　${h(state.config.group||'未设置')}</p>`+tips(a.warnings)+
 (state.holdout.exposed?info('此数据有探索记录，不能据此证明盲测独立性。','alert'):'')+
 `<div class="actions"><button id="sampleInterpret" class="primary">解读样本结果</button>${!state.strict?btn('重新划分','resplit',''):''}${btn('进入特征分析','next')}</div>`+
 card('补充评审口径数据',`<p class="muted">可在模型确认前或确认后上传额外 CSV。文件只保存在本机当前项目的 mdl 产物目录，并登记文件摘要。</p><input id="supplement" type="file" accept=".csv"><button id="attachSupplement" type="button">上传补充 CSV</button>`));
 on('sampleInterpret',()=>interpretSample());
 on('attachSupplement',async()=>{const f=$('supplement').files[0];if(!f)throw Error('请选择补充 CSV。');const q=new URLSearchParams({project:state.id,name:f.name,role:'review'});await api('attach?'+q,f,true);notice('补充 CSV 已保存并登记摘要。');});
 on('next',()=>navigate(1));on('resplit',splitForm);
}

function upload(){
 $('content').innerHTML=card('数据导入',`<div class="import">
 <label class="drop" id="zone" for="csv" tabindex="0">
 <svg viewBox="0 0 70 78" aria-hidden="true"><path d="M12 5H42L59 22V72H12Z M42 5V22H59" stroke="#699389" fill="white" stroke-width="2.5"/><path d="M25 30H46M25 37H46" stroke="#a3bdb4" stroke-width="2.5"/><rect x="4" y="43" width="48" height="23" rx="4" fill="#237d67"/><text x="12" y="60" fill="white" font-size="16" font-weight="600">CSV</text></svg>
 <b id="filename">拖放样本文件到此处</b><small>CSV · UTF-8 或 GB18030 · 最大 200 MiB；超过 500 MiB 请联系作者</small><span class="btn">选择本机文件</span></label>
 <input id="csv" type="file" accept=".csv" hidden>
 <div class="form">${field('实验名称','name','','text','placeholder="例如　新客授信评分"')}
 ${select('分析模式','strict',[['1','严格模式 · 分区后仅看开发段'],['0','探索模式 · 查看全部分布']],'1')}
 <small id="strictHint">训练、验证与测试分开保存，测试需锁定候选后才能查看。</small>
 <div>解读方式　<button id="setup" class="link">${h(provider||'本机规则')}　设置</button></div>
 ${btn('导入并配置样本','import')}${btn('用合成数据体验','demo','')}</div>
 <div class="guide"><h2>开始之前</h2>
 <b><span class="num">1</span>准备标签</b><p>表头唯一，至少包含目标与一个候选特征。仅支持二分类。</p>
 <b><span class="num">2</span>确认样本口径</b><p>月份可选。若同一客户多次出现，建议选择稳定的客户键。</p>
 <b><span class="num">3</span>保护数据</b><p>仅导入已授权数据。默认不调用外部服务，不在对话中上传原表。</p></div></div>`)+
 card('工作流程',`<div class="trio"><div><b><span class="num">1</span>冻结样本</b><p>按客户、月份或已有标记划分。</p></div><div><b><span class="num">2</span>筛选与训练</b><p>确认分箱和入模特征，再比较候选。</p></div><div><b><span class="num">3</span>验证与评审</b><p>分析 SHAP，复核并生成只读报告。</p></div></div>`);
 let file;
 function pick(f){if(!f||!f.name.toLowerCase().endsWith('.csv')||!f.size||f.size>209715200)throw Error(f&&f.size>524288000?'文件超过 500 MiB，请联系作者评估大文件方案。':'请选择 200 MiB 以内非空 CSV 文件。');
  file=f;$('filename').textContent=f.name+' · '+fmt(f.size/1048576,2)+' MiB';if(!$('name').value)$('name').value=f.name.slice(0,-4)}
 on('csv',e=>pick(e.target.files[0]),'change');
 on('zone',e=>{if(e.key==='Enter')$('csv').click()},'keydown');
 on('zone',e=>{e.preventDefault();$('zone').classList.add('over')},'dragover');
 on('zone',()=>$('zone').classList.remove('over'),'dragleave');
 on('zone',e=>{e.preventDefault();$('zone').classList.remove('over');pick(e.dataTransfer.files[0])},'drop');
 on('strict',()=>$('strictHint').textContent=$('strict').value==='1'?'开发期隐藏测试统计。':'探索会永久记录为已查看全体统计，不再主张盲测独立性。','change');
 on('setup',settings);
 on('demo',async e=>{e.currentTarget.disabled=true;try{await loadProject((await api('demo')).id)}finally{if($('demo'))$('demo').disabled=false}});
 on('import',async()=>{
  if(!file||!$('name').value.trim())throw Error('请选择文件并填写实验名称。');
  const q=new URLSearchParams({name:$('name').value.trim(),strict:$('strict').value});
  dialog('本机导入确认',info('确认具有处理此文件的权限。原表将保存在本机私有数据目录，未自动清理。'+$('strictHint').textContent),'确认导入',async()=>{
   $('accept').textContent='正在检查…';await loadProject((await api('upload?'+q,file,true)).id);
  });
 });
}
function splitForm(){
 const a=state.dataset,c=state.config||a.suggested,b=state.business||{},list=[['','不指定'],...a.columns];
 $('content').innerHTML=card('字段角色　·　'+a.columns.length+' 列',`<div class="trio">
 ${select('目标列 *','target',[['','请选择目标'],...a.columns],c.target)}
 ${field('事件值','positive',c.positive??'1')}${field('非事件值','negative',c.negative??'0')}
 ${select('客户键（可选）','group',list,c.group)}${select('日期或月份（可选）','date',list,c.date)}${select('预设划分列（可选）','flag',list,c.flag)}</div>
 <p class="help" style="margin-top:12px">其他标签和空标签会隔离。选择的角色列不参与训练。请确认事件值的业务含义。</p>`)+
 card('划分方案',`<div class="form">${select('方式','modePicker',[['ratio','按比例'],['time','按时间'],['flag','按已有标记']],c.mode||'ratio')}${field('随机种子','seed',c.seed??init.defaults.seed,'number')}</div>
 <div id="splitOptions"></div><h3>成熟度核验（可选）</h3><div class="form">${field('数据截止月 YYYYMM','cutoff',c.cutoff||'')}${field('表现期月数','window',c.window||0,'number')}</div>`)+
 card('评审口径（可后续通过新实验补充）',`<div class="form">${field('用途及目标客群','purpose',b.purpose)}${field('好坏与灰样本定义','label',b.label)}${field('观察日与表现窗','period',b.window)}${field('适用限制与来源','limits',b.limits)}</div><div class="actions">${btn('确认并冻结划分','freeze')}</div>`);
 function options(){
  const mode=$('modePicker').value;
  $('splitOptions').innerHTML=mode==='ratio'?`<h3>比例合计须为 100%</h3><div class="trio">${['训练','验证','测试'].map((k,i)=>field(k+' %','r'+i,(c.ratios||init.defaults.split_ratios)[i],'number')).join('')}</div>`+info('指定客户键后按客户哈希划分，实际行数比例可能略有偏差。未指定时按事件值分层。'):
   mode==='time'?`<h3>时间边界</h3><div class="form">${field('训练末月 YYYYMM','te',c.train_end||'')}${field('验证末月 YYYYMM','ve',c.validation_end||'')}</div>`+info('须选择日期，余下较晚月份作为测试。跨段客户仅保留最早所属段记录。'):
   `<h3>标记映射</h3><label class="field">每行填 原值=分区，支持 train、validation、test<textarea id="mapping">${h(Object.entries(c.flag_map||{train:'train',validation:'validation',test:'test'}).map(([k,v])=>k+'='+v).join('\n'))}</textarea></label>`;
 }
 options();on('modePicker',options,'change');
 on('freeze',()=>{
  const config=Object.fromEntries(['target','positive','negative','group','date','flag','cutoff'].map(k=>[k,$(k).value.trim()]));
  if(!config.target)throw Error('请指定目标列。');
  config.mode=$('modePicker').value;config.seed=+$('seed').value;config.window=+$('window').value;
  if(config.mode==='ratio')config.ratios=[0,1,2].map(i=>+$('r'+i).value);
  if(config.mode==='time'){config.train_end=$('te').value;config.validation_end=$('ve').value}
  if(config.mode==='flag'){
   const lines=$('mapping').value.trim().split('\n').map(l=>l.split('=').map(x=>x.trim()));
   if(lines.some(l=>l.length!==2)||new Set(lines.map(l=>l[0])).size!==lines.length)throw Error('标记映射不可重复，每行应为 原值=分区。');
   config.flag_map=Object.fromEntries(lines);
  }
  const business={purpose:$('purpose').value,label:$('label').value,window:$('period').value,limits:$('limits').value};
  confirmRun('freeze',{config,business},info('目标 '+config.target+'，事件值 '+config.positive+'。'+(state.strict?'严格模式冻结后不能改分区。':'当前为探索模式。'))+`<pre>${h(JSON.stringify(config,null,2))}</pre>`,0);
 });
}
function featurePage(){
 if(!state.features){
  $('content').innerHTML=card('开始计算训练段画像',info('共 '+state.summary.features.length+' 个可分析字段。按等频十分位切分数值列，分类变量按频数合并，缺失单列，后续可逐项调整。')+`<div class="actions">${btn('计算特征画像与 IV','analyze')}</div>`);
  on('analyze',()=>confirmRun('analyze',{rules:{}},info('只使用训练段拟合边界、WOE 和 IV，不读取测试段。'),1));return;
 }
 const rows=state.features;
 $('content').innerHTML=stats([['候选字段',rows.length],['缺失过半',rows.filter(f=>f.missing_rate>.5).length],['IV ≥ 0.5',rows.filter(f=>f.iv>=.5).length],['当前入模',chosen.size]])+
 card('变量筛选',`<div class="row"><div class="controls"><input id="query" placeholder="搜索变量" aria-label="搜索变量"><select id="sort" aria-label="排序">${opts([['iv','IV 降序'],['missing_rate','缺失率降序'],['source','原始顺序']],'iv')}</select></div><div class="controls">${btn('按建议选择','recommend','')}${btn('清空','clear','')}</div></div>
 <div id="features"></div><div class="actions"><span id="count"></span>${btn('配置模型训练','next')}</div>`)+
 info('IV 表示当前分箱对两类样本的区分度。高 IV 需复查未来信息与代理标签。点击字段名查看分箱、分位数和调整方式。','callout');
 function draw(){
  const q=$('query').value.toLowerCase(),sort=$('sort').value;
  let list=rows.map((f,i)=>({...f,i})).filter(f=>f.name.toLowerCase().includes(q));
  if(sort!=='source')list.sort((a,b)=>b[sort]-a[sort]);
  $('features').innerHTML=table(['入模','特征','建议','类型','IV','缺失率','唯一值','均值','标准差','CV','中位数','最小','最大'],list.map(f=>[
   `<input aria-label="入模 ${h(f.name)}" type="checkbox" id="pick${f.i}" ${chosen.has(f.name)?'checked':''} ${!f.usable?'disabled':''}>`,
   `<button type="button" id="f${f.i}" class="feature-name link" title="查看 ${h(f.name)} 的分箱、WOE 与历史">${h(f.name)}</button>`, `<span class="tag ${f.adjusted?'manual-adjusted ':''}${f.recommendation==='保留'?'':'warn'}">${f.adjusted?'手动调整 · ':''}${h(f.recommendation)}${f.adjustment_count?` · 调整 ${f.adjustment_count} 次`:''}</span>`,f.kind==='numeric'?'数值':'分类',
   fmt(f.iv),pct(f.missing_rate),fmt(f.unique),...[f.mean,f.std,f.cv,f.median,f.min,f.max].map(v=>fmt(v))]));
  function update(){$('count').textContent='已选 '+chosen.size+' 项';document.querySelector('.stats>div:last-child strong').textContent=chosen.size}
  list.forEach(f=>{on('f'+f.i,()=>editFeature(f));on('pick'+f.i,e=>{if(e.target.checked)chosen.add(f.name);else chosen.delete(f.name);update()},'change')});
  update();
 }
 draw();on('query',draw,'input');on('sort',draw,'change');on('clear',()=>{chosen.clear();draw()});on('recommend',()=>{chosen=new Set(rows.filter(f=>f.usable&&f.recommendation==='保留').map(f=>f.name));draw()});
 on('next',()=>{if(!chosen.size)throw Error('至少勾选一个可用变量。');navigate(2)});
}

function numbers(value){
 const data=value.trim()?value.trim().split(/[,，\s]+/).map(Number):[];
 if(data.some(x=>!Number.isFinite(x)))throw Error('请使用逗号分隔的数值。');
 return data;
}
function editFeature(f){
 const num=f.kind==='numeric', r=state.rules[f.name]||{};
 const versions=((state.feature_versions&&state.feature_versions[f.name])||f.versions||[]).map(v=>({
  ...v,active:v.id===f.version_id,number:v.number,iv:v.analysis?.iv??v.iv
 }));
 const limit=init.defaults.feature_adjustment_limit||5;
 const detail=num?table(['统计量','值','统计量','值'],[['均值',fmt(f.mean),'标准差',fmt(f.std)],['最小',fmt(f.min),'最大',fmt(f.max)],['P1',fmt(f.p01),'P99',fmt(f.p99)],['P5',fmt(f.p05),'P95',fmt(f.p95)],['P25',fmt(f.p25),'P75',fmt(f.p75)],['中位数',fmt(f.median),'CV',fmt(f.cv)]]):'';
 const bins=table(['区间 / 类别','记录','事件','事件率','WOE','IV'],f.bins.map(b=>[h(b.label),fmt(b.n),fmt(b.events),pct(b.rate),fmt(b.woe),fmt(b.iv)]));
 const woeChart=bars(f.bins.filter(b=>Number.isFinite(b.woe)).map(b=>[b.label,b.woe]));
 const history=versions.length?'<h3>规则版本与调整历史 · 当前 v'+f.version_number+'</h3>'+
  table(['版本','状态 / 来源','当时 IV','规则','原因','时间','操作'],versions.map((v,i)=>[
   'v'+v.number,v.active?'当前':'历史 · '+(v.kind==='adjust'?'手工调整':v.kind==='global'?'全量重分析':'初始'),fmt(v.iv),
   `<span title="${h(JSON.stringify(v.rules||{}))}">${h(JSON.stringify(v.rules||{}))}</span>`,h(v.reason||'—'),
   v.created_at?new Date(v.created_at*1000).toLocaleString():'—',v.active?'—':btn('用于训练','usev'+i,'link')])):
  info('暂无规则版本。');
 const cap=(k,title)=>`<div>${select(title,k+'Kind',[['value','常数'],['q','分位点（0 到 1）']],r[k+'_q']!=null?'q':'value')}${field('留空不截断',k,r[k+'_q']??r[k]??'','number','step="any"')}</div>`;
 const form=field('最大自动箱数（2–20）','maxBins',r.max_bins??10,'number')+(num?
 select('分箱方式','method',[['quantile','等频'],['width','等距'],['tree','监督树'],['manual','手工切点']],f.method)+
 field('手工切点（升序，逗号分隔）','cuts',f.cuts.join(', '))+field('特殊值并入缺失','special',(r.special||[]).join(', '))+
 select('缺失处理','fill',[['missing','缺失单箱'],['median','中位数'],['mean','均值'],['custom','常数']],typeof r.fill==='number'?'custom':r.fill||'missing')+
 field('常数填充值','constant',typeof r.fill==='number'?r.fill:0,'number','step="any"')+cap('lower','下限盖帽')+cap('upper','上限盖帽'):
 field('合并别名，例如 C01+C02,C03','groups',(r.groups||[]).map(g=>g.join('+')).join(',')))+
 field('本次调整原因（用于评审记录）','adjustReason','');
 dialog(f.name,info(`当前为规则 v${f.version_number}，已单独调整 ${f.adjustment_count} / ${limit} 次。`,'callout')+
  tips(f.warnings)+detail+(f.related?.length?info('分析时点秩相关 '+f.related.map(x=>x.name+' '+fmt(x.rho)).join('，')):'')+
  '<h3>分箱记录数与事件率 · 训练段 · 规则 v'+f.version_number+'</h3>'+binChart(f)+bins+
  '<h3>WOE 与 IV</h3>'+woeChart+history+'<h3>编辑当前特征规则</h3><div class="form">'+form+'</div>'+
  info('只重算当前特征并生成新的不可变规则版本；其他特征的规则、统计、调整次数与历史不变。应用后当前候选需要重新训练，已使用的测试集不会重置；旧版本和旧报告仍可查看。','callout'),
  '仅应用当前特征',async()=>{
  const rule={max_bins:+$('maxBins').value};
  if(num){
   rule.method=$('method').value;
   if(rule.method==='manual')rule.cuts=numbers($('cuts').value);
   rule.special=numbers($('special').value);
   rule.fill=$('fill').value==='custom'?+$('constant').value:$('fill').value;
   for(const x of ['lower','upper'])if($(x).value!=='')rule[x+($(x+'Kind').value==='q'?'_q':'')]=+$(x).value;
  }else if($('groups').value.trim())rule.groups=$('groups').value.split(/[,，]/).map(g=>g.split('+').map(x=>x.trim()));
  const req={project:state.id,revision:state.revision,action:'adjust_feature',key:riskKey(),approved:true,
   args:{feature:f.name,parent_version:f.version_id,rule,reason:$('adjustReason').value}};
  watch((await api('run',req)).id,1,state.id);
 },'返回');
 versions.forEach((v,i)=>{if(!v.active)on('usev'+i,()=>confirmRun('use_version',{feature:f.name,version_id:v.id},
  info(`切换到规则 v${v.number} 用于后续训练。此操作不会新增调整次数，也不会改变其他特征版本。`, 'callout'),1));});
 if((f.adjustment_count||0)>=limit&&$('accept')){$('accept').disabled=true;$('accept').title='当前特征已达到调整上限，请选择已有版本用于训练。'}
 if(num){
  function conditional(){$('cuts').disabled=$('method').value!=='manual';$('constant').disabled=$('fill').value!=='custom'}
  conditional();on('method',conditional,'change');on('fill',conditional,'change');
 }
}
function screeningFor(algo,current){
 const methods=Object.entries(init.screening?.[algo]||{});
 const available=methods.filter(([,v])=>v.available);
 const chosen=available.some(([id])=>id===current)?current:'none';
 return {options:available.map(([id,v])=>[id,v.label]),chosen,
  unavailable:methods.filter(([id,v])=>!v.available&&id!=='none').map(([id,v])=>v.label+'：'+v.reason)};
}
function screeningView(t){
 const e=t.screening;
 if(!e)return t.screening_trace?.length?'<h3>旧格式筛选轨迹（非完整算法证据）</h3>'+table(['步','特征','训练段信号','理由'],t.screening_trace.map(r=>[r.step,h(r.feature),fmt(r.score,6),h(r.reason)])):'';
 return '<h3>特征筛选过程 · '+h(e.requested)+'</h3>'+info('实现：'+(e.implementation||'—')+'；输入变换：'+h(e.input?.transform||'—')+'；停止原因：'+h(e.result?.stop_reason||'—')+(e.input?.validation_used?'；开发验证分布/指标已用于筛选诊断，验证集不再独立。':''),'callout')+
  table(['步骤','状态','实现','分区','输入→输出','参数','剔除 / 说明'],(e.steps||[]).map(s=>{
   const impl=typeof s.implementation==='string'?s.implementation:(s.implementation?.name||'—');
   const reasons=(s.reasons||[]).map(r=>`${r.feature||''}${r.code?'：'+r.code:''}${r.detail?'（'+r.detail+'）':''}`).join('；')||s.reason||'—';
   return [h(s.title||s.id),h(s.status||'—'),h(impl),h(s.partition||'—'),fmt(s.input?.count??'—')+' → '+fmt(s.output?.count??'—'),h(JSON.stringify(s.params||{})),h(reasons)];
  }));
}
function trainPage(){
 const last=state.training,variants=Object.entries(init.catalog).map(([id,c])=>[id,c.label+(c.available?'':' · 缺少依赖')]);
 const strategies=[['fixed','固定参数'],['grid','网格搜索'],['random','随机搜索'],['tpe',init.tpe?'Optuna TPE':'Optuna TPE · 未安装']];
 const initialAlgo=last?.algo||init.defaults.algorithm,screen0=screeningFor(initialAlgo,last?.selection_method||'none');
 $('content').innerHTML=card('入模清单 · '+chosen.size+' 个变量',
 `<div class="model-entry-head"><b>训练前清单复核</b>${btn('修改特征','change','link')}</div><div class="controls">${[...chosen].map(n=>{const f=state.features.find(x=>x.name===n);return `<span class="tag ${f?.adjusted?'manual-adjusted':''}">${h(n)}${f?.version_number?' · 规则 v'+f.version_number:''}${f?.adjusted?' · 手动调整':''}</span>`}).join('')}</div>`+
 info('本次训练固定使用的规则版本集：'+(state.current_rule_set||'—')+'。训练请求会显式携带该版本集，报告可回指每个特征的规则版本。','callout')+
 (state.features.some(f=>chosen.has(f.name)&&f.recommendation==='观察')?info('存在观察项，请核对特殊值、变量时点和冗余。','alert'):'')+
 info('对全部算法统一应用训练段 WOE 转换。自动筛选建议仅供参考。','callout'))+
 card('算法与参数',`<div class="form">${select('模型算法','algo',variants,last?.algo||init.defaults.algorithm)}${select('寻参方式','search',strategies,'fixed')}
 ${select('开发验证选优指标','objective',[['ap','AP · 平均精确率'],['ks','KS · 区分度'],['auc','ROC AUC']],last?.objective||init.defaults.objective)}
 ${select('特征筛选策略','screening',screen0.options,screen0.chosen)}
 ${field('筛选后最多变量','maxFeatures',last?.max_features??Math.min(20,chosen.size),'number','min="1"')}
 ${field('风险阈值（概率）','threshold',last?.threshold??init.defaults.threshold,'number','step="any"')}${field('最多试验（1–50）','budget',init.defaults.trial_budget,'number')}${field('随机种子','seed',init.defaults.seed,'number')}</div>
 <div id="algorithm"></div><div id="screenNotes"></div><div class="actions"><span id="estimate" class="muted"></span>${btn('预览并训练','fit')}</div>`)+
 (last?card('当前候选 · '+init.catalog[last.algo].label,trialTable(last)+screeningView(last)+
 `<div class="actions">${btn('查看验证','toVal')}</div>`):'');
 on('change',()=>navigate(1));on('toVal',()=>navigate(3));
 function renderParams(){
  const algo=$('algo').value,c=init.catalog[algo],fixed=$('search').value==='fixed';
  $('budget').disabled=fixed;
  const sc=screeningFor(algo,$('screening').value);
  $('screening').innerHTML=opts(sc.options,sc.chosen);
  $('screenNotes').innerHTML=(sc.unavailable.length?info('该方法虽在目录中但对当前算法不可用：'+sc.unavailable.join('；')+'。系统不会用代理算法替代。','alert'):'')+
   (sc.chosen==='shap_backward'?info('原生树 SHAP 后向剔除以训练段拟合/解释，在开发验证段评估候选子集；不会读取测试段，但验证集不再独立。','callout'):'');
  $('algorithm').innerHTML=(!c.available?info(c.reason,'alert'):'')+($('search').value==='tpe'&&!init.tpe?info('请安装增强依赖后启用 TPE。','alert'):'')+
  '<h3>初始值'+(fixed?'':'与离散搜索空间')+'</h3><div class="form">'+Object.entries(c.params).map(([k,p])=>{
   const val=last?.algo===algo?last.params[k]??p.default:p.default;
   return `<div>${field(p.label+'　'+k,'p_'+k,val,'number',`step="${p.type==='int'?1:'any'}" min="${p.min}" max="${p.max}"`)}<small>${p.min} 至 ${p.max}</small></div>`+
    (fixed?'':field('候选值（逗号分隔，留空固定）','s_'+k,p.space.join(', ')));
  }).join('')+'</div>'+info('试验按验证段主指标最大值选优。时间预算 30 分钟，在当前试验结束后检查。GBDT 大样本建议先用较少树数。','callout');
  $('fit').disabled=!chosen.size||!c.available||($('search').value==='tpe'&&!init.tpe);
  $('estimate').textContent=fixed?'单次训练':'仅使用开发段寻参';
 }
 renderParams();on('algo',renderParams,'change');on('search',renderParams,'change');
 on('fit',()=>{
  const algo=$('algo').value,method=$('search').value,params={},space={};
  for(const k of Object.keys(init.catalog[algo].params)){
   const el=$('p_'+k);if(el.value===''||!el.checkValidity())throw Error('请检查参数 '+k);
   params[k]=+el.value;
   if(method!=='fixed'&&$('s_'+k).value.trim())space[k]=numbers($('s_'+k).value);
  }
  if(method!=='fixed'&&!Object.keys(space).length)throw Error('至少配置一个搜索范围。');
  const args={algo,params,method,space,budget:method==='fixed'?1:+$('budget').value,objective:$('objective').value,threshold:+$('threshold').value,seed:+$('seed').value,selected:[...chosen],selection_method:$('screening').value,max_features:+$('maxFeatures').value,rule_set_id:state.current_rule_set};
  const n=Object.values(space).reduce((a,b)=>a*new Set(b).size,1);
  confirmRun('train',args,info(init.catalog[algo].label+' · 训练段拟合，验证段选优，最多 '+Math.min(n,args.budget)+' 次训练。测试集不会参与。')+
    `<pre>${h(JSON.stringify(args,null,2))}</pre>`,3);
 });
}
function trialTable(t){
 return table(['试验','AUC','KS','AP','参数'],t.trials.map(r=>[r.number===t.winner?'✓ '+r.number:r.number,fmt(r.metrics.auc),fmt(r.metrics.ks),fmt(r.metrics.ap),h(JSON.stringify(r.params))]));
}
function metricsView(result){
 const m=result.metrics;
 return stats([['ROC AUC',fmt(m.auc)],['KS（全量阈值）',fmt(m.ks)],['AP',fmt(m.ap,6)],['Brier',fmt(m.brier,6)]]);
}
function curve(result,type){
 if(type==='ks'){
  const k=result.ks;
  if(!k||!k.curve?.length)return info('样本支持不足，暂不展示分组 KS 曲线。','alert');
  const maxRaw=Math.max(0,...k.curve.map(p=>Number.isFinite(p.ks)?p.ks:0));
  const minRaw=Math.min(0,...k.curve.map(p=>Number.isFinite(p.ks)?p.ks:0));
  const hi=niceCeil(maxRaw>0?maxRaw:.05),lo=minRaw<0?-niceCeil(-minRaw):0;
  const X=x=>37+346*x,Y=y=>190-168*(y-lo)/(hi-lo);
  const ticks=[0,1,2,3,4].map(i=>lo+(hi-lo)*i/4);
  const grid=ticks.map(y=>`<line x1="37" x2="383" y1="${Y(y)}" y2="${Y(y)}" stroke="#dce6e9"/><text x="4" y="${Y(y)+4}" font-size="11" fill="#526776">${h(fmt(y,3))}</text>`).join('')+
   [0,.25,.5,.75,1].map(x=>`<text x="${X(x)}" y="207" text-anchor="middle" font-size="11" fill="#526776">${x}</text>`).join('');
  const pts=k.curve.map(p=>`${X(p.share)},${Y(p.ks)}`).join(' ');
  const label='累计样本占比 / 累计坏好差（KS）';
  return `<svg viewBox="0 0 400 226" role="img" aria-label="${label}" class="chart">${grid}
   ${lo<0?`<line x1="37" x2="383" y1="${Y(0)}" y2="${Y(0)}" stroke="#8e9eab" stroke-dasharray="3 3"/>`:''}
   <polyline fill="none" stroke="#b56b0c" stroke-width="2.5" points="${pts}"/>
   ${k.curve.map(p=>`<circle r="3" cx="${X(p.share)}" cy="${Y(p.ks)}" fill="#d88718"><title>累计占比 ${fmt(p.share)} / KS ${fmt(p.ks)}</title></circle>`).join('')}</svg>
   <small>横轴为累计样本占比，纵轴为累计坏样本占比减累计好样本占比。纵轴最大值自动取 ${h(fmt(hi,3))}；分组 KS ${h(fmt(k.ks,3))}，全量阈值 KS ${h(fmt(k.exact_ks,3))}。方向：预测概率由高到低，同分不拆，低支持相邻段合并。</small>`;
 }
 if(!result.curve.length)return info('样本支持不足，暂不展示分段曲线。','alert');
 const points=result.curve.map(p=>type==='roc'?[p.fpr,p.tpr]:type==='pr'?[p.tpr,p.precision]:[p.share,Math.abs(p.tpr-p.fpr)]);
 const label=type==='roc'?'假阳性率 / 真阳性率':type==='pr'?'召回率 / 精确率':'累计占比 / KS 差值';
 return `<svg viewBox="0 0 400 226" role="img" aria-label="${label}" class="chart">
 ${[0,.25,.5,.75,1].map(x=>`<line x1="37" x2="383" y1="${190-168*x}" y2="${190-168*x}" stroke="#dce6e9"/><text x="4" y="${194-168*x}" font-size="11" fill="#526776">${x}</text><text x="${37+346*x}" y="207" text-anchor="middle" font-size="11" fill="#526776">${x}</text>`).join('')}
 ${type==='roc'?'<path d="M37 190L383 22" stroke="#b4c1ca" stroke-dasharray="4 4"/>':''}
 <polyline fill="none" stroke="#057956" stroke-width="2.5" points="${points.map(([x,y])=>(37+346*x)+','+(190-168*y)).join(' ')}"/>
 ${points.map(([x,y])=>`<circle r="3" cx="${37+346*x}" cy="${190-168*y}" fill="#087957"><title>${fmt(x)} / ${fmt(y)}</title></circle>`).join('')}</svg>
 <small>横轴与纵轴为${label}。图形采用合并后的分段点，顶部数值按全量计算。</small>`;
}
function ksTable(rows){
 return table(['段','预测概率区间','记录数','坏样本','好样本','样本占比','事件率','累计坏样本','累计坏占比','累计好样本','累计好占比','KS','Lift','累计Lift','累计捕获率'],
  rows.map(r=>[r.band,`${fmt(r.lower,4)}–${fmt(r.upper,4)}`,fmt(r.n),fmt(r.events),fmt(r.goods),pct(r.share),pct(r.event_rate),
   fmt(r.cum_events),pct(r.cum_event_share),fmt(r.cum_goods),pct(r.cum_good_share),fmt(r.ks),fmt(r.lift),fmt(r.cumulative_lift),pct(r.cum_capture_rate)]));
}

function validationPage(){
 const t=state.training,x=state.shap,available=[['validation','开发验证段'],['train','训练段']];
 if(state.test)available.push(['test','测试段']);
 const scoped=state.test?'test':'validation';
 $('content').innerHTML=card(init.catalog[t.algo].label+'　·　候选 '+t.winner,
  `<div class="controls">${select('评价分区','scope',available,scoped)}${select('曲线','curve',[['roc','ROC'],['pr','精确率与召回率'],['ks','KS 差值']],'roc')}${select('分段数','bandCount',[['5','5 组'],['10','10 组'],['20','20 组']],'10')}${field('切割点','bandCuts','','text','placeholder="例如 0.1,0.2,0.3"')}${btn('应用分段','applyBands','')}${btn('查看试验','trials','')}${btn('解读结果','interpret','')}</div>`+
  (t.converged===false?info('优化器未收敛，复核迭代预算后再作判断。','alert'):'')+`<div id="evidence" style="margin-top:16px"></div>`)+
 card('SHAP · 特征贡献',`<div class="form">${select('解释范围','exScope',available.filter(v=>v[0]!=='train'),x?.part||scoped)}
 ${select('抽样策略','strategy',[['random','均匀随机'],['enriched','事件富集 · 按总体加权'],['all','全量计算']],'random')}
 ${field('样本量（至少 30 条）','limit',init.defaults.shap_limit,'number')}${field('抽样种子','seed',init.defaults.seed,'number')}</div>
 <div id="sampleHint"></div><div class="actions">${btn('计算 SHAP','explain')}</div>`+
 (x?`<h3>${parts[x.part]} · ${h(x.method)} · ${h(x.scale)}</h3>
 <p>解释 ${fmt(x.n)} / ${fmt(x.population)} 条，事件 ${fmt(x.events)} 条，贡献加和最大误差 ${h(Number(x.max_error).toExponential(2))}。</p>
 <p class="muted">${x.n===x.population?'全量':x.stratified?'分层抽样 · 按总体加权':'均匀随机'}　种子 ${fmt(x.seed,0)}　基准输出 ${fmt(x.base_value,6)}。按平均绝对贡献排序，只解释模型行为。不同输出尺度的贡献不可直接比较。</p>
 <div class="controls">${select('显示变量数','top',[['10','前 10 项'],['20','前 20 项'],['999','全部']],'10')}</div><div id="importance"></div>`:info('建议先抽取 1,000 条。解释抽样不会改变全量验证分母。','callout')))+
 card('测试评估',info(state.test?'已完成测试评估。调整模型不重置测试使用记录。':state.locked?'候选已锁定。请确认所有选优工作结束再进行一次性评估。':'须先锁定候选、管线和策略阈值，才可读取测试。')+
 (state.exploratory||state.holdout.exposed?info('合成或探索数据仅供流程演练。','alert'):'')+
 `<div class="actions">${!state.locked?btn('锁定候选','lock',''):!state.test?btn('解封并评估测试集','evaluate',''):''}${btn('重新训练','retrain','')}${btn('整理评审报告','toReport')}</div>`);
 function draw(){
  const scope=$('scope').value,r=scope==='test'?state.test:t[scope],m=r.metrics;
  const segmented=r.ks&&r.ks.rows&&r.ks.rows.length?
   '<h3>KS 明细 · 高风险到低风险</h3>'+info(`分组口径：${r.ks.grouping==='probability_cut'?'概率切点':'按风险从高到低的等频排名分箱'}；请求 ${r.ks.requested_groups} 组，实际 ${r.ks.group_count} 组。分组 KS ${fmt(r.ks.ks)}，全量阈值 KS ${fmt(r.ks.exact_ks)}。方向：预测概率以降序进入累计；同分不拆，低支持相邻段合并。`,'callout')+ksTable(r.ks.rows):
   '<h3>风险分段 · 从高到低</h3>'+table(['段','记录','事件','事件率','预测均值','Lift','捕获率'],r.bands.map(b=>[b.band,fmt(b.n),fmt(b.events),pct(b.rate),pct(b.mean_prob),fmt(b.lift),pct(b.recall)]));
  $('evidence').innerHTML=metricsView(r)+`<div class="cols"><div>${curve(r,$('curve').value)}</div><div>${table(['证据','结果'],[
   ['有效记录',fmt(m.n)],['事件率',pct(m.rate)],['平均预测概率',pct(m.mean_prob)],['得分 PSI',fmt(r.psi)],['前 10% Lift',fmt(m.lift10)],['前 10% 捕获率',pct(m.recall10)],['校准斜率',fmt(r.calibration.slope)],['校准截距',fmt(r.calibration.intercept)]])}</div></div>`+
   info('风险阈值 '+fmt(t.threshold)+'　覆盖 '+pct(r.threshold.share)+'　事件率 '+pct(r.threshold.precision)+'　捕获率 '+pct(r.threshold.recall),'callout')+
   tips(r.warnings)+segmented+
   (r.monthly.length?'<h3>月度表现</h3>'+table(['月份','记录','事件率','AUC','KS','AP','PSI'],r.monthly.map(m=>[h(m.month),fmt(m.n),pct(m.rate),fmt(m.auc),fmt(m.ks),fmt(m.ap),fmt(m.psi)])):'<p class="muted">没有可用的分月数据。</p>');
 }
 function hint(){
  const m=($('exScope').value==='test'?state.test:t.validation).metrics;
  $('limit').disabled=$('strategy').value==='all';
  const n=$('limit').disabled?m.n:Math.min(m.n,+$('limit').value);
  $('sampleHint').innerHTML=info('母体 '+fmt(m.n)+' 条，拟解释 '+fmt(n)+' 条。均匀抽样预计含 '+fmt(n*m.rate,2)+' 条事件。'+(n>10000?'大样本可能耗时较久。':'')+(m.rate*n<10?'事件稀少，建议分层或扩大样本。':''),n*m.rate<10?'alert':'callout');
 }
 draw();hint();on('scope',draw,'change');on('curve',draw,'change');on('exScope',hint,'change');on('strategy',hint,'change');on('limit',hint,'input');
 if(x){
  function importance(){const a=x.importance.slice(0,+$('top').value);$('importance').innerHTML=bars(a.map(f=>[f.feature,f.value]))+table(['变量','平均绝对贡献','带方向均值'],a.map(f=>[h(f.feature),fmt(f.value,6),fmt(f.mean,6)]))}
  importance();on('top',importance,'change');
 }
 on('applyBands',()=>{const n=+$('bandCount').value;const cuts=numbers($('bandCuts').value);confirmRun('reband',{band_count:n,band_cuts:cuts},info('按新的分组规则重新计算训练和开发验证分段，不读取测试集。'),3);});
 on('trials',()=>dialog('参数与试验记录',trialTable(t),null,null,'关闭'));
 on('explain',()=>confirmRun('explain',{part:$('exScope').value,seed:+$('seed').value,limit:$('strategy').value==='all'?5000000:+$('limit').value,stratified:$('strategy').value==='enriched'},$('sampleHint').innerHTML));
 on('lock',()=>confirmRun('lock',{confirm:true},info('锁定 '+init.catalog[t.algo].label+'、'+state.selected.length+' 个特征、阈值 '+t.threshold+' 与当前数据版本。此步骤尚不读取测试段。')));
 on('evaluate',()=>confirmRun('evaluate',{confirm:true},info('测试访问会永久登记。测试结果可用于评审，继续调整后不能再次使用这批数据进行独立验证。','alert')));
 on('retrain',()=>confirmRun('refresh_eval',{},info('保留上一次模型结果到版本记录，并返回模型训练。当前测试结果不会被删除。'),2));on('toReport',()=>navigate(4));on('interpret',interpret);
}
function reviewLink(r){return `<a class="btn primary" target="_blank" rel="noopener" href="/review/${r.id}" data-review="${h(r.ticket)}">打开只读报告 ↗</a>`}
document.addEventListener('click',e=>{
 const a=e.target.closest('[data-review]');
 if(a){e.preventDefault();window.open(a.href+'#auth='+encodeURIComponent(a.dataset.review),'_blank','noopener,noreferrer')}
});
function revokeReport(id){
 dialog('撤销报告访问',info('该链接后续访问将被拒绝。已显示的内容无法收回。','alert'),'撤销访问',async()=>{
  await api('revoke',{id});notice('已撤销。可重新生成新报告。');
  if(step===4&&state?.report?.id===id&&$('revoke'))$('revoke').parentElement.textContent='已撤销。';
 });
}
function reportPage(){
 const r=state.report;
 $('content').innerHTML=card('评审材料',table(['审查内容','当前状态'],[
  ['模型候选',h(init.catalog[state.training.algo].label)+' · '+state.selected.length+' 个特征'],
  ['业务口径',Object.values(state.business||{}).every(Boolean)?'已填报，需复核':'待补充'],
  ['开发验证','已计算'],['SHAP',state.shap?'已校验加和':'缺少解释'],
  ['测试评估',state.test?'已计算':'未评估'],['独立性',state.synthetic||state.holdout.exposed?'合成或探索用途':'仍需独立复核']
 ] )+info('报告固定本次分析与证据缺口。仅供人工评审，不自动批准模型上线。普通浏览器无法阻止拍照或屏幕截取。','alert')+
 `<div class="actions">${field('有效期（1 至 90 天）','days',init.defaults.report_days,'number')}${btn('返回验证','back','')}${btn('生成评审草稿','make')}</div>`)+
 (r?.inactive?info('最近报告已撤销或已过期。可重新生成。','alert'):r?card('最近生成的报告',`<p>有效期至 ${new Date(r.expiry*1000).toLocaleString()}</p><div class="actions">${btn('撤销访问','revoke','')}${reviewLink(r)}</div>`):'');
 on('back',()=>navigate(3));on('make',()=>confirmRun('report',{days:+$('days').value},info('固定本次快照，保留已知限制并生成带水印的只读评审草稿。')));
 on('revoke',()=>revokeReport(r.id));
}
function settings(){
 dialog('解读服务',info('本机规则无需账号。外部服务仅发送达到披露门槛的开发指标，每次调用须预览并确认。')+
 `<div class="form">${select('服务商','provider',[['','本机规则'],['deepseek','DeepSeek'],['kimi','Kimi'],['zhipu','智谱'],['openai','OpenAI']],provider)}
 <div id="modelSelect"></div></div>${field('API 密钥 · 仅本次页面内存','apiKey','','password','autocomplete="off"')}
 <small>切换供应商需重新输入。刷新页面会清除密钥。只使用已获批准的账号。</small>`,'保存本次设置',()=>{
  const p=$('provider').value;
  const key=$('apiKey').value.trim()||(p===provider?suppliedKey:'');
  if(p&&!key)throw Error('请填写已授权的 API 密钥，或切换为本机规则。');
  provider=p;model=$('model')?.value||'';suppliedKey=p?key:'';
  $('apiKey').value='';if($('setup'))$('setup').textContent=(provider||'本机规则')+'　设置';
  notice('已更新。'+(p?'验证页可预览外发内容。':'本机解读已启用。'));
 });
 function fillModels(){
  const p=$('provider').value;
  $('modelSelect').innerHTML=p?select('模型','model',init.providers[p],model):'';
  $('apiKey').value='';$('apiKey').disabled=!p;
 }
 fillModels();on('provider',fillModels,'change');
}
on('settings',settings);
async function interpret(){
 const t=state.training;
 if(!provider){
  const r=t.validation.metrics;
  dialog('本机规则解读',info('训练与验证 AUC 差 '+fmt(t.train.metrics.auc-r.auc)+'。验证事件率 '+pct(r.rate)+'，前 10% 捕获率 '+pct(r.recall10)+'。'+(r.auc<.5?'核对评分方向。':'请结合稳定性、校准与阈值覆盖评审。'))+tips(t.validation.warnings),'设置外部服务',settings,'关闭');return;
 }
 const body={project:state.id,provider,model},p=await api('preview',body);
 dialog('授权本次外部解读',info('目的地 '+p.host+'。供应商可能保存或缓存请求，请确认机构已批准本次传输。','alert')+`<pre>${h(JSON.stringify(p.body,null,2))}</pre>`,'仅发送本次请求',async()=>{
  const r=await api('interpret',{...body,approved:true,nonce:p.nonce,apiKey:suppliedKey});
  dialog('解读结果',info(r.text),null,null,'关闭');
 });
}
async function start(){
 init=await api('init');
 const id=encodeArgs.get('project');
 if(id)await loadProject(id);else {
  render();
  if(guided)dialog('本机建模引导',info('请先选择本机 CSV 或合成演练，按需设置解读服务。每个环节均可暂停，关键操作由你确认。'),'开始',()=>{},'稍后');
 }
}
start().catch(e=>{$('content').innerHTML=info(e.message,'alert')});
