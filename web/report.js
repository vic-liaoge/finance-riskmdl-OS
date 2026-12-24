'use strict';
const $=id=>document.getElementById(id);
const id=location.pathname.split('/').pop();
const auth=new URLSearchParams(location.hash.slice(1)).get('auth')||sessionStorage.getItem('report:'+id);
if(auth)sessionStorage.setItem('report:'+id,auth);
history.replaceState(null,'',location.pathname);
const h=v=>String(v??'—').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt=x=>typeof x==='number'?x.toLocaleString('zh-CN',{maximumFractionDigits:6}):'—';
const pct=x=>typeof x==='number'?fmt(x*100)+'%':'—';
function table(headers,rows){
 return `<div class="table"><table><thead><tr>${headers.map(a=>`<th>${h(a)}</th>`).join('')}</tr></thead><tbody>${rows.map(r=>`<tr>${r.map(v=>`<td>${h(v)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
}
function ksTable(rows){
 return table(['段','预测概率区间','记录数','坏样本','好样本','样本占比','事件率','累计坏样本','累计坏占比','累计好样本','累计好占比','KS','Lift','累计Lift','累计捕获率'],
  rows.map(r=>[r.band,`${fmt(r.lower)}–${fmt(r.upper)}`,fmt(r.n),fmt(r.events),fmt(r.goods),pct(r.share),pct(r.event_rate),
   fmt(r.cum_events),pct(r.cum_event_share),fmt(r.cum_goods),pct(r.cum_good_share),fmt(r.ks),fmt(r.lift),fmt(r.cumulative_lift),pct(r.cum_capture_rate)]));
}
function evidenceHtml(e){
 if(!e)return '';
 const lineage=e.lineage||{}, training=e.training||{}, screening=e.screening;
 let html='<h2>证据附录</h2><p class="muted">以下证据由报告生成时的快照投影而来，不重新计算指标。页面、接口与报告共用同一份规则、KS、筛选和试验结果。</p>';
 html+='<h3>版本与血缘</h3>'+table(['证据','版本 / 指纹'],[
  ['报告快照',`${h(e.report?.id||'—')} · revision ${h(e.report?.revision??'—')}`],
  ['数据来源摘要',h(lineage.source_digest||'—')],['特征管线摘要',h(lineage.pipeline_digest||'—')],
  ['模型摘要',h(lineage.model_digest||'—')],
  ['规则版本集',h(lineage.rule_set?.id||training.rule_set?.id||'—')],
  ['规则版本集摘要',h(lineage.rule_set?.digest||training.rule_set?.digest||'—')],
  ['各特征使用版本',h(JSON.stringify((lineage.rule_set||training.rule_set||{}).feature_versions||{}))],
  ['测试访问状态',h(lineage.holdout?.state||'—')]]);
 if(e.limits&&e.limits.length)html+='<h3>已知限制</h3><ul>'+e.limits.map(x=>`<li>${h(x)}</li>`).join('')+'</ul>';
 const adjustments=(e.adjustments||[]).filter(a=>(a.history||[]).length>1);
 if(adjustments.length){
  html+='<h3>特征调整过程</h3>';
  for(const a of adjustments){
   html+=`<h4>${h(a.feature)}</h4>`+table(['版本','来源','时间','IV','缺失率','箱数','规则','原因'],a.history.map(v=>[
    'v'+v.number+(v.version_id===a.active_version_id?' · 当前':''),
    v.kind==='adjust'?'手工调整':v.kind==='global'?'全量重分析':'初始',
    v.created_at?new Date(v.created_at*1000).toLocaleString():'—',fmt(v.iv),pct(v.missing_rate),fmt(v.bin_count),
    h(JSON.stringify(v.rules||{})),h(v.reason||'—')]));
  }
 }
 if(screening){
  html+='<h3>特征筛选过程</h3><p>请求方法：'+h(screening.requested||screening.method||'—')+'；实现：'+h(screening.implementation||screening.contract||'—')+'；停止原因：'+h(screening.result?.stop_reason||screening.stop_reason||'—')+'</p>';
  html+=table(['步骤','状态','实现','分区','输入→输出','参数','剔除 / 说明'],(screening.steps||[]).map(s=>{
   const impl=typeof s.implementation==='string'?s.implementation:(s.implementation?.name||'—');
   const reasons=(s.reasons||[]).map(r=>`${r.feature||''}${r.code?'：'+r.code:''}${r.detail?'（'+r.detail+'）':''}`).join('；')||s.reason||'—';
   return [h(s.title||s.id),h(s.status||'—'),h(impl),h(s.partition||'—'),fmt(s.input?.count??'—')+' → '+fmt(s.output?.count??'—'),h(JSON.stringify(s.params||{})),h(reasons)];
  }));
 }
 if(training.trials&&training.trials.length)html+='<h3>模型训练迭代与候选</h3>'+table(['试验','状态','AUC','KS','AP','Brier','参数','胜出'],
  training.trials.map(t=>[t.number===training.winner?'✓ '+t.number:t.number,h(t.status||'ok'),fmt(t.metrics?.auc),fmt(t.metrics?.ks),fmt(t.metrics?.ap),fmt(t.metrics?.brier),h(JSON.stringify(t.params||{})),t.number===training.winner?'是':'—']));
 const labels=[['train','训练段'],['validation','开发验证段'],['test','测试段']];
 for(const [key,label] of labels){
  const result=(e.validation||{})[key];
  if(result&&result.ks&&result.ks.rows&&result.ks.rows.length)html+=`<h3>${label} KS 明细</h3><p class="muted">分组 ${h(result.ks.group_count)} 组（请求 ${h(result.ks.requested_groups)} 组）；分组 KS ${h(fmt(result.ks.ks))}，全量阈值 KS ${h(fmt(result.ks.exact_ks))}。</p>`+ksTable(result.ks.rows);
 }
 if(e.shap?.available){
  html+='<h3>SHAP 解释摘要</h3>'+table(['方法','范围','样本 / 母体','事件数','输出尺度','基准值','加和最大误差'],[
   [h(e.shap.method||'—'),h(e.shap.part||'—'),fmt(e.shap.n)+' / '+fmt(e.shap.population),fmt(e.shap.events),h(e.shap.scale||'—'),fmt(e.shap.base_value),fmt(e.shap.max_error)]]);
  html+=table(['变量','平均绝对贡献','带方向均值'],(e.shap.importance||[]).map(a=>[h(a.feature),fmt(a.value),fmt(a.mean)]));
 }else html+='<h3>SHAP 解释摘要</h3>'+table(['状态','说明'],[['未提供','没有通过加和校验的可用解释结果。']]);
 return html;
}
function draw(s){
 const t=s.training,x=s.shap,r=s.test||t.validation;
 const scopes=[['训练',t.train],['开发验证',t.validation]];
 if(s.test)scopes.push(['测试',s.test]);
 const cols=['分区','样本量','事件率','AUC','KS（全量阈值）','AP','Brier','PSI'];
 const metrics=table(cols,scopes.map(([k,a])=>[k,fmt(a.metrics.n),pct(a.metrics.rate),fmt(a.metrics.auc),fmt(a.metrics.ks),fmt(a.metrics.ap),fmt(a.metrics.brier),fmt(a.psi)]));
 $('report').innerHTML=`<div class="row"><b>Risk OS　/　模型管理</b><span class="tag warn">仅供本机评审</span></div><h1>${h(s.content.title)}</h1>
 <p>${h(s.name)}　·　版本 ${s.revision}　·　${h(t.backend)}　·　有效期至 ${new Date(s.expiry*1000).toLocaleString()}</p>
 <p class="muted">报告编号 ${h(id)}　　候选试验 ${t.winner}　　选优指标 ${h(t.objective.toUpperCase())}</p>`+
 s.content.sections.map((sec,i)=>{
  let html=`<h2>${h(sec.title)}</h2><p>${h(sec.body)}</p>`;
  if(i===2)html+=table(['入模变量','处理','缺失率','IV','建议'],s.features.map(f=>[f.name,f.method,pct(f.missing_rate),fmt(f.iv),f.recommendation]));
  if(i===3)html+=`<p>${h(JSON.stringify(t.params))}</p>`+metrics;
  if(i===4){
   if(r.ks&&r.ks.rows&&r.ks.rows.length){
    html+='<h3>KS 明细 · 高风险到低风险</h3><p class="muted">分组口径：'+(r.ks.grouping==='probability_cut'?'概率切点':'按风险从高到低的等频排名分箱')+'；请求 '+h(r.ks.requested_groups)+' 组，实际 '+h(r.ks.group_count)+' 组。分组 KS '+h(fmt(r.ks.ks))+'；全量阈值 KS '+h(fmt(r.ks.exact_ks))+'。同分不拆，低支持相邻段合并。</p>'+ksTable(r.ks.rows);
   }else{
    html+='<h3>风险分段</h3>'+table(['段','记录','事件','事件率','Lift','捕获率'],r.bands.map(b=>[b.band,b.n,b.events,pct(b.rate),fmt(b.lift),pct(b.recall)]));
   }
   if(r.monthly.length)html+='<h3>分月表现</h3>'+table(['月份','记录','事件率','AUC','KS','PSI'],r.monthly.map(m=>[m.month,fmt(m.n),pct(m.rate),fmt(m.auc),fmt(m.ks),fmt(m.psi)]));
  }
  if(i===5&&x)html+='<h3>SHAP 汇总 · '+(x.part==='test'?'测试段':'开发验证段')+'</h3>'+table(['变量','平均绝对贡献','带方向均值'],x.importance.map(a=>[a.feature,fmt(a.value),fmt(a.mean)]));
  return html;
 }).join('')+evidenceHtml(s.content.evidence);
 $('mark').innerHTML=Array(24).fill(`<span>Risk OS · ${h(id.slice(0,8))} · V${s.revision}</span>`).join('');
}
let timer;
async function verify(){
 try{
  const res=await fetch('/api/review/'+id,{method:'POST',headers:{'Authorization':'Bearer '+auth,'Content-Type':'application/json'},body:JSON.stringify({id})});
  const s=await res.json();
  if(!res.ok)throw Error(s.error);
  draw(s);
  timer=setTimeout(verify,Math.max(500,Math.min(60000,s.expiry*1000-Date.now())));
 }catch(e){$('report').textContent=e.message||'访问失败';$('mark').textContent=''}
}
for(const ev of ['copy','cut','contextmenu','dragstart'])document.addEventListener(ev,e=>e.preventDefault());
document.addEventListener('keydown',e=>{if((e.ctrlKey||e.metaKey)&&['c','s','p','a','x'].includes(e.key.toLowerCase()))e.preventDefault()});
document.addEventListener('visibilitychange',()=>{if(!document.hidden){clearTimeout(timer);verify()}});
verify();
