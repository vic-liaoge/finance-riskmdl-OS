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
function draw(s){
 const t=s.training,x=s.shap,r=s.test||t.validation;
 const scopes=[['训练',t.train],['开发验证',t.validation]];
 if(s.test)scopes.push(['测试',s.test]);
 const cols=['分区','样本量','事件率','AUC','KS','AP','Brier','PSI'];
 const metrics=table(cols,scopes.map(([k,a])=>[k,fmt(a.metrics.n),pct(a.metrics.rate),fmt(a.metrics.auc),fmt(a.metrics.ks),fmt(a.metrics.ap),fmt(a.metrics.brier),fmt(a.psi)]));
 $('report').innerHTML=`<div class="row"><b>Risk OS　/　模型管理</b><span class="tag warn">仅供本机评审</span></div><h1>${h(s.content.title)}</h1>
 <p>${h(s.name)}　·　版本 ${s.revision}　·　${h(t.backend)}　·　有效期至 ${new Date(s.expiry*1000).toLocaleString()}</p>
 <p class="muted">报告编号 ${h(id)}　　候选试验 ${t.winner}　　选优指标 ${h(t.objective.toUpperCase())}</p>`+
 s.content.sections.map((sec,i)=>{
  let html=`<h2>${h(sec.title)}</h2><p>${h(sec.body)}</p>`;
  if(i===2)html+=table(['入模变量','处理','缺失率','IV','建议'],s.features.map(f=>[f.name,f.method,pct(f.missing_rate),fmt(f.iv),f.recommendation]));
  if(i===3)html+=`<p>${h(JSON.stringify(t.params))}</p>`+metrics;
  if(i===4){
   html+='<h3>风险分段</h3>'+table(['段','记录','事件','事件率','Lift','捕获率'],r.bands.map(b=>[b.band,b.n,b.events,pct(b.rate),fmt(b.lift),pct(b.recall)]));
   if(r.monthly.length)html+='<h3>分月表现</h3>'+table(['月份','记录','事件率','AUC','KS','PSI'],r.monthly.map(m=>[m.month,fmt(m.n),pct(m.rate),fmt(m.auc),fmt(m.ks),fmt(m.psi)]));
  }
  if(i===5&&x)html+='<h3>SHAP 汇总 · '+(x.part==='test'?'测试段':'开发验证段')+'</h3>'+table(['变量','平均绝对贡献','带方向均值'],x.importance.map(a=>[a.feature,fmt(a.value),fmt(a.mean)]));
  return html;
 }).join('');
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
