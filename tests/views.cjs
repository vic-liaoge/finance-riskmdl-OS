// Unit-test the view functions using a minimal element fixture. No browser automation.
const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm"),assert=require("node:assert/strict");
const packet=JSON.parse(fs.readFileSync(0,"utf8"));
const read=file=>fs.readFileSync(path.join(__dirname,"../web",file),"utf8");
function fixture(html){
 const elements={};
 const register=markup=>{
  for(const m of markup.matchAll(/<(input|textarea|select|[^ >]+)[^>]*?\bid="([^"]+)"[^>]*>/g)){
   const id=m[2],tag=m[1], el=element();elements[id]=el;
   el.value=m[0].match(/value="([^"]*)"/)?.[1]||"";
   if(tag==="select"){
    const opt=markup.slice(m.index+m[0].length).split("</select>")[0];
    el.value=opt.match(/value="([^"]*)" selected/)?.[1]||opt.match(/value="([^"]*)"/)?.[1]||'';
   }
  }
 };
 function element(){
  return {handlers:{},value:"",textContent:"",isConnected:true,open:false,
   set innerHTML(data){this.html=data;register(data)},get innerHTML(){return this.html||""},
   checkValidity(){return true},addEventListener(name,fn){this.handlers[name]=fn},
   showModal(){this.open=true},close(){this.open=false}};
 }
 register(html);
 const document={getElementById:id=>elements[id],querySelector:()=>element(),addEventListener(){}};
 return {elements,document,sessionStorage:{getItem:()=>'',setItem(){}},history:{replaceState(){}},
   location:{hash:'',pathname:'/review/id'},window:{scrollTo(){}},URLSearchParams,packet,assert,console,
   crypto:{randomUUID:()=>'test-00000'},clearTimeout(){},setTimeout(){},
   fetch:async()=>({ok:true,json:async()=>packet.report})};
}
const ui=fixture(read("index.html"));
vm.createContext(ui);
vm.runInContext(read("app.js").replace(/start\(\)\.catch[^\n]+/,""),ui);
vm.runInContext(`
init=packet.init;
render();
assert.ok($('content').innerHTML.includes("数据导入"));
for(const snapshot of packet.states){
 state=snapshot;chosen=new Set(state.selected||[]);
 for(let i=0;i<=latest(state);i++){
  navigate(i);
  assert.ok($('content').innerHTML.length>0);
  assert.ok(!$('content').innerHTML.includes('[object Object]'));
 }
}
for(const snapshot of packet.states){
 state=snapshot;chosen=new Set(state.selected||[]);
 guide();assert.ok($('modal').open);$('modal').close();
 navigate(4);
 assert.equal($('content').innerHTML.includes('生成评审草稿'),!!state.training);
}
assert.ok(comparison(packet.states[3],packet.states[6]).includes('当前减历史'));
state=packet.states[2];
for(const f of state.features){editFeature(f);$('modal').close()}
const numericFeature=state.features.find(f=>f.kind==='numeric');
const combined=binChart(numericFeature);
assert.ok(combined.includes('记录数（左轴）'));
assert.ok(combined.includes('事件率（右轴）'));
assert.ok(combined.includes('<rect')&&combined.includes('<polyline'));
assert.ok(state.features.every(f=>f.version_id&&f.version_number>=1));
assert.ok(state.features.every(f=>Array.isArray(f.versions)&&f.versions.length>=1));
assert.ok(screeningFor('lr','stepwise').options.some(x=>x[0]==='lasso'));
assert.ok(screeningFor('lr','stepwise').unavailable.some(x=>x.includes('Boruta')));
assert.ok(!screeningFor('tree','stepwise').options.some(x=>x[0]==='stepwise'));
assert.ok(screeningFor('tree','shap_backward').options.some(x=>x[0]==='shap_backward'));
state=packet.states[3];chosen=new Set(state.selected);navigate(2);
for(const key of Object.keys(init.catalog)){
 $('algo').value=key;$('algo').handlers.change({});
 assert.equal($('fit').disabled,!init.catalog[key].available);
}
state=packet.states[6];navigate(3);
for(const tab of ['roc','pr','ks']){
 $('curve').value=tab;$('curve').handlers.change({});
 assert.ok($('evidence').innerHTML.includes("校准"));
}
$('curve').value='ks';$('curve').handlers.change({});
assert.ok($('evidence').innerHTML.includes('KS 明细'));
assert.ok($('evidence').innerHTML.includes('累计坏占比'));
assert.equal(niceCeil(0.37),0.5);
const dynamicKs=curve({ks:{curve:[{share:0,ks:0},{share:1,ks:.37}],ks:.37,exact_ks:.37}},'ks');
assert.ok(dynamicKs.includes('纵轴最大值自动取 0.5'));
assert.equal(niceCeil(0.071),0.1);
assert.equal(h('<script>'),"&lt;script&gt;");
`,ui);
const review=fixture(read("review.html"));
vm.createContext(review);
vm.runInContext(read("report.js")+"\ndraw(packet.report)",review);
assert.ok(review.elements.report.innerHTML.includes('评审草稿'));
assert.ok(review.elements.report.innerHTML.includes('KS 明细'));
assert.ok(review.elements.report.innerHTML.includes('累计坏占比'));
assert.ok(review.elements.report.innerHTML.includes('证据附录'));
assert.ok(review.elements.report.innerHTML.includes('模型训练迭代与候选'));
assert.ok(review.elements.report.innerHTML.includes('SHAP 解释摘要'));
console.log("UI contract OK");
