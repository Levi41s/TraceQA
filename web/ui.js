'use strict';
const $ = id=>document.getElementById(id);
const esc = value=>String(value).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const paths={msg:'M4 4h16v13H9l-5 4z M8 9h8M8 13h5',book:'M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14',plot:'M4 3v17h17M9 16V9m5 7V4m5 12v-5',plus:'M12 4v16M4 12h16',up:'M12 20V4m-7 7 7-7 7 7',tune:'M3 7h5m4 0h9M8 5h4v4H8zM3 17h10m4 0h4m-8-2h4v4h-4z',trash:'M4 6h16M9 6V3h6v3M6 6l1 15h10l1-15M10 10v7m4-7v7',disk:'M3 6c0-5 18-5 18 0s-18 5-18 0v12c0 5 18 5 18 0V6M3 12c0 5 18 5 18 0',upload:'M12 16V3m-5 5 5-5 5 5M4 14v6h16v-6',arrow:'M6 18 18 6H7m11 0v11',cpu:'M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3',net:'M9 3h6v6H9zM2 16h6v5H2zm14 0h6v5h-6zM12 9v4H5v3m7-3h7v3',file:'M5 3h10l4 4v14H5zM14 3v5h5M8 12h8m-8 4h6'};
const icon=id=>'<i><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="'+paths[id]+'"/></svg></i>';
document.querySelectorAll('[data-i]').forEach(el=>el.outerHTML=icon(el.dataset.i));
const examples=[
 ['cpu','操作系统','多个进程互相占用对方需要的资源，导致所有进程都无法继续执行，这是什么现象？'],
 ['disk','计算机组成原理','TLB 未命中一定会发生缺页中断吗？'],
 ['net','计算机网络','TCP 主动关闭方为什么要等待 2MSL？'],
 ['plot','数据结构','循环队列如何判满？最多可以存放多少个元素？']
];
const names={hybrid:'词项融合',bm25:'BM25',tfidf:'TF-IDF',dense:'BGE + FAISS',bge:'BM25 + BGE',rerank:'混合 + BGE 重排'};
let state,strategy='local',timer,busy=false;
const strategies={local:'本地摘录',strict:'严格 RAG',smart:'智能 RAG',direct:'纯大模型'};
const hints={
 local:'只显示原文，不调用 DeepSeek。',
 strict:'仅根据候选片段回答，证据不足时拒答。',
 smart:'先查资料，依据不足时改用模型知识。每题最多调用两次。',
 direct:'只向 DeepSeek 发送问题，跳过知识库。'
};
const reasons={empty:'没有检索到片段',weak:'候选片段相关性不足',insufficient:'模型判断资料不足',invalid:'模型未提供有效引用'};
function toast(msg){clearTimeout(timer);$('toast').textContent=msg;$('toast').hidden=false;timer=setTimeout(()=>$('toast').hidden=true,4700)}
async function api(path,body,file){
 const opts=body===undefined?{}:{method:'POST',headers:{'X-TraceQA':'1','Content-Type':'application/json'},body:JSON.stringify(body)};
 if(file){opts.headers={'X-TraceQA':'1','X-Filename':encodeURIComponent(file.name)};opts.body=file}
 const r=await fetch('/api/'+path,opts);const d=await r.json();if(!r.ok)throw Error(d.error||'操作失败');return d
}
window.addEventListener('unhandledrejection',e=>toast(e.reason.message));
function tab(t){
 for(const id of ['qa','lab','docs'])$(id).hidden=t!==id;
 document.querySelectorAll('[data-tab]').forEach(b=>{b.classList.toggle('on',b.dataset.tab===t);if(b.dataset.tab===t)$('place').textContent=b.textContent.replace(/\d+$/,'')});
 if(t==='lab')metrics();window.scrollTo(0,0)
}
document.querySelectorAll('[data-tab]').forEach(b=>b.onclick=()=>tab(b.dataset.tab));
function describeMode(){
 const el=$('runtime'),m=$('mode').value;
 el.hidden=!state?.neural||strategy==='direct';
 if(el.hidden)return;
 const device=state.runtime.device.toUpperCase();
 const desc={dense:'BGE 编码 → FAISS 精确内积检索',bge:'BM25 与 FAISS 各取前 30 条 → RRF 融合',rerank:'BM25 + BGE → RRF 融合 → 对前 12 条候选重排'};
 el.textContent=desc[m]?device+' · '+desc[m]:'当前使用词项检索，可在下拉菜单切换 BGE。'
}
$('mode').onchange=describeMode;
function choose(next){
 if(busy)return;
 if(next!=='local'&&next!==strategy){
   if(!state?.key)return toast('请在项目 .env 配置 DEEPSEEK_API_KEY 后重启');
   const privacy=next==='direct'?'仅发送问题。':'会发送问题及匹配的片段标题和正文。';
   if(!confirm('启用 '+strategies[next]+'？'+hints[next]+' '+privacy+'DeepSeek 按量计费。'))return;
 }
 strategy=next;describeMode();
 document.querySelectorAll('[data-strategy]').forEach(b=>{
   const on=b.dataset.strategy===next;
   b.classList.toggle('chosen',on);
   b.setAttribute('aria-pressed',String(on))
 });
 for(const id of ['scope','mode','k']){
   $(id).disabled=next==='direct';
   $(id).closest('label').hidden=next==='direct'
 }
 $('notice').textContent=hints[next];
 $('status').textContent=next==='local'?'本地模式 · 数据留在本机':'DeepSeek · '+strategies[next]
}
document.querySelectorAll('[data-strategy]').forEach(b=>b.onclick=()=>choose(b.dataset.strategy));
function fresh(){
 if(busy)return;
 tab('qa');$('intro').hidden=$('demos').hidden=false;$('result').hidden=true;
 $('query').value='';$('scope').value='';$('query').focus()
}
$('new').onclick=fresh;
$('examples').innerHTML=examples.map(([ico,name,q])=>'<button><span>'+icon(ico)+name+icon('arrow')+'</span>'+q+'</button>').join('');
[...$('examples').children].forEach((el,i)=>el.onclick=()=>{$('scope').value='';$('query').value=examples[i][2];$('query').focus()});
async function reload(){
 state=await api('state');
 if(state.neural&&$('mode').options.length===3){
   for(const id of ['dense','bge','rerank'])$('mode').add(new Option(names[id],id));
   $('mode').value='rerank';
 }
 if($('variant').options.length===2&&state.reports?.length){
   for(const name of state.reports)$('variant').add(new Option(name==='neural'?'六种方法 · 420 / 64':'六种方法 · 72 / 16',name));
   $('variant').value=state.reports[0]
 }
 describeMode();
 let n=state.docs.length, m=state.docs.reduce((s,x)=>s+x.n,0);
 $('count').textContent=n;$('total').textContent=n+' 份文档 · '+m+' 个片段';
 $('overview').textContent=n?'在 '+n+' 份文档、'+m+' 个片段中检索，逐条核对原文与出处。':'文档库为空，请先导入文档或恢复内置笔记。';
 const scope=$('scope').value;
 $('scope').replaceChildren(new Option('全部文档',''),...state.docs.map(d=>new Option(d.name,d.id)));
 if(state.docs.some(d=>d.id===scope))$('scope').value=scope;
 $('history').innerHTML=state.history.map(h=>'<button title="'+esc(h.q)+'">'+(h.strategy?esc(strategies[h.strategy])+' · ':'')+esc(h.q)+'</button>').join('')||'<small>提问后会保存在这里</small>';
 [...$('history').querySelectorAll('button')].forEach((b,i)=>b.onclick=()=>{if(!busy){tab('qa');render(state.history[i]);$('query').value=''}});
 $('list').innerHTML=state.docs.map(d=>'<div class="doc">'+icon('file')+'<div>'+esc(d.name)+'<small>'+(d.sample?'内置示例':'本地导入')+' · '+d.n+' 个片段</small></div><button>删除</button></div>').join('');
 [...$('list').querySelectorAll('button')].forEach((b,i)=>b.onclick=async()=>{if(busy||!confirm('从知识库移除这份文档并清空问答历史？不会删除原始文件。'))return;await api('remove',{id:state.docs[i].id});await reload();fresh();tab('docs')})
}
$('clear').onclick=async()=>{if(!busy&&confirm('清空本地问答记录？')){await api('clear',{});await reload();fresh()}};
$('restore').onclick=async()=>{await api('restore',{});await reload();toast('已恢复示例笔记')};
$('files').onchange=async()=>{
 const files=[...$('files').files];$('files').disabled=true;let ok=0,err=[];
 try{for(const f of files){try{if(f.size>12582912)throw Error('超过 12 MB');await api('upload',{},f);ok++}catch(e){err.push(f.name+'：'+e.message)}}await reload();toast('已导入 '+ok+' 份。'+err.join('；'))}
 finally{$('files').value='';$('files').disabled=false}
};
function render(r){
 $('intro').hidden=$('demos').hidden=true;$('result').hidden=false;
 const label={abstain:'证据不足',excerpt:'本地原文摘录',generated:'知识库回答 · DeepSeek',model:'模型自身知识 · DeepSeek',error:'未能生成回答'}[r.status];
 const why=reasons[r.reason]||'';
 let disclosure='';
 if(r.status==='model'){
   disclosure=r.strategy==='smart'?(why||'知识库依据不足')+'，已改用模型自身知识。以下内容未经知识库验证。':'本次未检索知识库，以下内容来自模型自身知识。'
 }else if(r.status==='abstain'&&why){
   disclosure=why+'。'+(r.calls===0?'本次未调用 DeepSeek。':'')
 }
 const canCite=r.status==='generated'||r.status==='excerpt';
 const answer=esc(r.answer).replace(/\[(\d{1,2})\]/g,(m,n)=>canCite&&+n>0&&+n<=r.hits.length?'<button class="cite" data-id="'+n+'">'+m+'</button>':m);
 const title=r.strategy?strategies[r.strategy]:'历史问答';
 const sources=r.hits.length?
   '<div class="row"><h3>候选来源 · '+r.hits.length+'</h3><small>'+names[r.mode]+' · 检索 '+r.ms+' ms</small></div>'+
   r.hits.map((h,i)=>'<details id="source'+(i+1)+'"><summary>['+(i+1)+'] '+esc(h.title)+(h.before?' <span class="tag">重排前 #'+h.before+' → #'+(i+1)+'</span>':'')+'<small>'+esc(h.name)+' · #'+h.part+'</small></summary><p>'+esc(h.body)+'</p><p><small>'+(h.before?'重排原始分（非概率） ':'排序分 ')+h.score+'　BM25 '+h.bm+'　TF-IDF 余弦 '+h.cosine+(h.dense?'　BGE '+h.dense:'')+'</small></p></details>').join(''):'';
 $('result').innerHTML='<div class="eyebrow">'+title+' &nbsp; / &nbsp; '+esc(r.stamp)+'</div><h2>'+esc(r.q)+'</h2>'+
   '<div class="box"><div class="row"><span class="tag '+esc(r.status)+'">'+label+'</span>'+
   '<div class="answer-actions"><button class="link" id="retry">重新提问</button><button class="link" id="copy">复制内容</button></div></div>'+
   (disclosure?'<p class="disclosure">'+esc(disclosure)+'</p>':'')+
   '<div class="answer">'+answer+'</div>'+(r.warning?'<p>'+esc(r.warning)+'</p>':'')+'</div>'+sources;
 $('retry').onclick=()=>{if(!busy){$('query').value=r.q;$('query').focus();$('form').scrollIntoView({block:'center'})}};
 $('copy').onclick=async()=>{
   const refs=canCite?r.hits.map((h,i)=>'['+(i+1)+'] '+h.name+' / '+h.title+' #'+h.part):[];
   await navigator.clipboard.writeText([disclosure,r.answer,...refs].filter(Boolean).join('\n'));
   toast(refs.length?'已复制内容与来源':'已复制内容和说明')
 };
 document.querySelectorAll('.cite').forEach(b=>b.onclick=()=>{let el=$('source'+b.dataset.id);el.open=true;el.scrollIntoView({behavior:'smooth',block:'center'})});
 window.scrollTo(0,0)
}
$('query').onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing&&e.keyCode!==229){e.preventDefault();$('form').requestSubmit()}};
$('form').onsubmit=async e=>{
 e.preventDefault();const q=$('query').value.trim();if(!q||busy)return;
 busy=true;$('send').disabled=true;$('send').textContent='…';$('query').readOnly=true;
 try{
   const online=strategy!=='local';
   const payload={q,online,strategy:online?strategy:'strict'};
   if(strategy!=='direct')Object.assign(payload,{k:+$('k').value,scope:$('scope').value,mode:$('mode').value});
   const result=await api('ask',payload);$('query').value='';render(result);await reload()}
 finally{busy=false;$('send').disabled=false;$('send').innerHTML=icon('up');$('query').readOnly=false}
};
const pct=v=>(v*100).toFixed(1)+'%';
async function metrics(){
 const set='?set='+$('variant').value,d=await api('metrics'+set);$('csv').href='/api/csv'+set;
 $('metrics').innerHTML=(d.runtime?'<small>实测设备 · '+esc(d.runtime.hardware)+' / '+esc(d.runtime.dtype)+' · FAISS CPU '+esc(d.runtime.faiss)+'</small>':'')+'<div class="box"><div class="row"><strong>Recall@5 · 前五条命中率</strong><small>'+d.chunks+' 个片段 / '+d.methods[0].n+' 道库内题</small></div>'+d.methods.map(m=>'<div class="bar"><span>'+names[m.mode]+'</span><b><u style="width:'+pct(m.r5)+'"></u></b><strong>'+pct(m.r5)+'</strong></div>').join('')+'</div><div class="box scroll"><table><thead><tr><th>检索方法</th><th>Recall@1</th><th>Recall@3</th><th>MRR@5</th><th>中位耗时</th><th>库外拒答</th><th>库内误拒</th></tr></thead><tbody>'+
 d.methods.map(m=>'<tr><td>'+names[m.mode]+'</td><td>'+pct(m.r1)+'</td><td>'+pct(m.r3)+'</td><td>'+m.mrr.toFixed(3)+'</td><td>'+m.median.toFixed(3)+' ms</td><td>'+m.reject+'/'+m.outside+'</td><td>'+m.missed+'/'+m.n+'</td></tr>').join('')+'</tbody></table></div><p>每题指定一个目标小节。Recall@K 统计前 K 条中命中该小节的比例，MRR@5 衡量首次命中的排名。检索耗时不含建索引与生成。拒答由本地规则判断，单独统计。重排模式要求第一名原始分不低于 0。</p><p>这组自建开发题用于排查错误，不能推断真实用户的回答正确率。切换分块长度可查看同一语料下的另一组结果。</p>'
}
$('variant').onchange=metrics;choose('local');reload();
