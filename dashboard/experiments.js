// The complete catalog stays in memory; only the visible table rows enter the DOM.
let experimentTasks=[],experimentFiltered=[],experimentById=new Map(),experimentLoaded=false;
let experimentSyncing=false,experimentWindow='',experimentTarget=null,experimentRunState={};
const experimentRowHeight=96,experimentHeaderHeight=44;
const ex=id=>document.getElementById(id);
const exEscape=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const exKinds={prepare:'Veri hazırlama',encode:'Encoding',fit:'PCA fit / geometri',hnsw_build:'Ortak HNSW kurulumu',evaluate:'Kalite ölçümü',timing:'Süre ölçümü',analyse:'İstatistik / raporlar'};
const exStates={pending:'Bekliyor',running:'Çalışıyor',done:'Tamamlandı',failed:'Hatalı'};
const exDate=n=>n?new Date(n*1000).toLocaleString('tr-TR',{day:'2-digit',month:'2-digit',hour:'2-digit',minute:'2-digit',second:'2-digit'}):'—';
const exDuration=n=>n<60?Math.max(0,Math.floor(n))+' sn':n<3600?Math.floor(n/60)+' dk '+Math.floor(n%60)+' sn':(n/3600).toFixed(1)+' saat';

function updateExperimentRunState(state){experimentRunState=state;}

function applyExperimentStates(data){
  for(const [id,status,attempts,started,finished,error] of data.rows){
    const task=experimentById.get(id);
    if(task)Object.assign(task,{status,attempts,started,finished,error});
  }
  experimentTarget=data.current||data.next_id;
  ex('experiment-updated').textContent='Durum güncellemesi '+new Date(data.updated_at*1000).toLocaleTimeString('tr-TR');
}

function taskStateLabel(t){
  if(t.status==='running'&&experimentRunState.display_status==='resume_required')return 'Kesintide kaldı';
  if(t.status==='pending'&&t.error)return 'Yeniden bekliyor';
  return exStates[t.status]||t.status;
}

function filterExperiments(resetScroll=true){
  if(!experimentLoaded)return;
  const query=ex('experiment-search').value.trim().toLowerCase();
  const model=ex('experiment-model').value,dataset=ex('experiment-dataset').value;
  const status=ex('experiment-status').value,stage=ex('experiment-stage').value;
  experimentFiltered=experimentTasks.filter(t=>(!model||(model==='__shared__'?!t.model:t.model===model))&&(!dataset||(dataset==='__all__'?!t.dataset:t.dataset===dataset))&&(!status||(status==='incomplete'?t.status!=='done':t.status===status))&&(!stage||String(t.priority)===stage)&&(!query||t.searchText.includes(query)));
  if(resetScroll)ex('experiment-scroll').scrollTop=0;
  ex('experiment-count').textContent=experimentFiltered.length.toLocaleString('tr-TR')+' / '+experimentTasks.length.toLocaleString('tr-TR')+' görev gösteriliyor';
  const counts={pending:0,running:0,done:0,failed:0};
  for(const t of experimentTasks)counts[t.status]=(counts[t.status]||0)+1;
  ex('experiment-summary').innerHTML=[['done','Tamamlanan'],['running','Koşumdaki'],['pending','Bekleyen'],['failed','Hatalı']].map(([k,label])=>'<span class="'+(k==='done'?'ok':k==='failed'?'error':'muted')+'">'+label+': <strong>'+counts[k].toLocaleString('tr-TR')+'</strong></span>').join('');
  ex('experiment-table').setAttribute('aria-rowcount',experimentFiltered.length+1);
  renderExperimentRows(true);
}

function experimentCell(content,title=''){
  return '<td'+(title?' title="'+exEscape(title)+'"':'')+'><div>'+content+'</div></td>';
}

function renderExperimentRows(force=false){
  if(!experimentLoaded)return;
  const box=ex('experiment-scroll'),n=experimentFiltered.length;
  const first=Math.min(Math.max(0,n-1),Math.max(0,Math.floor(Math.max(0,box.scrollTop-experimentHeaderHeight)/experimentRowHeight)-6));
  const end=Math.min(n,first+Math.ceil(box.clientHeight/experimentRowHeight)+14);
  const key=first+':'+end;
  if(!force&&experimentWindow===key)return;
  experimentWindow=key;
  if(!n){ex('experiment-rows').innerHTML='<tr><td colspan="8" class="experiment-empty">Bu filtrelerle eşleşen görev yok.</td></tr>';return;}
  const spacer=height=>height?'<tr class="experiment-spacer" aria-hidden="true" style="height:'+height+'px"><td colspan="8"></td></tr>':'';
  let html=spacer(first*experimentRowHeight);
  for(let i=first;i<end;i++){
    const t=experimentFiltered[i],isNext=t.id===experimentTarget&&t.status==='pending';
    const model=t.model?t.model.split('/').pop():'Tüm modeller';
    const owner=t.model?t.model.split('/').slice(0,-1).join('/'):'Ortak görev';
    const age=t.started&&(t.status==='done'||t.status==='failed'||t.status==='running')?exDuration((t.status==='running'?Date.now()/1000:t.finished||t.started)-t.started):'—';
    const timing='<span class="experiment-line">Başl.: '+exEscape(exDate(t.started))+'</span><span class="experiment-line muted">Bitiş: '+exEscape(exDate(t.finished))+'</span><span class="experiment-line muted">'+exEscape(age)+' · deneme '+t.attempts+'</span>';
    const state='<span class="task-state state-'+exEscape(t.status)+'">'+exEscape(taskStateLabel(t))+'</span><span class="experiment-line muted">'+(isNext?'Sıradaki görev':t.status==='running'?'Etkin görev':t.status==='done'?'Çıktılar kaydedildi':t.status==='failed'?'Müdahale gerekiyor':t.error?'Kontrol noktası / tekrar':'Henüz tamamlanmadı')+'</span>';
    html+='<tr class="experiment-row task-'+exEscape(t.status)+(isNext?' task-next':'')+'" aria-rowindex="'+(i+2)+'" data-task-id="'+exEscape(t.id)+'">';
    html+=experimentCell('<span class="experiment-line experiment-counter">'+t.order+'</span>',t.id);
    html+=experimentCell(state,t.error||taskStateLabel(t));
    html+=experimentCell('<span class="experiment-wrap experiment-title">'+exEscape(model)+'</span><span class="experiment-line muted">'+exEscape(owner)+'</span>',t.model+(t.model_revision?'\nRevision: '+t.model_revision:''));
    html+=experimentCell('<span class="experiment-wrap experiment-title">'+exEscape(t.dataset||'Tüm veri setleri')+'</span>',t.dataset||'Tüm veri setleri');
    html+=experimentCell('<span class="experiment-line experiment-title">'+exEscape(t.experiment)+'</span><span class="experiment-wrap muted">'+exEscape(t.parameters)+'</span>',t.experiment+'\n'+t.parameters+'\nGörev: '+t.id);
    html+=experimentCell('<span class="experiment-wrap">'+exEscape(t.protocol)+'</span>'+((t.protocol.includes('+'))?'<span class="experiment-line muted">Ortak ölçüm</span>':''),t.protocol);
    html+=experimentCell('<span class="experiment-wrap">'+exEscape(t.stage)+'</span><span class="experiment-line muted">'+exEscape(exKinds[t.kind]||t.kind)+'</span>',t.stage+' · '+(exKinds[t.kind]||t.kind));
    html+=experimentCell(timing,t.error||'Başlangıç ve bitiş zamanları son denemeye aittir.');
    html+='</tr>';
  }
  html+=spacer((n-end)*experimentRowHeight);ex('experiment-rows').innerHTML=html;
}

async function refreshExperimentStatuses(){
  if(!experimentLoaded||experimentSyncing)return;
  experimentSyncing=true;
  try{
    const response=await fetch('/api/experiment-status');
    if(!response.ok)throw new Error('HTTP '+response.status);
    applyExperimentStates(await response.json());filterExperiments(false);
  }catch(error){ex('experiment-updated').textContent='Durumlar güncellenemedi; yeniden denenecek.';}
  finally{experimentSyncing=false;}
}

function clearExperimentFilters(){
  for(const id of ['experiment-search','experiment-model','experiment-dataset','experiment-status','experiment-stage'])ex(id).value='';
}

function jumpToExperiment(){
  if(!experimentLoaded)return;
  if(!experimentTarget){ex('experiment-updated').textContent='Çalışan veya çalıştırılabilir görev yok.';return;}
  clearExperimentFilters();filterExperiments();
  const index=experimentFiltered.findIndex(t=>t.id===experimentTarget);
  if(index>=0){ex('experiment-scroll').scrollTop=index*experimentRowHeight;renderExperimentRows(true);ex('experiment-scroll').focus({preventScroll:true});}
}

function downloadExperiments(){
  if(!experimentLoaded)return;
  const headers=['Sıra','Görev kimliği','Durum','Aşama','Görev türü','Model','Model revision','Veri seti','Protokol','Deney','Ayarlar','Başlangıç','Bitiş','Deneme','Hata'];
  const quote=value=>'"'+String(value??'').replace(/^[=+@-]/,"'$&").replace(/"/g,'""')+'"';
  const lines=[headers,...experimentFiltered.map(t=>[t.order,t.id,taskStateLabel(t),t.stage,exKinds[t.kind],t.model,t.model_revision,t.dataset,t.protocol,t.experiment,t.parameters,exDate(t.started),exDate(t.finished),t.attempts,t.error])];
  const blob=new Blob(['\uFEFF'+lines.map(row=>row.map(quote).join(';')).join('\r\n')],{type:'text/csv;charset=utf-8'});
  const url=URL.createObjectURL(blob),link=document.createElement('a');link.href=url;link.download='DiscoverComputing_rev1_deney_plani.csv';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}

async function initExperiments(){
  try{
    const responses=await Promise.all([fetch('/api/experiments'),fetch('/api/experiment-status')]);
    if(responses.some(r=>!r.ok))throw new Error('Experiment API unavailable');
    const [catalog,status]=await Promise.all(responses.map(r=>r.json()));
    experimentTasks=catalog.tasks;experimentById=new Map(experimentTasks.map(t=>[t.id,t]));
    for(const t of experimentTasks){Object.assign(t,{status:'pending',attempts:0,started:null,finished:null,error:null});t.searchText=[t.id,t.model,t.dataset,t.protocol,t.stage,t.experiment,t.parameters,exKinds[t.kind]].join(' ').toLowerCase();}
    for(const model of [...new Set(experimentTasks.map(t=>t.model).filter(Boolean))].sort())ex('experiment-model').add(new Option(model,model));
    ex('experiment-model').add(new Option('Ortak / tüm modeller','__shared__'));
    for(const dataset of [...new Set(experimentTasks.map(t=>t.dataset).filter(Boolean))].sort())ex('experiment-dataset').add(new Option(dataset,dataset));
    ex('experiment-dataset').add(new Option('Tüm veri setlerine ortak','__all__'));
    const stages=new Map();for(const t of experimentTasks)stages.set(t.priority,t.stage);
    for(const [priority,label] of [...stages.entries()].sort((a,b)=>a[0]-b[0]))ex('experiment-stage').add(new Option(label,priority));
    applyExperimentStates(status);experimentLoaded=true;filterExperiments();
  }catch(error){
    ex('experiment-rows').innerHTML='<tr><td colspan="8" class="experiment-empty">Deney listesi yüklenemedi. Bağlantı yenilendiğinde sayfayı yenileyin.</td></tr>';
    ex('experiment-count').textContent='Plan yüklenemedi';ex('experiment-summary').textContent='Deney listesine bağlanılamıyor.';
  }
}

let experimentSearchTimer;
ex('experiment-search').addEventListener('input',()=>{clearTimeout(experimentSearchTimer);experimentSearchTimer=setTimeout(()=>filterExperiments(),150);});
for(const id of ['experiment-model','experiment-dataset','experiment-status','experiment-stage'])ex(id).addEventListener('change',()=>filterExperiments());
ex('reset-experiments').addEventListener('click',()=>{clearExperimentFilters();filterExperiments();});
ex('jump-experiment').addEventListener('click',jumpToExperiment);
ex('download-experiments').addEventListener('click',downloadExperiments);
let experimentFrame;
ex('experiment-scroll').addEventListener('scroll',()=>{cancelAnimationFrame(experimentFrame);experimentFrame=requestAnimationFrame(()=>renderExperimentRows());},{passive:true});
window.addEventListener('resize',()=>renderExperimentRows(true));
initExperiments();
