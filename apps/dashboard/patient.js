const get=id=>document.getElementById(id);
const report=JSON.parse(get('patient-report').textContent);
const {run,patient,visits,offline}=report;
const referenceIndex=report.reference;
const referenceDay=Date.parse(visits[referenceIndex].date);
const days=visit=>(Date.parse(visit.date)-referenceDay)/86400000;
const stageName=stage=>stage==='local'?'09 · Local refinement':'07 · Registered';
const selection=new URLSearchParams({run,patient,device:report.device,stage:report.stage});
const viewer=offline?JSON.parse(get('offline-viewer').textContent):null;
const opening=offline?JSON.parse(get('patient-opening')?.textContent||'null'):null;
const query=new URLSearchParams(location.search);
const ready=visits.reduce((count,visit)=>count+Number(Boolean(visit.key)),0);
const initialVisit=visits.findIndex(visit=>visit.scan===(opening?.visit??query.get('scan')));
const savedReference=visits.findIndex(visit=>visit.key&&visit.scan===opening?.reference);
let reference=savedReference>=0?savedReference:referenceIndex;
let mode=ready>1?'compare':'single';
const initialMode=opening?.mode??query.get('view');
if(['compare','single','analysis'].includes(initialMode))mode=initialMode;
let current=initialVisit>=0?initialVisit:mode==='compare'?visits.findLastIndex(visit=>visit.key):reference;
if(current<0)current=reference;
let visitTimer=0,metrics=report.metrics,fetching=false,linkedState=null;
const panes={reference:{index:-1,opening:opening?.panes?.reference},visit:{index:-1,opening:opening?.panes?.visit}};
get('link').checked=opening?.linked!==false;
get('show-raw').checked=opening?.raw===true;
const comparisonLimit=6;
let comparison=null,comparisonId=0,snapshotRequest=null,snapshotId=0;

get('patient').textContent=patient+' · Follow-up review';
document.title=patient+' · Follow-up review';
get('coverage').textContent=ready+' of '+visits.length+' visits reviewable · '+visits[0].date+' to '+visits.at(-1).date;
get('visit-position').max=visits.length-1;
get('analysis-reference').textContent='Reference visit '+visits[referenceIndex].scan;

function detail(visit){
  return visit.key?visit.key[2]+' / '+stageName(visit.key[3]):'Awaiting reviewable results';
}
function scanSuffix(visit){
  return visit.scan.slice(visit.scan.indexOf(visit.date)+visit.date.length+1);
}

const buttons=visits.map((visit,index)=>{
  const button=document.createElement('button'),date=document.createElement('span'),sub=document.createElement('small');
  button.className='visit';
  button.classList.toggle('unavailable',!visit.key);
  date.textContent=visit.date;
  sub.textContent=(scanSuffix(visit)?'Scan '+scanSuffix(visit):'Visit '+(index+1))+(visit.key?'':' · Pending');
  button.title=visit.scan+' · '+detail(visit);
  button.append(date,sub);
  button.onclick=()=>selectVisit(index);
  return button;
});
get('timeline').append(...buttons);
get('reference').append(...visits.flatMap((visit,index)=>visit.key?
  [new Option(visit.date+' · '+(scanSuffix(visit)||'Visit '+(index+1)),index)]:[]));
get('reference').value=reference;

if(!offline){
  get('download').href='/patient?'+new URLSearchParams({...Object.fromEntries(selection),download:1});
  get('download').onclick=()=>{
    const view={
      mode,reference:visits[reference].scan,visit:visits[current].scan,
      linked:get('link').checked,raw:get('show-raw').checked,
      panes:Object.fromEntries(Object.entries(panes).map(([name,pane])=>[name,{state:pane.state,mode:pane.mode}])),
    };
    if(get('work-inset'))view.inset=get('work-inset').checked;
    const params=new URLSearchParams(selection);
    params.set('download',1);params.set('opening',JSON.stringify(view));
    get('download').href='/patient?'+params;
  };
  get('download').hidden=false;
  get('device-label').hidden=report.devices.length<2;
  get('stage-label').hidden=false;
  get('device').append(...report.devices.map(device=>new Option(device,device)));
  get('device').value=report.device;get('stage').value=report.stage;
  for(const id of ['device','stage'])get(id).onchange=()=>{
    const next=new URLSearchParams(selection);
    next.set(id,get(id).value);
    next.set('scan',visits[current].scan);
    next.set('view',mode);
    location.replace('/patient?'+next);
  };
}

function pairConfig(pane,state){
  if(pane.loaded)pane.frame.contentWindow.postMessage({
    type:'stent-config',paired:mode==='compare'&&!get('show-raw').checked,state,
  },'*');
}

function savedReviewState(state){
  const vector=value=>Array.isArray(value)&&value.length===3&&value.every(Number.isFinite);
  if(!state||!['unroll','center','axial','coronal','sagittal','classic'].includes(state.view)||
     !['axial','branch'].includes(state.scenePlane)||!Number.isFinite(state.turned)||
     (state.nativeMm!==null&&!vector(state.nativeMm))||!state.settings||
     (state.camera&&(!vector(state.camera.offset)||!vector(state.camera.up))))return null;
  const fields=['review-source','review-alpha','review-span','review-field','window','half-band','radial-offset'];
  return fields.every(key=>typeof state.settings[key]==='string')?state:null;
}

function snapshotControls(){
  const button=get('comparison-png');
  button.hidden=mode!=='compare';
  button.disabled=Boolean(snapshotRequest)||!panes.reference.loaded||!panes.visit.loaded;
}

function finishSnapshot(request,status=''){
  if(snapshotRequest!==request)return;
  clearTimeout(request.timer);
  snapshotRequest=null;
  get('comparison-export-status').textContent=status;
  snapshotControls();
}

async function receiveSnapshot(event){
  const request=snapshotRequest,data=event.data;
  if(!request||data.id!==request.id)return;
  const index=request.frames.indexOf(event.source);
  if(index<0)return;
  if(!data.image){
    finishSnapshot(request,'Could not export the comparison PNG.');return;
  }
  request.images[index]=data.image;
  if(!request.images[0]||!request.images[1])return;
  try{
    const images=await Promise.all(request.images.map(image=>createImageBitmap(image)));
    if(snapshotRequest!==request){images.forEach(image=>image.close());return}
    const canvas=document.createElement('canvas'),ctx=canvas.getContext('2d');
    const gutter=10,header=47;
    canvas.width=images[0].width+images[1].width+gutter;
    canvas.height=Math.max(...images.map(image=>image.height))+header;
    ctx.fillStyle='#10191e';ctx.fillRect(0,0,canvas.width,canvas.height);
    ctx.fillStyle='#d5e5e9';ctx.font='600 22px sans-serif';
    ctx.fillText('Reference visit',24,30);
    ctx.fillText('Selected visit',images[0].width+gutter+24,30);
    ctx.drawImage(images[0],0,header);
    ctx.drawImage(images[1],images[0].width+gutter,header);
    images.forEach(image=>image.close());
    canvas.toBlob(blob=>{
      if(snapshotRequest!==request)return;
      if(!blob){finishSnapshot(request,'Could not create the comparison PNG.');return}
      const url=URL.createObjectURL(blob),anchor=document.createElement('a');
      anchor.href=url;anchor.download=request.filename;anchor.click();
      setTimeout(()=>URL.revokeObjectURL(url),1000);
      finishSnapshot(request);
    });
  }catch(error){finishSnapshot(request,'Could not create the comparison PNG.')}
}

get('comparison-png').onclick=()=>{
  const ordered=[panes.reference,panes.visit];
  if(snapshotRequest||ordered.some(pane=>!pane.loaded))return;
  const scans=ordered.map(pane=>visits[pane.index].scan);
  const request={id:++snapshotId,frames:ordered.map(pane=>pane.frame.contentWindow),images:[],
    filename:scans.join('__vs__')+'.png'};
  snapshotRequest=request;
  request.timer=setTimeout(()=>finishSnapshot(request,'Could not capture both scans. Try again.'),20000);
  get('comparison-export-status').textContent='Preparing comparison PNG…';
  snapshotControls();
  for(const frame of request.frames)frame.postMessage({type:'stent-snapshot',id:request.id},'*');
};

function updateComparison(){
  snapshotControls();
  const {reference:left,visit:right}=panes;
  const a=visits[left.index],b=visits[right.index];
  const key=mode==='compare'&&a?.key&&b?.key&&a.scan!==b.scan?left.index+'/'+right.index:null;
  if(key!== (comparison?.key??null)){
    comparison?.worker?.terminate();
    comparison=key?{key,id:++comparisonId,meshes:{}}:null;
  }
  for(const [name,pane] of Object.entries(panes)){
    const id=comparison?.id??null;
    if(!pane.loaded||pane.comparisonId===id)continue;
    pane.comparisonId=id;
    const peer=name==='reference'?b:a;
    const differentFit=id&&a.key.slice(2).some((part,i)=>part!==b.key[i+2]);
    pane.frame.contentWindow.postMessage({
      type:'stent-mesh-peer',id,scan:id?peer.scan:null,differentFit,limit:comparisonLimit,
      active:Boolean(pane.followUp),
    },'*');
  }
  if(comparison&&!comparison.requested&&left.loaded&&right.loaded&&(left.followUp||right.followUp)){
    comparison.requested=true;
    for(const pane of [left,right])pane.frame.contentWindow.postMessage({type:'stent-mesh-request',id:comparison.id},'*');
  }
}

function receiveMesh(name,message){
  const task=comparison;
  if(!task||task.id!==message.id||task.worker||!task.requested)return;
  task.meshes[name]=message.mesh;
  const {reference,visit}=task.meshes;
  if(!reference||!visit)return;

  function finish({distances,error}){
    task.worker?.terminate();
    if(task!==comparison)return;
    for(const [i,pane] of Object.values(panes).entries()){
      const values=distances?.[i];
      pane.frame.contentWindow.postMessage({
        type:'stent-mesh-result',id:task.id,values,error,
      },'*',values?[values.buffer]:[]);
    }
  }
  try{
    const code=JSON.parse(get('mesh-comparison-worker').textContent);
    const url=URL.createObjectURL(new Blob([code],{type:'text/javascript'}));
    try{task.worker=new Worker(url)}
    finally{URL.revokeObjectURL(url)}
    task.worker.onmessage=event=>finish(event.data);
    task.worker.onerror=()=>finish({error:'The mesh comparison worker could not run.'});
    task.meshes={};
    task.worker.postMessage({reference,visit,limit:comparisonLimit},
      [reference.vertices.buffer,reference.faces.buffer,visit.vertices.buffer,visit.faces.buffer]);
  }catch(error){finish({error:error.message})}
}

function clearPane(pane){
  pane.frame?.remove();
  pane.frame=null;pane.index=-1;pane.loaded=false;pane.state=null;pane.mode=null;pane.comparisonId=undefined;
}

function loadPane(name,index){
  const pane=panes[name],visit=visits[index];
  if(pane.index===index)return;
  clearPane(pane);
  pane.index=index;
  get(name+'-title').textContent=(name==='reference'?'Reference · ':'')+visit.date;
  const fallback=visit.key&&(visit.key[2]!==report.device||visit.key[3]!==report.stage);
  get(name+'-detail').textContent=visit.scan+' · '+detail(visit)+(fallback?' · Available fit':'');
  const notice=get(name+'-notice');
  if(!visit.key){
    notice.textContent='A complete CT, extraction mask, centerline and mesh are needed for review.';
    notice.hidden=false;
    return;
  }
  notice.textContent='Loading '+visit.date+'…';notice.hidden=false;
  const frame=document.createElement('iframe');
  frame.name='stent-visit-'+name;
  frame.title='Scan review for '+visit.scan;
  pane.frame=frame;
  if(offline){
    const packed=get('visit-data-'+index).textContent;
    frame.srcdoc=viewer.replace('PACKED_CASE',()=>packed);
  }else{
    frame.src='/case?'+new URLSearchParams(Object.fromEntries(
      ['run','scan','device','stage'].map((key,i)=>[key,visit.key[i]])));
    frame.onload=()=>{
      if(pane.frame!==frame||pane.loaded||frame.contentDocument?.getElementById('data'))return;
      notice.textContent=frame.contentDocument?.body?.textContent.trim()||'Could not load this visit.';
      frame.hidden=true;
    };
  }
  notice.parentElement.append(frame);
}

addEventListener('message',event=>{
  if(event.data?.type==='stent-snapshot-result'){receiveSnapshot(event);return}
  const name=Object.keys(panes).find(key=>panes[key].frame?.contentWindow===event.source);
  if(!name)return;
  const pane=panes[name],message=event.data;
  if(message?.type==='stent-error'){
    get(name+'-notice').textContent='Could not open this visit. '+message.message;
    pane.frame.hidden=true;
    return;
  }
  if(message?.scan!==visits[pane.index].scan)return;
  if(message.type==='stent-mesh')receiveMesh(name,message);
  if(message.type==='stent-mesh-mode'){
    pane.mode=message.mode;
    pane.followUp=message.mode==='follow-up';
    updateComparison();
  }
  if(message.type==='stent-applied')pane.state=message.state;
  if(message.type==='stent-ready'){
    pane.loaded=true;pane.state=message.state;
    const saved=pane.opening;
    pane.opening=null;
    const savedMode=['distance','overlay','follow-up'].includes(saved?.mode)?saved.mode:null;
    if(savedMode)pane.followUp=savedMode==='follow-up';
    pane.mode=pane.followUp?'follow-up':savedMode||message.mode;
    get(name+'-notice').hidden=true;
    const link=get('link').checked;
    const savedState=savedReviewState(saved?.state);
    if(link&&!linkedState&&(savedState||name==='reference'||mode==='single'))linkedState=savedState||message.state;
    pairConfig(pane,savedState||(link?linkedState:null));
    if(name==='reference'&&link&&!opening)pairConfig(panes.visit,linkedState);
    if(savedMode&&savedMode!=='follow-up')pane.frame.contentWindow.postMessage({type:'stent-surface-mode',mode:savedMode},'*');
    updateComparison();
  }
  if(message.type==='stent-state'){
    pane.state=message.state;
    if(get('link').checked){
      linkedState=message.state;
      pairConfig(panes[name==='reference'?'visit':'reference'],linkedState);
    }
  }
});

function updateNavigation(){
  const visit=visits[current];
  get('visit-position').value=current;
  get('visit-position').setAttribute('aria-valuetext',visit.date+' · '+(scanSuffix(visit)||'Visit '+(current+1)));
  get('visit-counter').value=(current+1)+' / '+visits.length;
  get('prev').disabled=current===0;
  get('next').disabled=current===visits.length-1;
  for(const [index,button] of buttons.entries()){
    button.setAttribute('aria-pressed',String(index===current));
    button.classList.toggle('reference',mode==='compare'&&index===reference);
  }
  const timeline=get('timeline'),active=buttons[current];
  if(active.offsetLeft<timeline.scrollLeft||active.offsetLeft+active.offsetWidth>timeline.scrollLeft+timeline.clientWidth){
    timeline.scrollLeft=active.offsetLeft;
  }
}
function showPanes(){
  if(mode==='analysis')return;
  if(mode==='compare')loadPane('reference',reference);
  else clearPane(panes.reference);
  loadPane('visit',current);
  pairConfig(panes.reference,null);pairConfig(panes.visit,null);
  updateComparison();
}
function selectVisit(index,delayed=false){
  current=index;
  updateNavigation();
  clearTimeout(visitTimer);
  if(mode==='analysis')setMode(ready>1?'compare':'single');
  else if(delayed)visitTimer=setTimeout(showPanes,180);
  else showPanes();
}
function setMode(next){
  mode=next;
  const comparing=mode==='compare',analysis=mode==='analysis';
  for(const id of ['reference-label','link-label','raw-label','panel-reference'])get(id).hidden=!comparing;
  get('navigation').hidden=analysis;
  get('panes').hidden=analysis;get('analysis').hidden=!analysis;
  get('panes').classList.toggle('comparing',comparing);
  get('single').setAttribute('aria-pressed',String(mode==='single'));
  get('compare').setAttribute('aria-pressed',String(comparing));
  get('analysis-button').setAttribute('aria-pressed',String(analysis));
  updateNavigation();
  snapshotControls();
  if(analysis)showAnalysis();
  else showPanes();
}
get('single').onclick=()=>setMode('single');
get('compare').onclick=()=>setMode('compare');
get('analysis-button').onclick=()=>setMode('analysis');
get('reference').onchange=()=>{reference=Number(get('reference').value);updateNavigation();showPanes()};
get('prev').onclick=()=>selectVisit(current-1);
get('next').onclick=()=>selectVisit(current+1);
get('visit-position').oninput=()=>selectVisit(Number(get('visit-position').value),true);
get('visit-position').onchange=()=>selectVisit(Number(get('visit-position').value));
get('show-raw').onchange=()=>{pairConfig(panes.reference,null);pairConfig(panes.visit,null)};
get('link').onchange=()=>{
  linkedState=get('link').checked?(panes.visit.state||panes.reference.state):null;
  if(linkedState)pairConfig(panes.reference,linkedState);
};

async function showAnalysis(){
  if(fetching)return;
  const status=get('analysis-status');
  if(!metrics){
    fetching=true;status.textContent='Measuring fitted grafts…';
    try{
      const params=new URLSearchParams(selection);
      params.set('metrics',1);params.set('version',report.version);
      const response=await fetch('/patient?'+params);
      if(response.status===409)throw Error('The available fits changed. Refresh the dashboard to update this timeline.');
      if(!response.ok)throw Error('Could not measure the fitted grafts. Open Follow-up analysis to retry.');
      metrics=await response.json();
    }catch(error){status.textContent=error.message;return}
    finally{fetching=false}
  }
  status.textContent='';
  get('analysis-results').hidden=false;get('csv').disabled=false;
  const text=value=>Number.isFinite(value)?value.toFixed(2):'—';
  get('measurements').replaceChildren(...visits.map((visit,i)=>{
    const row=document.createElement('tr'),button=document.createElement('button'),metric=metrics[i];
    button.textContent=visit.scan;button.onclick=()=>selectVisit(i);
    const first=row.insertCell();first.append(button);
    for(const value of [days(visit),detail(visit),text(metric.median_mm),text(metric.p95_mm),
      text(metric.renal_mm),metric.renal_side??'—',text(metric.renal_delta_mm),metric.status])row.insertCell().textContent=value;
    return row;
  }));
  drawTrend();
}

function drawTrend(){
  const canvas=get('trend');
  if(!metrics||get('analysis').hidden||!canvas.clientWidth)return;
  const width=canvas.clientWidth,height=canvas.clientHeight,scale=devicePixelRatio;
  canvas.width=width*scale;canvas.height=height*scale;
  const ctx=canvas.getContext('2d');
  ctx.scale(scale,scale);
  ctx.font='12px system-ui';
  const values=metrics.map(row=>row[get('metric').value]);
  const valid=values.filter(Number.isFinite);
  if(valid.length<2){
    ctx.fillStyle='#abb8c0';ctx.fillText('A comparable follow-up is needed to plot this metric.',16,30);
    return;
  }
  const start=days(visits[0]),last=days(visits.at(-1)),min=Math.min(0,...valid),max=Math.max(.1,...valid);
  const left=52,right=width-32,top=16,bottom=height-43;
  const x=day=>left+(right-left)*(day-start)/Math.max(1,last-start);
  const y=value=>bottom-(bottom-top)*(value-min)/(max-min);
  ctx.strokeStyle='#37454e';ctx.fillStyle='#abb8c0';ctx.textAlign='right';
  for(let i=0;i<=4;i++){
    const value=min+(max-min)*i/4,py=y(value);
    ctx.beginPath();ctx.moveTo(left,py);ctx.lineTo(right,py);ctx.stroke();
    ctx.fillText(value.toFixed(2),left-6,py+4);
  }
  ctx.textAlign='center';
  const ticks=[...new Set([start,Math.round((start+last)/2),last])];
  ticks.forEach(day=>ctx.fillText(day,x(day),bottom+17));
  ctx.fillText('Days from reference',width/2,height-9);
  ctx.strokeStyle='#80e1c4';ctx.fillStyle='#80e1c4';ctx.lineWidth=2;
  values.forEach((value,i)=>{
    if(!Number.isFinite(value))return;
    const px=x(days(visits[i])),py=y(value);
    if(i>0&&Number.isFinite(values[i-1])){
      ctx.beginPath();ctx.moveTo(x(days(visits[i-1])),y(values[i-1]));ctx.lineTo(px,py);ctx.stroke();
    }
    ctx.beginPath();ctx.arc(px,py,i===referenceIndex?5:4,0,2*Math.PI);ctx.fill();
  });
}
get('metric').onchange=drawTrend;
addEventListener('resize',drawTrend);
get('csv').onclick=()=>{
  const header=['patient','run','reference_scan','scan','date','days_from_reference','template','stage',
    'shape_median_mm','shape_p95_mm','renal_offset_mm','lowest_renal_side','renal_offset_change_mm','status'];
  const rows=visits.map((visit,i)=>{
    const m=metrics[i];
    return [patient,run,visits[referenceIndex].scan,visit.scan,visit.date,days(visit),visit.key?.[2],visit.key?.[3],
      m.median_mm,m.p95_mm,m.renal_mm,m.renal_side,m.renal_delta_mm,m.status];
  });
  const csv=[header,...rows].map(row=>row.map(value=>'"'+String(value??'').replaceAll('"','""')+'"').join(',')).join('\r\n');
  const url=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));
  const anchor=document.createElement('a');anchor.href=url;anchor.download=patient+'__follow-up.csv';anchor.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
};
setMode(mode);
