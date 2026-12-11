import {createViews} from '/static/views.js';
import {createLayout} from '/static/layout.js';
import {createUnrolled} from './unrolled.js';

const $ = id => document.getElementById(id);
const node = (tag, text, className) => {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (className) element.className = className;
  return element;
};
const status = (name, element=node('span', name, 'status')) => {
  element.textContent = name;
  element.dataset.status = name;
  return element;
};
const api = (id, suffix='') => '/api/case/' + encodeURIComponent(id) + suffix;
const label = group => group.split('_').map(word => word[0].toUpperCase()+word.slice(1)).join(' ');
const remember = (key, value) => { try { localStorage.setItem('stent-points.'+key,value); } catch {} };
const read = key => { try { return localStorage.getItem('stent-points.'+key); } catch { return null; } };
const presets = {metal:[2000,500],soft:[400,50]};
let rows = [], data = null, busy = false, group = 'crown', tool = 'add', selected = null;

function notice(message, error=false) {
  $('message').textContent = message;
  $('message').classList.toggle('error', error);
}
const run = callback => (...args) => {
  const failure = error => notice(error.message, true);
  try { Promise.resolve(callback(...args)).catch(failure); }
  catch (error) { failure(error); }
};

const canvases = ['Axial','Coronal','Sagittal','3D landmarks'].map((title,i) => {
  const cell = node('article',undefined,'viewport');
  const header = node('div',undefined,'view-head');
  header.append(node('h3',title),node('span',undefined,'readout'));
  const canvas = node('canvas',undefined,i<3?'ct':null);
  canvas.setAttribute('aria-label',title+' viewport');
  if (i<3) header.onclick = () => views.set({axis:2-i});
  cell.append(header,canvas);
  $('grid').append(cell);
  return canvas;
});
const views = createViews({canvases,onGesture:pointGesture,onLandmark:focusPoint,
  onPosition:readouts,onView:readouts});
const layout = createLayout({canvases,views,storageKey:'stent-points.layout.v1',initialMode:'quad',
  onChange:() => { if (data) views.frameAt(views.position); }});
const unrolled = createUnrolled({onClick:(xyz,index) => {
  views.setPosition(xyz);
  pointGesture({phase:'start',xyz,index});
}});
const activeBranch = () => group.startsWith('left_')?'left':group.startsWith('right_')?'right':'trunk';

for (const name of ['crown','apices']) $('group').add(new Option(label(name),name));
for (const [prefix,title] of [['','Main body'],['left_','Left limb'],['right_','Right limb']]) {
  const options = node('optgroup');
  options.label = title;
  for (let i=1; i<=30; i++) {
    const key = prefix+'ring_'+String(i).padStart(2,'0');
    options.append(new Option(label(key),key));
  }
  $('group').append(options);
}

function groupState(key=group) {
  if (!data.states.has(key)) data.states.set(key,{points:[],saved:[],undo:[],redo:[]});
  return data.states.get(key);
}

function groupDirty(state) { return JSON.stringify(state.points) !== JSON.stringify(state.saved); }
function dirty() { return data && [...data.states.values()].some(groupDirty); }

function readouts() {
  if (!data) return;
  for (let i=0; i<3; i++) {
    const axis=2-i, cell=canvases[i].parentElement;
    cell.classList.toggle('focused',axis===views.axis);
    const mip=views.mipAxis===axis?views.slabMm+' mm MIP · ':'';
    cell.querySelector('.readout').textContent=mip+(views.position[axis]+data.offset[axis]+1)+' / '+data.full_size[axis];
  }
  $('mip').setAttribute('aria-pressed',views.mipAxis===views.axis);
  const axialIn3D=$('show-axial').checked;
  canvases[3].parentElement.querySelector('.readout').textContent=axialIn3D?
    'Axial '+(views.position[2]+data.offset[2]+1)+' / '+data.full_size[2]:'Landmark points';
  canvases[3].title=axialIn3D?'Scroll through axial slices · Ctrl/Cmd-scroll to zoom':'Scroll to zoom';
}

async function request(path, options) {
  const response = await fetch(path,options);
  if (response.ok) return response;
  const failure = await response.json().catch(() => ({}));
  throw Error(failure.error || 'Request failed ('+response.status+')');
}
async function getJSON(path, options) { return (await request(path,options)).json(); }

function renderQueue() {
  const complete = rows.filter(row => row.status==='done').length;
  $('progress-label').textContent = complete+' of '+rows.length+' done';
  $('progress-percent').textContent = rows.length ? Math.round(complete/rows.length*100)+'%' : '';
  $('progress').max = rows.length || 1;
  $('progress').value = complete;
  $('case-list').replaceChildren(...visibleRows().map(row => {
    const button=node('button',undefined,'case-row');
    const isCurrent=row.id===data?.id;
    button.classList.toggle('active',isCurrent);
    button.setAttribute('aria-current',isCurrent?'true':'false');
    const details=node('span',undefined,'row-meta');
    details.append(node('span',row.template),status(row.status));
    button.append(node('strong',row.id),details);
    button.onclick=run(() => openCase(row.id));
    return button;
  }));
}

function visibleRows() {
  const query=$('search').value.trim().toLowerCase(), filter=$('filter').value;
  return rows.filter(row => (!filter || filter===row.status) && `${row.id} ${row.template}`.toLowerCase().includes(query));
}

function selectTab(key) {
  document.querySelectorAll('[data-tab]').forEach(button => {
    const active=button.dataset.tab===key;
    button.setAttribute('aria-selected',active);
    $(button.getAttribute('aria-controls')).hidden=!active;
  });
}

function renderGeometry() {
  $('geometry').replaceChildren();
  for (const [key,value] of [
    ['Full scan',data.full_size.join(' × ')+' vox'],
    ['CT crop',data.size.join(' × ')+' vox'],
    ['Spacing',data.spacing.map(x => x.toFixed(2)).join(' × ')+' mm'],
    ['Storage','Slicer Markups · original-scan LPS mm']
  ]) $('geometry').append(node('dt',key),node('dd',value));
  const jumps = [['Proximal region',data.proximal],['Bifurcation',data.lines.trunk?.[0]]];
  for (const [key,side] of [['left','Left'],['right','Right']]) {
    const markers=data.markers.filter(m => m.leg===key);
    const distal=markers.find(m => m.type===6) || markers.find(m => m.type===7);
    jumps.push([side+' limb',distal?.point || data.lines[key]?.at(-1)]);
  }
  $('landmarks').replaceChildren(...jumps.filter(([,p]) => p).map(([name,point]) => {
    const button=node('button',name);
    button.onclick=() => jump(point);
    return button;
  }));
  const reload=node('button','Reload case');
  reload.onclick=run(() => openCase(data.id,true));
  $('landmarks').append(reload);
}

async function openCase(id, force=false) {
  if (busy || (data?.id===id && !force)) return;
  if (dirty() && !confirm('Leave this case and discard unsaved point edits?')) return;
  busy=true;
  renderEditor();
  notice('Loading CT · '+id);
  try {
    const meta=await getJSON(api(id));
    const response=await request(api(id,'/volume?revision='+encodeURIComponent(meta.source_revision)));
    const buffer=await response.arrayBuffer();
    if (buffer.byteLength!==2*meta.size.reduce((a,b) => a*b,1)) throw Error('Incomplete CT volume');
    data={...meta,ct:new Int16Array(buffer),states:new Map()};
    for (const [key,points] of Object.entries(meta.groups)) {
      const state=groupState(key);
      state.points=points;
      state.saved=points;
    }
    selected=null;
    const row=rows.find(r => r.id===id);
    const defaultGroup=row?.template.startsWith('gore_RLT')?'apices':'crown';
    group=Object.hasOwn(meta.groups,defaultGroup)?defaultGroup:Object.keys(meta.groups)[0] || defaultGroup;
    const firstPoint=meta.groups[group]?.[0]?.xyz;
    const start=firstPoint || data.proximal;
    $('case-name').textContent=id;
    $('template').textContent=row?.template || '';
    unrolled.load(data);
    views.load({...data,start,landmarkOnly:true});
    layout.restore();
    applyViewSettings();
    setTool('add');
    unrolled.open(start,firstPoint?activeBranch():'trunk');
    renderGeometry();
    renderQueue();
    $('case-list').querySelector('.active')?.scrollIntoView({block:'nearest'});
    const url=new URL(location.href);
    url.searchParams.set('case',id);
    history.replaceState(null,'',url);
    remember('case',id);
    notice('Click an apex to place a point.');
  } finally {
    busy=false;
    renderEditor();
  }
}

function navigateCase(delta, unfinished=false) {
  const visible=visibleRows();
  if (!visible.length) return;
  const index=visible.findIndex(r => r.id===data?.id);
  if (!unfinished) {
    const next=visible[index+delta] || (index<0?visible[0]:null);
    if (next) return openCase(next.id);
    return;
  }
  const ordered=[...visible.slice(index+1),...visible.slice(0,Math.max(0,index))];
  const target=ordered.find(row => row.status!=='done');
  if (target) return openCase(target.id);
  notice('No other unfinished cases in this view.');
}

function updateOverlays() {
  const marks=[];
  if (data && $('show-points').checked) {
    for (const [key,state] of data.states) {
      if (key!==group && !$('show-other').checked) continue;
      for (const [i,p] of state.points.entries()) {
        marks.push({...p,group:key,muted:key!==group,selected:selected===p.id,
          label:$('show-labels').checked?label(key)+'-'+(i+1):''});
      }
    }
  }
  views.setLandmarks(marks);
  unrolled.setMarks(marks);
}

function renderEditor() {
  const state=data?groupState():{points:[],undo:[],redo:[]};
  const point=state.points.find(p => p.id===selected);
  const anyPoints=data && [...data.states.values()].some(g => g.points.length);
  $('grid').inert=$('inspector').inert=!data || busy;
  $('unrolled-pane').inert=!data || busy;
  document.querySelector('.view-controls').inert=!data || busy;
  $('save').disabled=busy || !dirty();
  $('done').disabled=busy || !anyPoints ||
    (rows.find(r => r.id===data?.id)?.status==='done' && !dirty());
  $('save-state').textContent=busy?'Working…':dirty()?'Unsaved points':data?'All changes saved':'Open a case';
  $('save-state').classList.toggle('dirty',!!dirty());
  if (data) {
    status(rows.find(r => r.id===data.id)?.status || 'todo',$('case-status'));
    $('group').value=group;
    for (const option of $('group').options) {
      const n=data.states.get(option.value)?.points.length;
      option.textContent=label(option.value)+(n?' · '+n:'');
    }
  }
  $('point-count').value=state.points.length;
  $('point-list').replaceChildren(...state.points.map((p,i) => rowButton(p,label(group)+'-'+(i+1))));
  if (!state.points.length) $('point-list').append(node('p','No points placed in this group.'));
  $('move').disabled=$('delete').disabled=!point;
  $('undo').disabled=!state.undo.length;
  $('redo').disabled=!state.redo.length;
  readouts();
  updateOverlays();
}

function rowButton(p, name) {
  const b=node('button',name);
  b.setAttribute('aria-pressed',p.id===selected);
  b.onclick=() => focusPoint({...p,group});
  return b;
}

function setTool(next) {
  tool=next;
  document.querySelector('.workspace').dataset.tool=tool;
  $('place').setAttribute('aria-pressed',tool==='add');
  $('navigate').setAttribute('aria-pressed',tool==='navigate');
  $('active-tool').textContent=({add:'Add points',move:'Click the new point location',navigate:'Navigate'})[tool];
  views.set({tool:tool==='navigate'?'navigate':'landmark'});
}

function changeGroup(value) {
  group=value;
  selected=null;
  if (tool==='move') setTool('add');
  renderEditor();
}

function focusPoint(point) {
  if (point.group!==group) changeGroup(point.group);
  selected=point.id;
  setTool('navigate');
  selectTab('points');
  jump(point.xyz,activeBranch(),true);
  renderEditor();
}

function jump(point, branch=null, centerLandmark=false) {
  views.frameAt(point);
  unrolled.focus(point,branch,centerLandmark);
}

function edit(points) {
  const state=groupState();
  state.undo.push(state.points);
  state.redo.length=0;
  state.points=points;
}

function historyStep(undo) {
  if (!data || busy) return;
  const state=groupState(), from=undo?state.undo:state.redo, to=undo?state.redo:state.undo;
  if (!from.length) return;
  to.push(state.points);
  state.points=from.pop();
  if (tool==='move') setTool('navigate');
  renderEditor();
}

function pointGesture(event) {
  if (!data || busy || tool==='navigate' || event.phase!=='start') return;
  const state=groupState(), position=event.xyz;
  const existing=state.points.find(p => p.id===selected);
  if (tool==='move' && existing) {
    edit(state.points.map(p => p.id===selected?{...p,xyz:position}:p));
    setTool('navigate');
    notice('Point moved.');
  } else if (tool==='add') {
    if (state.points.length>=128) return notice('This group already has 128 points.',true);
    if (state.points.some(p => Math.hypot(...p.xyz.map((x,k) => (x-position[k])*data.spacing[k]))<0.4)) {
      return notice('There is already a confirmed point here.',true);
    }
    selected=crypto.randomUUID();
    edit([...state.points,{id:selected,xyz:position}]);
    notice(label(group)+'-'+state.points.length+' added · '+data.ct[event.index]+' HU');
  }
  views.setPosition(position);
  renderEditor();
}

function deletePoint() {
  const state=groupState();
  edit(state.points.filter(p => p.id!==selected));
  selected=null;
  setTool('navigate');
  renderEditor();
}

async function save(done=false) {
  if (busy || !data) return;
  busy=true;
  renderEditor();
  const send = async (path,method,fields={}) => {
    const saved=await getJSON(api(data.id,path),{method,headers:{'Content-Type':'application/json'},
      body:JSON.stringify({revision:data.revision,source_revision:data.source_revision,...fields})});
    data.revision=saved.revision;
    Object.assign(rows.find(r => r.id===data.id),saved);
  };
  try {
    for (const [key,state] of data.states) {
      if (!groupDirty(state)) continue;
      await send('/group/'+key,'PUT',{points:state.points});
      state.saved=state.points;
    }
    if (done) await send('/done','POST');
    notice(done?'Points saved · case marked done.':'Confirmed points saved as Slicer Markups.');
  } finally {
    busy=false;
    renderEditor();
    renderQueue();
  }
}

function applyViewSettings() {
  const window=Number($('window').value), level=Number($('level').value);
  const width=Math.max(1,window||2000), center=Number.isFinite(level)?level:500;
  views.set({window:width,level:center,
    mipMm:Math.max(1,Math.min(15,Number($('slab').value)||7)),axialIn3D:$('show-axial').checked,
    layers:{lines:{visible:$('show-lines').checked},markers:{visible:false}}});
  unrolled.setWindow(width,center);
  readouts();
}

function collapse(hidden) {
  document.querySelector('main').classList.toggle('collapsed',hidden);
  $('expand').hidden=!hidden;
}

for (const button of document.querySelectorAll('[data-tab]')) button.onclick=() => selectTab(button.dataset.tab);
$('collapse').onclick=() => collapse(true);
$('expand').onclick=() => collapse(false);
$('search').oninput=$('filter').onchange=renderQueue;
$('next-unfinished').onclick=run(() => navigateCase(1,true));
$('group').onchange=event => changeGroup(event.target.value);
$('place').onclick=() => setTool('add');
$('navigate').onclick=() => setTool('navigate');
$('move').onclick=() => setTool('move');
$('delete').onclick=deletePoint;
$('help-open').onclick=() => $('help').showModal();
$('undo').onclick=() => historyStep(true);
$('redo').onclick=() => historyStep(false);
$('save').onclick=run(() => save());
$('done').onclick=run(() => save(true));
$('fit').onclick=() => unrolled.visible?unrolled.reset():views.reset();
$('proximal').onclick=() => jump(data.proximal,'trunk');
$('unroll-open').onclick=run(() => {
  if (unrolled.visible) {
    unrolled.close();
    views.frameAt(views.position);
    notice('Scroll to change slice · Ctrl-wheel to zoom · Alt-drag to pan');
  } else {
    unrolled.open(views.position,activeBranch());
    notice('Click an apex to place a point.');
  }
});
$('mip').onclick=views.toggleMip;
$('preset').onchange=() => {
  const values=presets[$('preset').value];
  if (values) { [$('window').value,$('level').value]=values; applyViewSettings(); }
  else { selectTab('layers'); $('window').focus(); }
};
for (const id of ['window','level']) $(id).onchange=() => { $('preset').value='custom'; applyViewSettings(); };
for (const id of ['slab','show-lines','show-axial']) $(id).onchange=applyViewSettings;
for (const id of ['show-points','show-other','show-labels']) $(id).onchange=updateOverlays;

window.addEventListener('beforeunload', event => {
  if (dirty()) { event.preventDefault(); event.returnValue=true; }
});
window.addEventListener('keydown',run(event => {
  if ($('help').open || busy || !data) return;
  const key=event.key.toLowerCase();
  if (event.ctrlKey || event.metaKey) {
    if (key==='s') { event.preventDefault(); return save(); }
    if (key==='z' && !event.target.matches('input,textarea')) {
      event.preventDefault();
      return historyStep(!event.shiftKey);
    }
    return;
  }
  if (event.altKey || event.target.matches('input,select,textarea')) return;
  const standalone3D=layout.mode==='3d';
  if ((unrolled.visible && ['m','arrowup','arrowdown'].includes(key)) || (standalone3D && key==='m')) return;
  const step=delta => views.step(delta,standalone3D?2:views.axis);
  const shortcuts={p:() => setTool('add'),v:() => setTool('navigate'),m:views.toggleMip,
    arrowup:() => step(1),arrowdown:() => step(-1),
    j:() => navigateCase(-1),k:() => navigateCase(1),n:() => navigateCase(1,true),
    escape:() => { if (tool==='move') setTool('navigate'); },'?':() => $('help').showModal()};
  if (shortcuts[key]) { event.preventDefault(); return shortcuts[key](); }
}));

run(async () => {
  renderEditor();
  const listing=await getJSON('/api/cases');
  rows=listing.cases;
  $('observer').textContent=listing.observer;
  renderQueue();
  if (!rows.length) {
    $('case-name').textContent='No scans found';
    return notice('The oriented scan queue is empty.');
  }
  const preferred=new URL(location.href).searchParams.get('case') || read('case');
  return openCase(rows.find(row => row.id===preferred)?.id || rows.find(row => row.status!=='done')?.id || rows[0].id);
})();
