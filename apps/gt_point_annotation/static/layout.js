// Owns presentation choices, independently of the case, editing tools and review queue.
const PANES = ['axial','coronal','sagittal','3d'];
const MODES = [...PANES,'quad'];
const LABELS = ['Axial','Coronal','Sagittal','3D','Quad'];
const STORAGE = 'strut-annotator.manual-layout.v1';

export function createLayout({canvases,views,onChange=()=>{}}) {
  const cells=canvases.map(c=>c.closest('.viewport'));
  const grid=cells[0].parentElement;
  const stylesheet=document.createElement('link');
  stylesheet.rel='stylesheet';stylesheet.href=new URL('./layout.css',import.meta.url).href;
  if(!document.querySelector('link[href="'+stylesheet.href+'"]')) document.head.append(stylesheet);
  const toolbar=document.createElement('div');
  toolbar.className='viewport-layout';toolbar.setAttribute('role','group');
  toolbar.setAttribute('aria-label','Viewport layout');
  grid.before(toolbar);
  const switcher=MODES.map((name,k)=>{
    const button=document.createElement('button');
    button.type='button';button.dataset.layout=name;button.textContent=LABELS[k];
    button.title=k===4 ? 'Show all four linked views' : 'Expand '+LABELS[k]+' view';
    button.onclick=()=>select(name);
    toolbar.append(button);
    return button;
  });
  const actions=cells.map((cell,k)=>{
    const head=cell.querySelector('.view-head');
    const button=document.createElement('button');
    button.type='button';button.className='pane-size';
    function toggle(){select(mode==='quad'?PANES[k]:'quad');}
    button.onclick=e=>{e.stopPropagation();toggle();};
    head.ondblclick=e=>{if(!e.target.closest('button')) toggle();};
    head.append(button);
    return button;
  });
  let manual='axial';
  try {
    const stored=localStorage.getItem(STORAGE);
    if(MODES.includes(stored)) manual=stored;
  } catch {}
  let mode=null, guided=false, snapshot=null, preferredAxis=null, peekReturn=null, predicting=false;
  function render(name) {
    if(!MODES.includes(name)) throw Error('Unknown viewport '+name);
    mode=name;
    grid.dataset.layout=name;
    for(const [i,cell] of cells.entries()) {
      cell.hidden=name!=='quad' && PANES[i]!==name;
      const expand=name==='quad';
      actions[i].textContent=expand?'⛶':'⊞';
      const action=expand ? 'Expand '+LABELS[i]+' view' : 'Restore quad view';
      actions[i].title=action;actions[i].setAttribute('aria-label',action);
    }
    switcher.forEach((b,i)=>b.setAttribute('aria-pressed',MODES[i]===name));
    const k=PANES.indexOf(name);
    if(k>=0 && k<3) views.set({axis:2-k});
    views.refresh();onChange(name);
  }
  function select(name) {
    peekReturn=null;
    if(!guided) {
      manual=name;
      try {localStorage.setItem(STORAGE,name);} catch {}
    }
    render(name);
    if(guided && preferredAxis!==null) {
      const k=PANES.indexOf(name);
      views.frameProposal(k>=0 && k<3 ? 2-k : preferredAxis);
    }
  }
  function setGuided(enabled) {
    enabled=!!enabled;
    if(enabled===guided) return;
    if(enabled) snapshot=views.captureView();
    guided=enabled;
    if(enabled) {
      views.setGuided(true);
    } else {
      clearProposal();
      views.setGuided(false);
      render(manual);
      views.restoreView(snapshot);
      snapshot=null;
    }
  }
  function clearProposal() {
    if(peekReturn) render(peekReturn);
    peekReturn=null;preferredAxis=null;predicting=false;
    views.clearProposal();views.clearPrediction();
  }
  function focusProposal(indices,anchor) {
    setGuided(true);
    peekReturn=null;
    if(snapshot?.generation!==views.caseVersion) snapshot=views.captureView();
    if(predicting) {predicting=false;views.clearPrediction();}
    const chosen=views.prepareProposal(indices,anchor);
    if(chosen===null) {clearProposal();return null;}
    preferredAxis=chosen;
    render(PANES[2-chosen]);
    return views.frameProposal(chosen);
  }
  function showPrediction(indices) {
    if(indices===null) {
      if(predicting) views.setPrediction(null);
      return;
    }
    setGuided(true);
    if(snapshot?.generation!==views.caseVersion) snapshot=views.captureView();
    if(!predicting) {
      clearProposal();
      predicting=true;views.setPrediction(indices);
      render('3d');
      views.reset();
      if(views.mipAxis!==-1) {
        views.set({axis:views.mipAxis});views.toggleMip();
      }
    } else views.setPrediction(indices);
  }
  function peekCT(enabled) {
    if(!guided) return;
    if(enabled && mode==='3d') {
      const axis=preferredAxis ?? views.axis;
      peekReturn=mode;render(PANES[2-axis]);
      if(preferredAxis!==null) views.frameProposal(preferredAxis);
    }
    views.peekCT(enabled);
    if(!enabled && peekReturn) {
      const prior=peekReturn;peekReturn=null;render(prior);
    }
  }
  function restore() {
    clearProposal();
    views.setGuided(guided);
    render(manual);
    if(guided) snapshot=views.captureView();
  }
  render(manual);
  return {select,setGuided,focusProposal,clearProposal,peekCT,restore,showPrediction,
    get predictionVisible(){return views.predictionVisible;},
    get mode(){return mode;},get guided(){return guided;},get coverage(){return views.coverage;}};
}
