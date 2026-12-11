// Physical sampling and branch frames: the dashboard's own copy of the annotator's code. Overlay geometry
// is supplied by the selected registration OBJ and this run's Step 05 labels.
import {WallSampler} from './wall-sampling.js';
import {MeshSections} from './mesh-sections.js';
import {sectionPoints,wallPoints,drawPoints} from './gt-points.js';

const $=id=>document.getElementById(id);
const clamp=(x,lo,hi)=>Math.max(lo,Math.min(hi,x));
const modes={unroll:'Unroll CT',center:'Centerline CT',axial:'Axial',coronal:'Coronal',sagittal:'Sagittal',classic:'3D + CT'};
const normals={axial:2,coronal:1,sagittal:0};
const vec=(axis,sign=1)=>[0,1,2].map(k=>k===axis?sign:0);

function nativeSection(d,ct,mask,axis,point){
  const [horizontal,vertical]=[0,1,2].filter(k=>k!==axis);
  const sign=axis===2?1:-1;
  const width=d.size[horizontal],height=d.size[vertical],count=width*height;
  const hu=new Int16Array(count),source=new Int32Array(count),labels=new Uint8Array(count);
  const step=[1,d.size[0],d.size[0]*d.size[1]];
  for(let y=0;y<height;y++)for(let x=0;x<width;x++){
    const i=y*width+x,j=point[axis]*step[axis]+x*step[horizontal]+(sign===1?y:height-1-y)*step[vertical];
    hu[i]=ct[j];source[i]=j;labels[i]=Number(mask[j]===1);
  }
  const center=d.spacing.map((s,k)=>s*(k===axis?point[k]:(d.size[k]-1)/2));
  return {hu,source,labels,width,height,center,u:vec(horizontal),v:vec(vertical,sign),n:vec(axis),
    dx:d.spacing[horizontal],dy:d.spacing[vertical]};
}

function raster(canvas,img,{flip=false,labels=null,ink=[255,148,104],alpha=0,window,path,sharp=false,turn=0}){
  const {width:w,height:h}=img,ctx=canvas.getContext('2d');
  // `sharp` enlarges the canvas so that markers drawn on top stay crisp; image coordinates are unchanged.
  const scale=sharp?4:img.center?2:1;
  canvas.width=w*scale;canvas.height=h*scale;
  const bitmap=scale>1?document.createElement('canvas'):canvas;
  if(scale>1){bitmap.width=w;bitmap.height=h}
  const base=bitmap.getContext('2d'),pixels=base.createImageData(w,h),rgba=pixels.data;
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){
    const i=(flip?h-y-1:y)*w+(x+turn)%w,j=4*(y*w+x);          // `turn` columns rotated, wrapping around
    const g=img.source[i]<0?0:clamp(255*(img.hu[i]-window[0])/(window[1]-window[0]),0,255);
    const a=labels?.[i]===1?alpha:0;
    rgba[j]=g+(ink[0]-g)*a;rgba[j+1]=g+(ink[1]-g)*a;rgba[j+2]=g+(ink[2]-g)*a;rgba[j+3]=255;
  }
  base.putImageData(pixels,0,0);
  if(scale>1){ctx.imageSmoothingEnabled=!sharp;ctx.scale(scale,scale);ctx.drawImage(bitmap,0,0)}
  if(path){
    ctx.globalAlpha=alpha;
    ctx.strokeStyle='rgb('+ink.join(',')+')';ctx.lineWidth=.8;ctx.stroke(path);ctx.globalAlpha=1;
  }
}

// A section strip that slid along the branch shares almost all its rows with the previous one (both sit on the same
// 0.5 mm grid), so only the new rows are sampled. Returns null when nothing can be reused.
function slide(prev,start,sample){
  const step=.5,shift=(start-prev.map.startMm)/step,count=Math.abs(shift),{height,width}=prev.map;
  const length=prev.map.endMm-prev.map.startMm;
  if(!Number.isInteger(shift)||!count||count>=height||Math.abs(length-(height-1)*step)>1e-6)return null;
  const part=sample(shift>0?prev.map.endMm+step:start,(count-1)*step);
  if(part.map.height!==count)return null;
  const join=(old,fresh,perRow)=>{
    const out=new old.constructor(old.length),kept=old.length-count*perRow;
    const put=(from,at)=>{if(out.set)out.set(from,at);else from.forEach((x,i)=>out[at+i]=x)};
    if(shift>0){put(old.slice(count*perRow),0);put(fresh,kept)}
    else{put(fresh,0);put(old.slice(0,kept),count*perRow)}
    return out;
  };
  const map={...prev.map,startMm:start,endMm:start+length};
  for(const key of ['hu','labels','valid','source','maskSource','peakRadiusMm','maskRadiusMm'])map[key]=join(prev.map[key],part.map[key],width);
  for(const key of ['arcMm','radiiMm','radiusSources','frames'])map[key]=join(prev.map[key],part.map[key],1);
  return {map,mesh:prev.mesh&&join(prev.mesh,part.mesh(),width)};
}

export function createReview({d,ct,labels,geometry,classicSlice,setClassicSlice,onClassic,setEmbedded,faceSection,gt,onState}){
  const main=document.querySelector('main'),slider=$('review-depth'),branch=$('review-branch');
  const win=$('window').closest('label'),winHome=win.parentElement;
  const lines=Object.fromEntries(['trunk','left','right'].map((leg,k)=>[leg,d.lines[k].map(p=>p.map((x,j)=>x/d.spacing[j]))]));
  const sampler=new WallSampler({size:d.size,spacing:d.spacing,ct,lines,markers:d.markers,draft:labels});
  const mesh=new MeshSections(geometry.v,geometry.f);
  const nativeAnchor=d.bifurcation??d.lines[0][0]??d.center;
  let view='',scenePlane='axial',arc=0,point=d.center.map((x,k)=>clamp(Math.round(x/d.spacing[k]),0,d.size[k]-1));
  let turned=0;                                  // degrees the strip is rotated; fractional while dragging
  const turn=()=>((Math.round(turned)%360)+360)%360;
  let map=null,mapMesh=null,mapKey='',stripKind='',section=null,sectionKey='',contour=null,frame=0,drawKey='';
  const initial={};
  for(const opt of branch.options){
    const b=sampler.branches[opt.value];opt.disabled=!b;
    if(b)initial[opt.value]=clamp(opt.value==='trunk'?(b.wireRangeMm?.[1]??b.lengthMm)-9:18,0,b.lengthMm);
  }
  // annotated cases open at the middle of the clicked crowns, so the points are in sight right away
  const marked={};
  for(const point of gt.preferred()){
    const near=sampler.nearestPosition(point.p.map((x,k)=>x/d.spacing[k]));
    if(near)(marked[near.leg]??=[]).push(near.arcMm);
  }
  for(const [leg,arcs] of Object.entries(marked))if(leg in initial)initial[leg]=(Math.min(...arcs)+Math.max(...arcs))/2;
  const home={...initial};                  // where each branch opens; Reset view returns here
  const first=[...branch.options].find(o=>!o.disabled);
  if(first){branch.value=first.value;arc=initial[first.value]}
  const modeButtons={};
  const branchScene=()=>view==='classic'&&scenePlane==='branch';
  const isBranch=()=>view==='unroll'||view==='center'||branchScene();
  const useMesh=()=>$('review-source').value==='mesh';
  const name=()=>useMesh()?'registered mesh':'Step 05 mask';
  function select(next){
    const wasBranch=isBranch();
    if(view==='classic'&&!branchScene())point[2]=classicSlice();
    scenePlane=$('scene-plane').value;
    if((next==='center'||next==='unroll'||(next==='classic'&&scenePlane==='branch'))&&!wasBranch&&view){
      const pos=sampler.nearestPosition(point);if(pos){branch.value=pos.leg;arc=pos.arcMm}
    }
    view=next;main.dataset.view=view;const classic=view==='classic';
    for(const [k,b] of Object.entries(modeButtons))b.setAttribute('aria-pressed',k===view);
    $('classic').hidden=!classic;
    $('review-tools').hidden=$('review-controls').hidden=classic&&!branchScene();
    $('review-images').hidden=classic;
    $('face-section').hidden=!branchScene();
    document.querySelector('.ct-layers').hidden=document.querySelector('.slicefoot').hidden=branchScene();
    (classic&&!branchScene()?winHome:$('review-tools')).append(win);
    $('wall-pair').hidden=$('review-range').hidden=$('review-band').hidden=view!=='unroll';
    $('slice-pair').hidden=$('review-orientation').hidden=view==='unroll';
    $('span-label').hidden=view!=='unroll';
    $('branch-label').hidden=!isBranch();$('field-label').hidden=!isBranch();
    setEmbedded(null);
    if(classic){setClassicSlice(point[2]);onClassic(useMesh());if(!branchScene()){onState();return}}
    controls();drawKey='';schedule();
  }
  $('scene-plane').querySelector('[value="branch"]').disabled=!first;
  $('scene-plane').value='axial';   // default CT plane in 3D + CT: native axial (Centerline CT stays selectable)
  $('scene-plane').onchange=()=>select('classic');
  $('face-section').onclick=faceSection;
  for(const [key,title] of Object.entries(modes)){
    const button=document.createElement('button');button.textContent=title;button.dataset.review=key;
    button.disabled=!first&&['unroll','center'].includes(key);
    button.onclick=()=>select(key);$('review-nav').append(button);modeButtons[key]=button;
  }
  function controls(){
    const along=isBranch(),b=sampler.branches[branch.value];
    if(along){
      arc=clamp(arc,0,b.lengthMm);initial[branch.value]=arc;
      point=sampler.frameAt(branch.value,arc).center.map((x,k)=>clamp(Math.round(x/d.spacing[k]),0,d.size[k]-1));
    }
    const axis=normals[view],p=along?arc:point[axis],limit=along?b.lengthMm:d.size[axis]-1;
    slider.min=0;slider.max=limit;slider.step=along?.1:1;slider.value=p;
    const step=view==='unroll'?36:1;
    $('review-prev').textContent='−'+step+(along?' mm':'');$('review-next').textContent='+'+step+(along?' mm':'');
    $('review-prev').disabled=p<=.01;$('review-next').disabled=p>=limit-.01;
    $('review-marker').hidden=!along||b?.cutoffMm==null;
    $('review-position').textContent=along?arc.toFixed(1)+' / '+limit.toFixed(0)+' mm from bifurcation'+
      (b.cutoffMm!=null?' · marker '+b.cutoffMm.toFixed(0)+' mm':''):'Slice '+(d.offset[axis]+p+1)+' / '+d.full_size[axis];
  }
  function setAt(value){
    if(isBranch())arc=value;else {const a=normals[view];point[a]=clamp(Math.round(value),0,d.size[a]-1)}
    controls();schedule();
  }
  function step(delta){setAt((isBranch()?arc:point[normals[view]])+delta)}
  slider.oninput=()=>setAt(Number(slider.value));
  branch.onchange=()=>{
    const near=sampler.nearestPosition(point,branch.value);
    setAt(view==='center'?near.arcMm:initial[branch.value]);
  };
  $('review-prev').onclick=()=>step(view==='unroll'?-36:-1);$('review-next').onclick=()=>step(view==='unroll'?36:1);
  $('review-marker').onclick=()=>setAt(sampler.branches[branch.value].cutoffMm);
  function roll(towardFeet){
    const polarity=isBranch()?(branch.value==='trunk'?-1:1):-1;
    step((towardFeet?1:-1)*polarity);
  }
  function rotate(degrees){turned=((turned+degrees)%360+360)%360;schedule()}
  for(const id of ['wall-raw','wall-overlay','review-raw','review-overlay'])$(id).addEventListener('wheel',e=>{
    if(e.ctrlKey||e.metaKey)return;
    if(id.startsWith('wall')){
      // some browsers report Shift + wheel as vertical movement
      const sideways=e.shiftKey?(e.deltaX||e.deltaY):Math.abs(e.deltaX)>Math.abs(e.deltaY)?e.deltaX:0;
      if(sideways){e.preventDefault();rotate(clamp(sideways*(e.deltaMode===1?16:1)*.1,-45,45));return}
    }
    if(!e.deltaY||e.shiftKey)return;e.preventDefault();roll(e.deltaY>0);
  },{passive:false});
  // drag the strip sideways: the picture follows the pointer
  let drag=null,dragged=false;
  for(const id of ['wall-raw','wall-overlay']){
    const canvas=$(id);
    canvas.addEventListener('pointerdown',e=>{if(e.button!==0)return;dragged=false;drag={id:e.pointerId,x:e.clientX,y:e.clientY,start:e.clientX,startY:e.clientY};});
    canvas.addEventListener('pointermove',e=>{
      if(!drag||drag.id!==e.pointerId)return;
      if(!(e.buttons&1)){drag=null;return}
      if(!dragged){
        if(Math.abs(e.clientX-drag.start)<5&&Math.abs(e.clientY-drag.startY)<5)return;
        dragged=true;canvas.setPointerCapture(e.pointerId);
      }
      const moved=e.clientX-drag.x;drag.x=e.clientX;
      rotate(-moved*360/Math.max(1,canvas.getBoundingClientRect().width));
    });
    for(const end of ['pointerup','pointercancel'])canvas.addEventListener(end,()=>{drag=null});
  }
  document.addEventListener('keydown',e=>{
    if((view==='classic'&&!branchScene())||e.ctrlKey||e.metaKey||e.altKey||e.target.matches('select,input:not([type=range]),textarea'))return;
    if(view==='unroll'&&(e.key==='ArrowLeft'||e.key==='ArrowRight')&&e.target.type!=='range'){e.preventDefault();rotate(e.key==='ArrowRight'?5:-5);return}
    if(e.code==='KeyV'){e.preventDefault();$('review-source').value=useMesh()?'mask':'mesh';schedule();return}
    if((e.key==='ArrowUp'||e.key==='ArrowDown')&&e.target.type!=='range'){e.preventDefault();roll(e.key==='ArrowDown')}
  });
  function orientation(vector){
    const lps=d.direction.map(row=>row.reduce((a,x,i)=>a+x*vector[i],0));
    return lps.map((x,i)=>({mag:Math.abs(x),letter:[['R','L'],['A','P'],['I','S']][i][Number(x>=0)]}))
      .sort((a,b)=>b.mag-a.mag).filter(p=>p.mag>=.42).map(p=>p.letter).join('');
  }
  function render(){
    frame=0;if(view==='classic'&&!branchScene())return;
    draw();
    // markers are sized from the displayed image, so draw once more if fitting changed its size
    if(view!=='classic'&&fit()){drawKey='';schedule()}
  }
  function draw(){
    const window=$('window').value.split(',').map(Number),alpha=Number($('review-alpha').value)/100;
    const ink=useMesh()?[255,148,104]:[77,224,221],leg=branch.value,field=Number($('review-field').value);
    const key=isBranch()?[leg,arc,view!=='unroll',field].join('/'):[view,point[normals[view]]].join('/');
    if(key!==sectionKey){
      section=isBranch()?sampler.section(leg,arc,{mask:labels,pixelMm:.45,sideMm:field,axialOrientation:view!=='unroll'}):
        nativeSection(d,ct,labels,normals[view],point);
      sectionKey=key;contour=null;
    }
    if(view==='unroll'){
      const b=sampler.branches[leg],full=$('review-span').value==='full',range=full?b.lengthMm:Math.min(46,b.lengthMm);
      // centred on the current position, except at the two ends of the branch; 0.5 mm grid so rows do not shimmer
      const start=full?0:clamp(Math.round((arc-range/2)*2)/2,0,b.lengthMm-range);
      const half=clamp(Number($('half-band').value)||4,1,12),offset=clamp(Number($('radial-offset').value)||0,-12,12);
      const mk=[leg,start,range,full,half,offset].join('/');
      if(mk!==mapKey){
        const sample=(from,length)=>{
          const strip=sampler.unroll(leg,{startMm:from,lengthMm:length,arcStepMm:full?1:.5,bandMm:2*half,radiusOffsetMm:offset,mask:labels});
          return {map:strip,mesh:()=>mesh.wall(strip)};
        };
        const kind=[leg,range,full,half,offset].join('/');          // everything but the start
        const moved=!full&&map&&kind===stripKind?slide({map,mesh:mapMesh},start,sample):null;
        if(moved){map=moved.map;mapMesh=moved.mesh}
        else{map=sample(start,range).map;mapMesh=null}
        mapKey=mk;stripKind=kind;
      }
      if(!mapMesh&&useMesh())mapMesh=mesh.wall(map);
    }
    const display=[view,key,mapKey,window,alpha,name(),gt.key(),turn()].join('/');
    if(display===drawKey)return;drawKey=display;
    const dx=section.dx??section.pixelMm,dy=section.dy??section.pixelMm;
    const w=section.width,h=section.height;
    if(view!=='unroll'&&useMesh()&&!contour){
      contour=new Path2D();
      mesh.cut(section,Math.hypot(w*dx,h*dy)/2,(a,b,c,d)=>{
        contour.moveTo(w/2+a/dx,h/2+b/dy);contour.lineTo(w/2+c/dx,h/2+d/dy);
      });
    }
    $('slice-pair').style.setProperty('--slice-ratio',w*dx/(h*dy));
    const marks=gt.points(),sharp=marks.length>0;
    if(view!=='unroll'){
    raster($('review-raw'),section,{window,sharp});
    raster($('review-overlay'),section,{window,alpha,ink,path:useMesh()?contour:null,labels:useMesh()?null:section.labels,sharp});
    if(sharp){
      // left image: where the observer clicked (yellow); right image: coloured by distance to the registered mesh
      const near=sectionPoints(marks,section,gt.depth());
      drawPoints($('review-raw'),section,near,{plain:true});drawPoints($('review-overlay'),section,near,{labels:gt.labels()});
    }
    }
    if(branchScene()){
      setClassicSlice(point[2]);
      setEmbedded({section,canvas:$('review-overlay'),name:name(),alpha});
    }
    $('slice-caption').textContent=isBranch()?'Perpendicular CT · axial slice '+(d.offset[2]+point[2]+1):modes[view]+' CT';
    $('overlay-caption').textContent='Same CT + '+name();
    $('review-orientation').textContent='Left → right: '+orientation(section.u.map(x=>-x))+' → '+orientation(section.u)+
      ' · Top → bottom: '+orientation(section.v.map(x=>-x))+' → '+orientation(section.v);
    $('review-hint').textContent=view==='unroll'?
      'Along the vessel: wheel or ↑ ↓ · Around it: drag sideways, sideways scroll, Shift + wheel or ← → · Click a row to centre it · V switches overlay':
      'Wheel over the image or ↑ ↓ to step (elsewhere the wheel scrolls the page) · V switches overlay · Click a feature to locate it on axial CT';
    if(view==='unroll'){
      const flip=leg==='trunk',range=map.endMm-map.startMm;
      const row=clamp(Math.round((arc-map.startMm)/Math.max(.001,range)*(map.height-1)),0,map.height-1);
      const anchors=sampler.branches[leg].radiusAnchors;
      const typical=anchors.reduce((a,x)=>a+x.radius,0)/anchors.length+
        clamp(Number($('radial-offset').value)||0,-12,12);
      const ratio=2*Math.PI*typical/Math.max(1,range);
      // In a whole-branch overview the horizontal scale is degrees; keep all
      // 360 bins readable even on a long, narrow iliac limb.
      const full=$('review-span').value==='full';
      $('wall-pair').style.setProperty('--ratio',full?map.width/map.height:clamp(ratio,.12,5));
      const shift=Math.round(turn()*map.width/360)%map.width;
      raster($('wall-raw'),map,{window,flip,sharp,turn:shift});
      raster($('wall-overlay'),map,{window,flip,alpha,ink,labels:useMesh()?mapMesh:map.labels,sharp,turn:shift});
      for(const id of ['wall-raw','wall-overlay']){
        const ctx=$(id).getContext('2d'),y=flip?map.height-row-1:row;
        ctx.fillStyle='#82e4cb';ctx.fillRect(0,y,6,1);ctx.fillRect(map.width-6,y,6,1);
      }
      if(sharp){
        const onWall=wallPoints(marks,map,point=>sampler.nearestPosition(point.p.map((x,k)=>x/d.spacing[k])),flip)
          .map(point=>({...point,x:(point.x-shift+map.width)%map.width}));
        drawPoints($('wall-raw'),map,onWall,{plain:true});drawPoints($('wall-overlay'),map,onWall,{labels:gt.labels()});
      }
      $('wall-caption').textContent=(document.body.hasAttribute('data-paired')?'Unrolled CT + ':'Same unrolled CT + ')+name();
      $('review-range').textContent='360°'+(turn()?' · rotated '+turn()+'°':'')+' · top to bottom '+(flip?map.endMm:map.startMm).toFixed(0)+' → '+
        (flip?map.startMm:map.endMm).toFixed(0)+' mm from bifurcation · radius '+map.radiiMm[row].toFixed(1)+
        ' mm · radial band ±'+map.bandMm/2+' mm · click a row to centre it';
    }
  }
  function fit(){
    const image=$(view==='unroll'?'wall-overlay':'review-overlay');
    const below=$('review-help').offsetHeight+(view==='unroll'?$('review-range').offsetHeight:0)+22;
    const room=Math.max(150,Math.floor(innerHeight-(image.getBoundingClientRect().top+scrollY)-below))+'px';
    if(main.style.getPropertyValue('--fit')===room)return false;
    main.style.setProperty('--fit',room);return true;
  }
  function schedule(){
    if(!frame&&(view!=='classic'||branchScene()))frame=requestAnimationFrame(render);
    onState();
  }
  for(const id of ['review-source','review-span','review-field','half-band','radial-offset'])$(id).onchange=schedule;
  // markers are sized in screen pixels: redraw when the window changes, or when the toggle / observer / tolerance changes
  const redraw=()=>{drawKey='';schedule()};
  addEventListener('resize',redraw);
  // the free space also changes without a window resize (Display panel, wrapping controls): refit when the width changes
  let workWidth=0;
  new ResizeObserver(([entry])=>{const width=Math.round(entry.contentRect.width);if(width!==workWidth){workWidth=width;redraw()}})
    .observe(document.querySelector('.workspace'));
  $('review-alpha').oninput=schedule;$('window').addEventListener('change',schedule);
  for(const id of ['wall-raw','wall-overlay','review-raw','review-overlay']){
    $(id).onclick=e=>{
      if(id.startsWith('wall')&&dragged){dragged=false;return}        // the end of a drag is not a click
      if(frame){cancelAnimationFrame(frame);render()}
      const wall=id.startsWith('wall'),img=wall?map:section,rect=$(id).getBoundingClientRect();
      const col=clamp(Math.floor((e.clientX-rect.left)*img.width/rect.width),0,img.width-1);
      let row=clamp(Math.floor((e.clientY-rect.top)*img.height/rect.height),0,img.height-1);
      if(wall){if(branch.value==='trunk')row=img.height-row-1;setAt(img.arcMm[row]);return}
      const index=img.source[row*img.width+col];if(index<0)return;
      point=sampler.pointFromIndex(index);select('axial');
    };
  }
  function snapshot(){
    render();const canvas=document.createElement('canvas'),ctx=canvas.getContext('2d');
    canvas.width=1600;const unroll=view==='unroll';canvas.height=820;
    ctx.fillStyle='#10191e';ctx.fillRect(0,0,canvas.width,canvas.height);ctx.fillStyle='white';
    ctx.font='bold 27px sans-serif';ctx.fillText(d.key[1]+' · '+modes[view],24,43);
    ctx.font='18px sans-serif';ctx.fillText(d.key[0]+' / '+d.key[2]+' / '+d.key[3]+'  ·  '+$('review-position').textContent,24,75);
    function images(ids,y,h){
      const visible=ids.filter(id=>$(id).getClientRects().length);
      const panelWidth=visible.length===1?1552:764;
      for(const [j,id] of visible.entries()){
        const c=$(id),target=c.getBoundingClientRect(),scale=Math.min(panelWidth/target.width,h/target.height);
        const w=target.width*scale,sh=target.height*scale,x=24+j*794;
        ctx.fillText(c.previousElementSibling.textContent,x,y);ctx.drawImage(c,x+(panelWidth-w)/2,y+12,w,sh);
      }
    }
    images(unroll?['wall-raw','wall-overlay']:['review-raw','review-overlay'],111,595);
    ctx.fillText((unroll?'':$('review-orientation').textContent+' · ')+'CT window '+$('window').value+' HU · opacity '+$('review-alpha').value+'%',24,canvas.height-53);
    if(unroll)ctx.fillText($('review-range').textContent.split(' · click')[0],24,canvas.height-25);
    return {canvas,filename:d.key.join('_')+'_'+view+'.png'};
  }
  select(first?'unroll':'axial');
  const linkedInputs=['review-source','review-alpha','review-span','review-field','window','half-band','radial-offset'];
  function linkState(){
    const settings=Object.fromEntries(linkedInputs.map(id=>[id,$(id).value]));
    const nativeMm=isBranch()?null:point.map((index,k)=>
      (view==='classic'&&k===2?classicSlice():index)*d.spacing[k]-nativeAnchor[k]);
    return {view,branch:branch.value,arc:isBranch()?arc:null,nativeMm,turned,scenePlane:$('scene-plane').value,settings};
  }
  function applyLinkState(state){
    const priorWindow=$('window').value;
    for(const id of linkedInputs)$(id).value=state.settings[id];
    if(state.scenePlane==='axial'||first)$('scene-plane').value=state.scenePlane;
    if(modeButtons[state.view]&&!modeButtons[state.view].disabled&&
       (view!==state.view||(view==='classic'&&scenePlane!==$('scene-plane').value)))select(state.view);
    if(isBranch()){
      if(sampler.branches[state.branch]&&Number.isFinite(state.arc)){
        branch.value=state.branch;
        setAt(state.arc);
      }
    }else if(state.nativeMm){
      point=state.nativeMm.map((mm,k)=>clamp(Math.round((nativeAnchor[k]+mm)/d.spacing[k]),0,d.size[k]-1));
      if(view==='classic')setClassicSlice(point[2]);
      else controls();
    }
    turned=state.turned;
    if(view==='classic'&&!branchScene()&&priorWindow!==$('window').value)$('window').dispatchEvent(new Event('change'));
    redraw();
  }
  return {get classic(){return view==='classic'},snapshot,redraw,linkState,applyLinkState,reset(){
    turned=0;redraw();
    if(isBranch())setAt(home[branch.value])
    else setAt(Math.round(d.center[normals[view]]/d.spacing[normals[view]]));
  }};
}
