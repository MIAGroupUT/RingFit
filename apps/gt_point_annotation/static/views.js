import {Matrix4, OrthographicCamera, Vector3} from './three.module.min.js';
import {createWireCache,createTubeRenderer} from './wire-renderer.js';
import {createCutaway} from './wire-cutaway.js';
import {drawCTSection} from './section-renderer.js';

const PLANES = [
  {u: 1, v: 2, flip: true, letters: ['A', 'P', 'S', 'I']},
  {u: 0, v: 2, flip: true, letters: ['R', 'L', 'S', 'I']},
  {u: 0, v: 1, flip: false, letters: ['R', 'L', 'A', 'P']},
];
const DEFAULT_LAYERS = {
  mask:       {visible: true,  color: '#4de1bc', opacity: .78},
  uncertain:  {visible: true,  color: '#ffc26a', opacity: .76},
  markers:    {visible: true,  color: '#ffd280', opacity: 1},
  lines:      {visible: true,  color: '#77a1fc', opacity: .82},
  candidates: {visible: false, color: '#74a8ff', opacity: .85},
  warnings:   {visible: false, color: '#ff747d', opacity: .92},
  preview:    {visible: true,  color: '#fcf584', opacity: .95},
};
const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
const cssRgb = c => [1, 3, 5].map(pos => parseInt(c.slice(pos, pos + 2), 16));
const markerName = m => [m.leg, {5:'extension start', 6:'extension end', 7:'end of metal'}[m.type]].filter(Boolean).join(' · ');
const markerPosition = m => m.point || m.xyz;

function candidateColors(color) {
  const [r,g,b] = cssRgb(color);
  // Permutations keep neighbouring components distinguishable as the user changes the palette.
  return [[r,g,b],[b,r,g],[g,b,r],[Math.min(255,r+70),g,b],[r,Math.min(255,g+72),b],[b,g,r]];
}

function fitCanvas(canvas) {
  const box = canvas.getBoundingClientRect();
  const width = Math.max(1, Math.round(box.width));
  const height = Math.max(1, Math.round(box.height));
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
    return true;
  }
  return false;
}

function caption(ctx, text, x, y, color, align='center') {
  ctx.save();
  ctx.font = '600 12px system-ui, sans-serif';
  ctx.textBaseline = 'middle';
  ctx.textAlign = align;
  const w = ctx.measureText(text).width;
  const left = align === 'left' ? x : align === 'right' ? x - w : x - w / 2;
  ctx.fillStyle = 'rgba(7,14,19,.78)';
  ctx.fillRect(left-3,y-8,w+6,16);
  ctx.fillStyle = color;
  ctx.fillText(text, x, y);
  ctx.restore();
}

function drawMarker(ctx, m, x, y, color, opacity, labelY = y) {
  ctx.save();
  ctx.globalAlpha = opacity;
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(x, y - 5);
  ctx.lineTo(x + 5, y);
  ctx.lineTo(x, y + 5);
  ctx.lineTo(x - 5, y);
  ctx.closePath();
  ctx.stroke();
  const label = m.label || markerName(m);
  ctx.font = '600 12px system-ui, sans-serif';
  const labelX = clamp(x + 10, 5, Math.max(5, ctx.canvas.width - ctx.measureText(label).width - 5));
  if(Math.abs(labelY-y)>6) {
    ctx.beginPath();ctx.moveTo(x+4,y);ctx.lineTo(labelX-3,labelY);ctx.stroke();
  }
  caption(ctx, label, labelX, labelY, color, 'left');
  ctx.restore();
}

function drawMarkerLabels(ctx, projected, layer) {
  const {width:w,height:h}=ctx.canvas;
  const visible=projected.filter(({p:[x,y]})=>x>=0 && x<w && y>=0 && y<h).sort((a,b)=>a.p[1]-b.p[1]);
  const gap=Math.min(18,(h-20)/Math.max(1,visible.length-1));
  let lower=10;
  for(const item of visible) {
    item.labelY=Math.max(lower,item.p[1]);
    lower=item.labelY+gap;
  }
  let upper=h-10;
  for(let i=visible.length-1;i>=0;i--) {
    visible[i].labelY=Math.min(upper,visible[i].labelY);
    upper=visible[i].labelY-gap;
  }
  for(const {m,p:[x,y],labelY} of visible) drawMarker(ctx,m,x,y,layer.color,layer.opacity,labelY);
}

function createPlane(canvas, normal) {
  const imageCanvas = document.createElement('canvas');
  return {
    normal, canvas, ...PLANES[normal], ctx:canvas.getContext('2d', {alpha:false}),
    source:imageCanvas, sourceCtx:imageCanvas.getContext('2d'), image:null,
    atSlice:-1, dirty:true, zoom:1, pan:[0,0],
  };
}

export function createViews({canvases, onGesture = ()=>{}, onPosition = ()=>{}, onView = ()=>{}, onInspect = ()=>{}}) {
  const planes = canvases.slice(0,3).map((c,i)=>createPlane(c,2-i));
  const cloud = createCloud(canvases[3], (xyz,labels,source)=>{
    if(settings.inspect3d) onInspect(xyz,labels,source);
    else if(!guided || settings.predictionMode) setPosition(xyz);
  });
  const settings = {render3d:'wire',nearSide:false,tool:'navigate', brushSize:1, mipMm:7, window:2000, level:500,
    threshold:500, thresholdPreview:false, compare:false};
  const layers = Object.fromEntries(Object.entries(DEFAULT_LAYERS).map(([key,val])=>[key,{...val}]));
  let data, strides, position=[0,0,0], axis=2, mipAxis=-1, frame=0, gesture=null, hover=null;

  let proposal=null, guided=false, generation=0, predictedMask=null, predictedIndices=null;
  let predictionKeys=new WeakMap(), nextPrediction=0;

  function slab(n) {
    const radius = n===mipAxis ? Math.max(0,Math.floor(settings.mipMm / data.spacing[n] / 2)) : 0;
    return [Math.max(0,position[n]-radius), Math.min(data.size[n]-1,position[n]+radius)];
  }

  function geometry(p) {
    const {canvas,u,v} = p;
    const margin = 12;
    const scale = Math.max(.001, Math.min((canvas.width-2*margin)/(data.size[u]*data.spacing[u]),
                           (canvas.height-2*margin)/(data.size[v]*data.spacing[v]))) * p.zoom;
    const sx = scale*data.spacing[u], sy=scale*data.spacing[v];
    const left = (canvas.width - data.size[u]*sx)/2 + p.pan[0];
    const top = (canvas.height - data.size[v]*sy)/2 + p.pan[1];
    return {sx, sy, left, top};
  }

  function screen(p, point, geom) {
    return [geom.left + (point[p.u]+.5)*geom.sx,
      geom.top + ((p.flip ? data.size[p.v]-1-point[p.v] : point[p.v])+.5)*geom.sy];
  }

  function hitPoint(p, clientX, clientY, allowClamp=false) {
    const box=p.canvas.getBoundingClientRect(), g=geometry(p);
    const x = clientX-box.left, y=clientY-box.top;
    const point = position.slice();
    point[p.u]=Math.floor((x-g.left)/g.sx);
    point[p.v]=Math.floor((y-g.top)/g.sy);
    if(p.flip) point[p.v]=data.size[p.v]-1-point[p.v];
    const inside = point[p.u]>=0 && point[p.u]<data.size[p.u] && point[p.v]>=0 && point[p.v]<data.size[p.v];
    if(!inside && !allowClamp) return null;
    point[p.u]=clamp(point[p.u],0,data.size[p.u]-1);
    point[p.v]=clamp(point[p.v],0,data.size[p.v]-1);
    return point;
  }

  function raster(p) {
    const {size,ct,draft,editor} = data;
    const w=size[p.u], h=size[p.v], n=p.normal, [low,high]=slab(n);
    if (!p.image || p.source.width!==w || p.source.height!==h) {
      p.source.width=w; p.source.height=h;
      p.image=p.sourceCtx.createImageData(w,h);
    }
    const out=p.image.data, stepU=strides[p.u], stepV=strides[p.v], stepN=strides[n];
    const compare=settings.compare && !settings.predictionMode;
    const mask=settings.prediction?.mask || (compare ? draft : editor.mask);
    const uncertain=compare ? draft : editor.uncertain;
    const cand=settings.candidates || editor.candidate;
    const warn=settings.warnings || editor.suspicious;
    const preview=settings.preview || editor.preview;
    const overlays=!settings.peekCT;
    const showMask=overlays && (settings.predictionMode || layers.mask.visible);
    const maskOpacity=settings.predictionMode ? Math.max(.55,layers.mask.opacity) : layers.mask.opacity;
    const showUncertain=overlays && !settings.predictionMode && layers.uncertain.visible;
    const showCandidate=overlays && !settings.predictionMode && !compare && layers.candidates.visible && cand?.length;
    const showWarn=overlays && !settings.predictionMode && !compare && layers.warnings.visible && warn?.length;
    const showPreview=overlays && !settings.predictionMode && !compare && layers.preview.visible && preview?.length;
    const uncertainValue=compare ? 2 : 1;
    const colors=Object.fromEntries(Object.entries(layers).map(([k,l])=>[k,cssRgb(l.color)]));
    const palette=candidateColors(layers.candidates.color);
    const win=Math.max(1,settings.window), min=settings.level-win/2, scale=255/win;
    let offset=0;
    function blend(rgb,alpha) {
      const keep=1-alpha;
      out[offset]=out[offset]*keep+rgb[0]*alpha;
      out[offset+1]=out[offset+1]*keep+rgb[1]*alpha;
      out[offset+2]=out[offset+2]*keep+rgb[2]*alpha;
    }
    const thresholdColor=[245,160,230];
    for (let row=0;row<h;row++) {
      const rowBase=(p.flip?h-1-row:row)*stepV;
      for (let col=0;col<w;col++) {
        const first=rowBase + col*stepU + low*stepN;
        let maxHu=-Infinity, maskSeen=false, uncertainSeen=false, warning=false, trace=false, component=0, ch=-Infinity;
        for (let depth=low,idx=first;depth<=high;depth++,idx+=stepN) {
          const hu=ct[idx];
          if(hu>maxHu) maxHu=hu;
          if(showMask && mask[idx]===1) maskSeen=true;
          if(showUncertain && uncertain?.[idx]===uncertainValue) uncertainSeen=true;
          if(showCandidate && cand[idx]>0 && hu>ch) { component=cand[idx]; ch=hu; }
          if(showWarn && warn[idx]) warning=true;
          if(showPreview && preview[idx]) trace=true;
        }
        const grey=clamp((maxHu-min)*scale,0,255);
        out[offset]=grey;out[offset+1]=grey;out[offset+2]=grey;out[offset+3]=255;
        if(overlays && settings.thresholdPreview && maxHu>settings.threshold) blend(thresholdColor,.52);
        if(uncertainSeen) blend(colors.uncertain,layers.uncertain.opacity);
        if(component) blend(palette[(component-1)%palette.length],layers.candidates.opacity);
        if(maskSeen) blend(colors.mask,maskOpacity);
        if(warning) blend(colors.warnings,layers.warnings.opacity);
        if(trace) blend(colors.preview,layers.preview.opacity);
        offset+=4;
      }
    }
    p.proposalPath=null;
    if(proposal) {
      const projected=new Set();
      let count=0;
      for(const idx of proposal.indices) {
        const k=Math.floor(idx/stepN)%size[n];
        if(k<low || k>high) continue;
        count++;
        const x=Math.floor(idx/stepU)%size[p.u], y=Math.floor(idx/stepV)%size[p.v];
        projected.add(x+(p.flip ? h-1-y : y)*w);
      }
      p.visibleVoxels=count;
      if(overlays && projected.size) {
        const path=new Path2D(), tint=[255,196,85];
        for(const pixel of projected) {
          offset=pixel*4;blend(tint,.32);
          const x=pixel%w,y=Math.floor(pixel/w);
          if(y===0 || !projected.has(pixel-w)) {path.moveTo(x,y);path.lineTo(x+1,y);}
          if(y===h-1 || !projected.has(pixel+w)) {path.moveTo(x,y+1);path.lineTo(x+1,y+1);}
          if(x===0 || !projected.has(pixel-1)) {path.moveTo(x,y);path.lineTo(x,y+1);}
          if(x===w-1 || !projected.has(pixel+1)) {path.moveTo(x+1,y);path.lineTo(x+1,y+1);}
        }
        p.proposalPath=path;
      }
    }
    p.sourceCtx.putImageData(p.image,0,0);
    p.dirty=false; p.atSlice=position[n];
  }

  function drawLineSections(p, g, low, high) {
    const {ctx,normal:n} = p;
    ctx.save();
    ctx.strokeStyle=layers.lines.color; ctx.globalAlpha=layers.lines.opacity; ctx.lineWidth=1.5; ctx.lineCap='round';
    ctx.beginPath();
    for(const points of Object.values(data.lines)) {
      for(let j=1;j<points.length;j++) {
        const a=points[j-1], b=points[j];
        if(Math.min(a[n],b[n])>high || Math.max(a[n],b[n])<low) continue;
        let t0=0, t1=1;
        if(a[n]!==b[n]) {
          const s=(low-a[n])/(b[n]-a[n]), t=(high-a[n])/(b[n]-a[n]);
          t0=clamp(Math.min(s,t),0,1); t1=clamp(Math.max(s,t),0,1);
        }
        const from=screen(p,a,g), to=screen(p,b,g);
        const dx=to[0]-from[0], dy=to[1]-from[1];
        const x=from[0]+t0*dx, y=from[1]+t0*dy;
        ctx.moveTo(x,y);
        // A centerline perpendicular to the section intersects it in a single point.
        if(Math.abs(dx)+Math.abs(dy)<.01) ctx.lineTo(x+.01,y);
        else ctx.lineTo(from[0]+t1*dx,from[1]+t1*dy);
      }
    }
    ctx.stroke();ctx.restore();
  }

  function renderPlane(p) {
    fitCanvas(p.canvas);
    const {ctx,canvas,normal:n}=p, w=canvas.width,h=canvas.height;
    if(w<=1 || h<=1) return;
    ctx.fillStyle='#080e13';ctx.fillRect(0,0,w,h);
    if(!data) return;
    if(p.dirty || position[n]!==p.atSlice) raster(p);
    const g=geometry(p);
    ctx.imageSmoothingEnabled=false;
    ctx.drawImage(p.source,g.left,g.top,data.size[p.u]*g.sx,data.size[p.v]*g.sy);
    const [low,high]=slab(n);
    if(!settings.peekCT && layers.lines.visible) drawLineSections(p,g,low-.5,high+.5);
    if(!settings.peekCT && layers.markers.visible) {
      const projected=[];
      for(const m of data.markers) {
        const point=markerPosition(m);
        if(point[n]>=low-.5 && point[n]<=high+.5) projected.push({m,p:screen(p,point,g)});
      }
      drawMarkerLabels(ctx,projected,layers.markers);
    }
    const [x,y]=screen(p,position,g);
    if(p.proposalPath) {
      const path=new Path2D();
      path.addPath(p.proposalPath,new DOMMatrix([g.sx,0,0,g.sy,g.left,g.top]));
      ctx.strokeStyle='#ffce6d';ctx.lineWidth=1.7;ctx.stroke(path);
    }
    if(!settings.peekCT && (!guided || settings.predictionMode)) {
      ctx.strokeStyle='rgba(113,217,208,.66)';ctx.lineWidth=1;ctx.beginPath();
      ctx.moveTo(0,y+.5);ctx.lineTo(x-7,y+.5);ctx.moveTo(x+7,y+.5);ctx.lineTo(w,y+.5);
      ctx.moveTo(x+.5,0);ctx.lineTo(x+.5,y-7);ctx.moveTo(x+.5,y+7);ctx.lineTo(x+.5,h);ctx.stroke();
    }
    if(!guided && hover?.p===p && ['smart','paint','erase'].includes(settings.tool)) {
      const rad = Math.max(.5,settings.brushSize / 2);
      ctx.strokeStyle=settings.tool==='erase'?'#ff9a98':'#eefff9';
      const shift=settings.brushSize%2===0 ? .5 : 0;
      ctx.beginPath();ctx.ellipse(x+shift*g.sx,y+(p.flip?-1:1)*shift*g.sy,
        Math.max(2,rad*g.sx),Math.max(2,rad*g.sy),0,0,2*Math.PI);ctx.stroke();
    }
    if(gesture?.p===p && gesture.path.length) {
      const path=gesture.path;
      ctx.strokeStyle='#fece70';ctx.lineWidth=2;ctx.setLineDash([4,3]);ctx.beginPath();
      const a=screen(p,path[0],g), b=screen(p,path.at(-1),g);
      if(settings.tool==='box') ctx.rect(...a,b[0]-a[0],b[1]-a[1]);
      else {
        ctx.moveTo(...a);
        for(const vertex of path.slice(1)) ctx.lineTo(...screen(p,vertex,g));
        ctx.closePath();
      }
      ctx.stroke();ctx.setLineDash([]);
    }
    if(proposal && p.visibleVoxels<proposal.indices.length && n===axis && !settings.peekCT) {
      const total=proposal.indices.length, count=p.visibleVoxels, percent=Math.round(100*count/total);
      caption(ctx,percent+'% of proposal in slab · '+count+' / '+total,10,h-13,'#ffcf7e','left');
    }
    const [l,r,t,b]=p.letters;
    caption(ctx,l,10,h/2,'#c3d5dd');caption(ctx,r,w-10,h/2,'#c3d5dd');
    caption(ctx,t,w/2,10,'#c3d5dd');caption(ctx,b,w/2,h-11,'#c3d5dd');
  }

  function queue() {
    if(!frame) frame=requestAnimationFrame(()=>{
      frame=0;
      for(const p of planes) renderPlane(p);
    });
  }

  function refresh(maskChanged=false) {
    for(const p of planes) p.dirty=true;
    queue();
    cloud.schedule(maskChanged);
  }

  function select(n) {
    if(axis!==n) {axis=n; onView(axis,axis===mipAxis); onPosition(position.slice(),axis);}
  }

  function setPosition(point) {
    if(!data) return;
    const next=point.map((v,i)=>clamp(Math.round(v),0,data.size[i]-1));
    if(next.some((v,i)=>v!==position[i])) {
      position=next;
      onPosition(next.slice(),axis);
    }
    queue();
  }

  function set(options) {
    const {layers:updated,axis:newAxis,...rest}=options;
    if(newAxis!==undefined) select(newAxis);
    if(updated) for(const [key,layer] of Object.entries(updated)) if(layers[key]) Object.assign(layers[key],layer);
    const rebuild=('compare' in rest) && settings.compare!==rest.compare;
    Object.assign(settings,rest);
    refresh(rebuild);
  }

  function toggleMip() {
    mipAxis=mipAxis===axis ? -1 : axis;
    onView(axis,axis===mipAxis);
    refresh();
  }

  function step(delta) {
    if(!data) return;
    const next=position.slice();next[axis]+=delta;setPosition(next);
  }

  function zoom(factor, p=planes.find(view=>view.normal===axis), anchor) {
    if(!data) return;
    const old=p.zoom;
    p.zoom=clamp(p.zoom*factor,.35,15);
    if(anchor) {
      const ratio=p.zoom/old;
      const cx=p.canvas.width/2, cy=p.canvas.height/2;
      p.pan=[(p.pan[0]+cx-anchor[0])*ratio+anchor[0]-cx,
             (p.pan[1]+cy-anchor[1])*ratio+anchor[1]-cy];
    }
    queue();
  }

  function reset() {
    for(const p of planes) {p.zoom=1;p.pan=[0,0];}
    cloud.reset();
    if(settings.predictionMode) cloud.fitPrediction(predictedIndices);
    queue();
  }

  function emit(p,phase,point,e) {
    if(guided || settings.predictionMode) return;
    const xyz=point.slice(), bounds=slab(p.normal);
    if(p.normal===mipAxis && ['component','trace','candidate'].includes(settings.tool)) {
      let best=-Infinity;
      for(let k=bounds[0];k<=bounds[1];k++) {
        const test=point.slice();test[p.normal]=k;
        const i=test[0]+test[1]*strides[1]+test[2]*strides[2];
        const eligible=settings.tool==='trace' || (settings.tool==='component' ? data.editor.mask[i] : data.editor.candidate?.[i]>0);
        if(eligible && data.ct[i]>best) {best=data.ct[i];xyz[p.normal]=k;}
      }
    }
    onGesture({phase,xyz,index:xyz[0]+xyz[1]*strides[1]+xyz[2]*strides[2],
      axis:p.normal,shift:e.shiftKey,slab:bounds});
  }

  for(const p of planes) {
    const c=p.canvas;
    c.style.touchAction='none';
    c.addEventListener('contextmenu',e=>e.preventDefault());
    c.addEventListener('pointerdown',e=>{
      if(!data || gesture) return;
      e.preventDefault();
      select(p.normal);
      const pan=e.button===1 || e.button===2 || e.altKey;
      const point=hitPoint(p,e.clientX,e.clientY);
      if(!pan && (!point || (guided && !settings.predictionMode))) return;
      c.setPointerCapture(e.pointerId);
      gesture={p,pan,id:e.pointerId,last:[e.clientX,e.clientY],point,path:[]};
      if(pan) {c.style.cursor='grabbing';return;}
      hover={p};
      setPosition(point);
      if(!guided && !settings.predictionMode && ['box','lasso'].includes(settings.tool)) gesture.path.push(point);
      emit(p,'start',point,e);
    });
    c.addEventListener('pointermove',e=>{
      if(!data || (gesture && (gesture.p!==p || e.pointerId!==gesture.id))) return;
      if(gesture?.pan) {
        p.pan[0]+=e.clientX-gesture.last[0];p.pan[1]+=e.clientY-gesture.last[1];
        gesture.last=[e.clientX,e.clientY];queue();return;
      }
      if((guided || settings.predictionMode) && !gesture) return;
      const point=hitPoint(p,e.clientX,e.clientY,!!gesture);
      if(!point) {hover=null;queue();return;}
      select(p.normal);hover={p};setPosition(point);
      if(gesture && point.some((v,i)=>v!==gesture.point[i])) {
        gesture.point=point;
        if(!guided && !settings.predictionMode && ['box','lasso'].includes(settings.tool)) gesture.path.push(point);
        emit(p,'move',point,e);
      }
    });
    function finish(e,phase) {
      if(!gesture || gesture.p!==p || e.pointerId!==gesture.id) return;
      const active=gesture;
      gesture=null;c.style.cursor='';
      if(!active.pan) {
        const point=hitPoint(p,e.clientX,e.clientY,true) || active.point;
        emit(p,phase,point,e);
      }
      if(c.hasPointerCapture(e.pointerId)) c.releasePointerCapture(e.pointerId);
      queue();
    }
    c.addEventListener('pointerup',e=>finish(e,'end'));
    c.addEventListener('pointercancel',e=>finish(e,'cancel'));
    c.addEventListener('lostpointercapture',e=>finish(e,'cancel'));
    c.addEventListener('pointerleave',()=>{hover=null;queue();});
    c.addEventListener('wheel',e=>{
      if(!data) return;
      e.preventDefault();select(p.normal);
      if(e.ctrlKey || e.metaKey) {
        const box=c.getBoundingClientRect();
        zoom(Math.exp(clamp(-e.deltaY/350,-.5,.5)),p,[e.clientX-box.left,e.clientY-box.top]);
      } else step(e.deltaY>0?-1:1);
    },{passive:false});
  }

  function clearPrediction() {
    settings.predictionMode=false;settings.prediction=null;
    predictedMask=null;predictedIndices=null;refresh();
  }
  function setPrediction(indices) {
    if(!data) return;
    if(indices===null) {
      settings.prediction=null;
    } else {
      for(const i of indices) {
        if(!Number.isInteger(i) || i<0 || i>=data.ct.length) throw Error('Predicted voxel is outside the crop');
      }
      // Reuse the lookup image when a new confidence threshold changes a sparse mask.
      // The two editable layers remain owned by the editor.
      let variant=predictionKeys.get(indices);
      if(!variant || variant.snapshot.length!==indices.length || !variant.snapshot.every((v,i)=>v===indices[i])) {
        variant={snapshot:Uint32Array.from(indices),revision:++nextPrediction};
        predictionKeys.set(indices,variant);
      }
      if(predictedIndices!==variant.snapshot) {
        if(predictedMask) {
          for(const i of predictedIndices) predictedMask[i]=0;
        } else predictedMask=new Uint8Array(data.ct.length);
        predictedIndices=variant.snapshot;
        for(const i of predictedIndices) predictedMask[i]=1;
      }
      settings.prediction={mask:predictedMask,indices:predictedIndices,revision:variant.revision};
    }
    settings.predictionMode=true;settings.peekCT=false;refresh();
  }

  function prepareProposal(input,anchor) {
    if(!data || !input?.length) return null;
    const indices=Uint32Array.from(new Set(input));
    const min=[Infinity,Infinity,Infinity],max=[-Infinity,-Infinity,-Infinity],sum=[0,0,0];
    function toPoint(i) {
      return [i%data.size[0],Math.floor(i/strides[1])%data.size[1],Math.floor(i/strides[2])];
    }
    for(const i of indices) {
      if(i>=data.ct.length) throw Error('Proposal voxel is outside the crop');
      const point=toPoint(i);
      for(let k=0;k<3;k++) {
        min[k]=Math.min(min[k],point[k]);max[k]=Math.max(max[k],point[k]);sum[k]+=point[k];
      }
    }
    if(Number.isInteger(anchor)) anchor=anchor>=0 && anchor<data.ct.length ? toPoint(anchor) : null;
    if(!anchor?.length) {
      const center=sum.map(n=>n/indices.length);
      let best=Infinity;
      for(const i of indices) {
        const point=toPoint(i);
        const distance=point.reduce((d,v,k)=>d+((v-center[k])*data.spacing[k])**2,0);
        if(distance<best) {best=distance;anchor=point;}
      }
    }
    anchor=Array.from(anchor,(v,k)=>clamp(Math.round(v),0,data.size[k]-1));
    let bestAxis=2,bestScore=-1;
    const slabs=[0,0,0];
    for(const n of [2,1,0]) {
      const {u,v}=PLANES[n], histogram=new Uint32Array(data.size[n]);
      for(const i of indices) histogram[Math.abs(toPoint(i)[n]-anchor[n])]++;
      let radius=0,covered=histogram[0];
      const maxRadius=Math.floor(15/(2*data.spacing[n]));
      while(covered<indices.length*.9 && radius<maxRadius && radius+1<histogram.length) covered+=histogram[++radius];
      slabs[n]=clamp(Math.ceil(2*radius*data.spacing[n]),3,15);
      const shownRadius=Math.floor(slabs[n]/(2*data.spacing[n]));
      const projected=new Set();
      let inside=0;
      for(const i of indices) {
        const p=toPoint(i);
        if(Math.abs(p[n]-anchor[n])<=shownRadius) {
          projected.add(p[u]+p[v]*data.size[u]);inside++;
        }
      }
      // Reward a slab that captures the question and a plane that separates its voxels.
      // Physical in-plane resolution breaks ties, followed by the thinner slab.
      const coverage=inside/indices.length, separation=projected.size/Math.max(1,inside);
      const score=coverage*(.68+.32*separation) - .0008*slabs[n] - .0003*(data.spacing[u]+data.spacing[v]);
      if(score>bestScore) {bestScore=score;bestAxis=n;}
    }
    proposal={indices,min,max,anchor,slabs};
    settings.proposalIndices=indices;
    settings.peekCT=false;
    return bestAxis;
  }

  function coverage(n=axis) {
    if(!proposal) return null;
    const [low,high]=slab(n);
    let count=0;
    for(const i of proposal.indices) {
      const slice=Math.floor(i/strides[n])%data.size[n];
      if(slice>=low && slice<=high) count++;
    }
    const total=proposal.indices.length;
    return {axis:n,anchor:proposal.anchor.slice(),slabMm:n===mipAxis?settings.mipMm:data.spacing[n],
      coverage:count/total,visibleVoxels:count,totalVoxels:total};
  }

  function frameProposal(n) {
    if(!proposal) return null;
    const {anchor,min,max}=proposal;
    select(n);
    mipAxis=n;settings.mipMm=proposal.slabs[n];
    setPosition(anchor);
    // The field includes anatomical context around a one-voxel question and
    // grows with long segments. Framing is in physical millimetres in every plane.
    const diam=min.map((lo,k)=>2*Math.max(anchor[k]-lo,max[k]-anchor[k])*data.spacing[k]+18);
    for(const p of planes) {
      fitCanvas(p.canvas);
      if(p.canvas.width<=1 || p.canvas.height<=1) continue;
      p.zoom=1;p.pan=[0,0];
      const g=geometry(p), base=g.sx/data.spacing[p.u];
      const scale=Math.min((p.canvas.width-28)/Math.max(48,diam[p.u]),(p.canvas.height-28)/Math.max(48,diam[p.v]));
      p.zoom=clamp(scale/base,.35,20);
      const [px,py]=screen(p,anchor,geometry(p));
      p.pan=[p.canvas.width/2-px,p.canvas.height/2-py];
    }
    cloud.framePoint(anchor,Math.max(48,...diam));
    onView(axis,true);refresh();
    return coverage();
  }

  function captureView() {
    return {generation,position:position.slice(),axis,mipAxis,mipMm:settings.mipMm,
      panes:planes.map(p=>({pan:p.pan.slice(),zoom:p.zoom})),cloud:cloud.pose()};
  }
  function restoreView(saved) {
    if(!saved || saved.generation!==generation) return;
    mipAxis=saved.mipAxis;settings.mipMm=saved.mipMm;
    for(const [j,p] of planes.entries()) {p.pan=saved.panes[j].pan;p.zoom=saved.panes[j].zoom;}
    select(saved.axis);setPosition(saved.position);cloud.restorePose(saved.cloud);
    onView(axis,mipAxis===axis);refresh();
  }
  function setGuided(enabled) {
    guided=!!enabled;hover=null;
    if(guided) gesture=null;
    queue();
  }
  function peekCT(enabled) {
    settings.peekCT=!!enabled;
    refresh();
  }
  function clearProposal() {
    proposal=null;settings.proposalIndices=null;settings.peekCT=false;refresh();
  }

  const resize=new ResizeObserver(()=>{queue();cloud.schedule(false);});
  for(const c of canvases) resize.observe(c);
  function load(metadata) {
    predictionKeys=new WeakMap();nextPrediction=0;
    data=metadata;generation++;settings.ctSection=null;proposal=null;settings.proposalIndices=null;settings.peekCT=false;
    settings.prediction=null;settings.predictionMode=false;predictedMask=null;predictedIndices=null;
    gesture=null; hover=null; mipAxis=-1; axis=2;
    const [nx,ny]=data.size;strides=[1,nx,nx*ny];
    // Start on the frame at the bifurcation, where the trunk meets the limbs.
    const start=data.lines.trunk?.[0] || data.size.map(n=>(n-1)/2);
    position=start.map((v,i)=>clamp(Math.round(v),0,data.size[i]-1));
    cloud.load(data,layers,settings);
    reset();refresh(true);onPosition(position.slice(),axis);onView(axis,false);
  }
  return {load,set,refresh,step,zoom,reset,toggleMip,setPosition,prepareProposal,frameProposal,
    setGuided,peekCT,clearProposal,captureView,restoreView,setPrediction,clearPrediction,
    setCTSection:cloud.setCTSection,faceCTSection:cloud.faceCTSection,centerCTSection:cloud.centerCTSection,
    displayedMask:cloud.displayedMask,
    get predictionVisible(){return !!settings.prediction;},get render3d(){return settings.render3d;},
    get coverage(){return coverage();},get slabMm(){return settings.mipMm;},get caseVersion(){return generation;},
    get position(){return position.slice();},get axis(){return axis;},get mipAxis(){return mipAxis;}};
}

// Three.js supplies the LPS camera and projection. A small depth buffer gives
// reproducible voxel picking on SSH clients and machines without WebGL.
function createCloud(canvas, onPick) {
  const ctx=canvas.getContext('2d',{alpha:false});
  const camera=new OrthographicCamera(-1,1,1,-1,.1,100000);
  camera.up.set(0,0,1);
  const matrix=new Matrix4();
  const target=new Vector3(),homeTarget=new Vector3();
  let data, layers, settings, draftActive=[], draftDoubt=[], draftBinary=null, span=1;
  let yaw=-.26, pitch=.10, scale=1, zoom=1, drag=null, timer=0;
  let bitmap, depth, pick, lastCandidates, candidateIndices=[],cutaway=null,maskEpoch=0;
  const wires=createWireCache(()=>schedule()),drawTubes=createTubeRenderer();
  const projectIndex=i=>{const point=xyz(i);return project(point[0],point[1],point[2]);};
  const cutDepth=i=>cutaway.signedDepth(i,matrix.elements);
  const points=[0,0,0], screen=[0,0,0];
  function xyz(i) {
    const nx=data.size[0], ny=data.size[1];
    points[0]=(i%nx)*data.spacing[0];
    points[1]=(Math.floor(i/nx)%ny)*data.spacing[1];
    points[2]=Math.floor(i/(nx*ny))*data.spacing[2];
    return points;
  }
  function project(x,y,z) {
    const m=matrix.elements;
    screen[0]=(1+m[0]*x+m[4]*y+m[8]*z+m[12])*canvas.width/2;
    screen[1]=(1-m[1]*x-m[5]*y-m[9]*z-m[13])*canvas.height/2;
    screen[2]=m[2]*x+m[6]*y+m[10]*z+m[14];
    return screen;
  }
  function projectVoxel(p) {
    return project(p[0]*data.spacing[0],p[1]*data.spacing[1],p[2]*data.spacing[2]);
  }

  function load(metadata, styles, options) {
    wires.reset();maskEpoch=0;cutaway=null;
    canvas.dataset.ctSection='off';canvas.dataset.sectionPixels='0';
    delete canvas.dataset.sectionLeg;delete canvas.dataset.sectionArcMm;
    data=metadata;layers=styles;settings=options;lastCandidates=null;candidateIndices=[];
    draftActive=[];draftDoubt=[];draftBinary=null;
    const min=[Infinity,Infinity,Infinity], max=[-Infinity,-Infinity,-Infinity];
    for(let i=0;i<data.draft.length;i++) {
      if(data.draft[i]===1) draftActive.push(i);
      if(data.draft[i]===2) draftDoubt.push(i);
      if(data.draft[i]!==1 && !data.editor.mask[i]) continue;
      const p=xyz(i);
      for(let k=0;k<3;k++) {min[k]=Math.min(min[k],p[k]);max[k]=Math.max(max[k],p[k]);}
    }
    if(!Number.isFinite(min[0])) {
      for(let k=0;k<3;k++) {min[k]=0;max[k]=(data.size[k]-1)*data.spacing[k];}
    }
    target.set(...min.map((v,k)=>(v+max[k])/2));homeTarget.copy(target);
    span=Math.max(10,max[2]-min[2],Math.hypot(max[0]-min[0],max[1]-min[1]))*1.12;
  }

  function displayedMask() {
    if(!data) return null;
    if(settings.prediction) return {labels:settings.prediction.mask,source:'prediction',revision:settings.prediction.revision};
    if(settings.compare && !settings.predictionMode) {
      if(!draftBinary) {
        draftBinary=new Uint8Array(data.ct.length);
        for(const i of draftActive) draftBinary[i]=1;
      }
      return {labels:draftBinary,source:'draft',revision:0};
    }
    return {labels:data.editor.mask,source:'current',revision:data.editor.revision ?? maskEpoch};
  }
  function setCTSection(section) {
    if(!settings) return;
    if(section) {
      const n=section.width*section.height;
      if(!Number.isInteger(n) || n<1 || section.hu?.length!==n || section.source?.length!==n ||
         !(section.pixelMm>0) || ![section.center,section.u,section.v].every(p=>p?.length===3 && p.every(Number.isFinite))) {
        throw Error('Invalid CT section geometry or samples');
      }
    }
    settings.ctSection=section;
    canvas.dataset.ctSection=section?'on':'off';canvas.dataset.sectionPixels='0';
    delete canvas.dataset.sectionLeg;delete canvas.dataset.sectionArcMm;
    schedule();
  }
  function centerCTSection() {
    const section=settings?.ctSection;
    if(!section) return false;
    target.fromArray(section.center);
    schedule();
    return true;
  }
  function faceCTSection() {
    const section=settings?.ctSection;
    if(!section) return false;
    const u=new Vector3().fromArray(section.u),v=new Vector3().fromArray(section.v);
    const normal=new Vector3().crossVectors(u,v).normalize();
    const facing=new Vector3(Math.sin(yaw)*Math.cos(pitch),-Math.cos(yaw)*Math.cos(pitch),Math.sin(pitch));
    if(normal.dot(facing)<0) normal.negate();
    // Approach from the current side. A 30-degree tilt retains wire depth cues.
    const tangent=facing.clone().addScaledVector(normal,-normal.dot(facing));
    if(tangent.lengthSq()<1e-8) tangent.copy(v);
    const toward=normal.multiplyScalar(Math.cos(Math.PI/6)).addScaledVector(tangent.normalize(),.5);
    yaw=Math.atan2(toward.x,-toward.y);pitch=Math.asin(clamp(toward.z,-.998,.998));
    const field=Math.max(68,1.4*section.pixelMm*Math.max(section.width,section.height)+3);
    zoom=clamp(span/field,.025,16);
    return centerCTSection();
  }
  function setCamera() {
    const w=canvas.width,h=canvas.height;
    const portrait=Math.min(1,w/h), half=span/(2*zoom*portrait);
    camera.left=-half*w/h;camera.right=half*w/h;camera.top=half;camera.bottom=-half;
    const dist=span*4;
    camera.position.set(target.x+dist*Math.sin(yaw)*Math.cos(pitch),
      target.y-dist*Math.cos(yaw)*Math.cos(pitch),target.z+dist*Math.sin(pitch));
    camera.far=dist*3;
    camera.lookAt(target);camera.updateProjectionMatrix();camera.updateMatrixWorld();
    matrix.multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse);
    scale=h/(2*half);
  }

  function scatter(indices, layer, getColor, pickable, frontOffset=0) {
    if(!layer.visible || layer.opacity<=0 || !indices) return;
    const color=cssRgb(layer.color), noColorOverride=!getColor;
    const w=canvas.width,h=canvas.height,pixels=bitmap.data;
    const radius=clamp(Math.min(data.spacing[0],data.spacing[1])*scale*.67,.75,8);
    const squared=radius*radius;
    for(const i of indices) {
      const q=projectIndex(i);
      const px=q[0],py=q[1],dist=q[2]-frontOffset;
      if(px<-radius || px>=w+radius || py<-radius || py>=h+radius) continue;
      const rgb=noColorOverride ? color : getColor(i);
      if(!rgb || (settings.nearSide && cutDepth(i)>0)) continue;
      // Slight depth cue preserves the distinction between the near and far walls of a ring.
      const light=clamp(.88-(dist+1/3)*1.6,.45,1.15);
      const x1=Math.max(0,Math.ceil(px-radius)), x2=Math.min(w-1,Math.floor(px+radius));
      const y1=Math.max(0,Math.ceil(py-radius)), y2=Math.min(h-1,Math.floor(py+radius));
      for(let y=y1;y<=y2;y++) for(let x=x1;x<=x2;x++) {
        const d=(px-x)**2+(py-y)**2;
        if(d>squared) continue;
        const idx=y*w+x;
        if(dist>depth[idx]+1e-7) continue;
        depth[idx]=dist;pick[idx]=pickable || (settings.inspect3d && pick[idx]===i) ? i : -1;
        const shade=light*(1-.20*d/squared),j=idx*4;
        const keep=1-layer.opacity;
        pixels[j]=pixels[j]*keep+rgb[0]*shade*layer.opacity;
        pixels[j+1]=pixels[j+1]*keep+rgb[1]*shade*layer.opacity;
        pixels[j+2]=pixels[j+2]*keep+rgb[2]*shade*layer.opacity;
      }
    }
  }

  function drawAxes() {
    const cx=42,cy=canvas.height-40,len=23,m=matrix.elements;
    const directions=[['L','R','#e59d98',0],['P','A','#8acbab',4],['S','I','#9bbced',8]];
    ctx.save();ctx.lineWidth=1.2;ctx.font='600 11px system-ui';ctx.textAlign='center';ctx.textBaseline='middle';
    for(const [pos,neg,color,k] of directions) {
      const dx=m[k]*canvas.width/2/scale, dy=-m[k+1]*canvas.height/2/scale;
      for(const s of [-1,1]) {
        const len2=s*len;
        ctx.strokeStyle=color;ctx.fillStyle=color;
        ctx.globalAlpha=s<0?.72:1;
        ctx.setLineDash(s<0?[2,2]:[]);
        ctx.beginPath();ctx.moveTo(cx,cy);ctx.lineTo(cx+dx*len2,cy+dy*len2);ctx.stroke();
        const nearAxis=Math.hypot(dx,dy)<.22;
        const labelX=cx+dx*(len2+s*7)+(nearAxis ? s*6:0);
        const labelY=cy+dy*(len2+s*7)+(nearAxis ? -s*5:0);
        ctx.fillText(s>0?pos:neg,labelX,labelY);
      }
    }
    ctx.restore();
  }

  function render() {
    timer=0;
    const resized=fitCanvas(canvas), w=canvas.width,h=canvas.height;
    if(!data || w<=1 || h<=1) return;
    if(resized || !bitmap || bitmap.width!==w || bitmap.height!==h) {
      bitmap=ctx.createImageData(w,h);depth=new Float32Array(w*h);pick=new Int32Array(w*h);
    }
    if(settings.peekCT) {ctx.fillStyle='#081118';ctx.fillRect(0,0,w,h);return;}
    setCamera();
    if(settings.nearSide && !cutaway) cutaway=createCutaway(data);
    // Opaque RGBA background, packed according to the supported little-endian client format.
    new Uint32Array(bitmap.data.buffer).fill(0xff181108);
    depth.fill(Infinity);pick.fill(-1);
    const editor=data.editor, compare=settings.compare && !settings.predictionMode;
    const maskStyle=settings.predictionMode ? {...layers.mask,visible:true,opacity:Math.max(.55,layers.mask.opacity)} : layers.mask;
    let sectionRaster=null;
    if(settings.ctSection) {
      sectionRaster=drawCTSection(settings.ctSection,{project,pixels:bitmap.data,width:w,height:h,depth,pick,
        labels:displayedMask().labels,style:{...maskStyle,color:cssRgb(maskStyle.color)},window:settings.window,level:settings.level});
    }
    canvas.dataset.ctSection=settings.ctSection?'on':'off';
    canvas.dataset.sectionPixels=String(sectionRaster?.drawn || 0);
    if(settings.ctSection) {
      canvas.dataset.sectionLeg=String(settings.ctSection.leg ?? '');
      canvas.dataset.sectionArcMm=String(settings.ctSection.arcMm ?? '');
    }
    if(lastCandidates && lastCandidates!==editor.candidate) {
      lastCandidates=null;
      candidateIndices=[];
    }
    if(!settings.predictionMode && layers.candidates.visible && !compare && editor.candidate) {
      if(lastCandidates!==editor.candidate) {
        lastCandidates=editor.candidate;
        candidateIndices=[];
        for(let i=0;i<lastCandidates.length;i++) if(lastCandidates[i]>0) candidateIndices.push(i);
      }
      const palette=candidateColors(layers.candidates.color);
      scatter(candidateIndices,layers.candidates,i=>palette[(editor.candidate[i]-1)%palette.length],false);
    }
    if(!settings.predictionMode) scatter(compare ? draftDoubt : editor.doubtful,layers.uncertain,null,false);
    const active=settings.prediction?.indices || (compare ? draftActive : editor.active);
    const source=settings.prediction?'prediction':compare?'draft':'current';
    const revision=settings.prediction?.revision ?? (compare?0:(editor.revision ?? maskEpoch));
    const liveStroke=source==='current' && editor.transaction?.size>0;
    const activeCount=active.size ?? active.length;
    const depthPerPixel=2/((camera.far-camera.near)*scale);
    // This material radius is a display convention in mm. The original labels
    // remain available in the voxel view and are the sole source of geometry.
    const radiusMm=Math.max(.15,Math.min(.60,.53*Math.min(data.spacing[0],data.spacing[1])));
    let state='voxels',geometry=null,frontOffset=0;
    if(!activeCount) state='empty';
    else if(!maskStyle.visible || maskStyle.opacity<=0) state='hidden';
    else if(settings.render3d==='wire') {
      if(!liveStroke) geometry=wires.get(source+'-'+revision,active,data.size,data.spacing);
      state=geometry ? (geometry.error?'fallback':'wire') : 'building';
    }
    if(state==='wire') {
      drawTubes({geometry,width:w,height:h,projectIndex,scale,radiusMm,depthPerPixel,
        pixels:bitmap.data,depth,pick,style:{...maskStyle,color:cssRgb(maskStyle.color)},
        cutDepth:settings.nearSide?cutDepth:null});
      frontOffset=(Math.max(.69,radiusMm*scale)+.6)*depthPerPixel;
    } else {
      if(state!=='building' || liveStroke) wires.pause();
      scatter(active,maskStyle,null,true);
    }
    canvas.dataset.renderState=state;canvas.dataset.wireSource=source;canvas.dataset.wireRevision=String(revision);
    canvas.dataset.wireEdges=String(geometry?.edges?.length/2 || 0);canvas.dataset.wireVertices=String(geometry?.vertexIndices?.length || 0);
    if(geometry?.error) canvas.dataset.wireError=geometry.error;else delete canvas.dataset.wireError;
    if(!settings.predictionMode && !compare && layers.warnings.visible && editor.suspicious) {
      const flagged=[];
      for(const i of editor.active) if(editor.suspicious[i]) flagged.push(i);
      scatter(flagged,layers.warnings,null,true,frontOffset);
    }
    if(!settings.predictionMode && !compare && editor.traceIndices?.length) scatter(editor.traceIndices,layers.preview,null,true,frontOffset);
    if(settings.proposalIndices) scatter(settings.proposalIndices,{visible:true,color:'#ffcb63',opacity:1},null,false,frontOffset);
    ctx.putImageData(bitmap,0,0);
    if(layers.lines.visible) {
      ctx.save();ctx.strokeStyle=layers.lines.color;ctx.globalAlpha=layers.lines.opacity*.8;ctx.lineWidth=1.2;ctx.beginPath();
      for(const line of Object.values(data.lines)) {
        let prev=null;
        for(const point of line) {
          const q=projectVoxel(point);
          if(!prev) ctx.moveTo(q[0],q[1]);
          else if(!sectionRaster) ctx.lineTo(q[0],q[1]);
          else {
            const dx=q[0]-prev[0],dy=q[1]-prev[1],dz=q[2]-prev[2];
            const steps=Math.max(1,Math.min(2*(w+h),Math.ceil(Math.max(Math.abs(dx),Math.abs(dy)))));
            let connected=false;
            for(let j=0;j<=steps;j++) {
              const t=j/steps,x=prev[0]+dx*t,y=prev[1]+dy*t,z=prev[2]+dz*t;
              if(sectionRaster.occludes(x,y,z)) connected=false;
              else {if(connected) ctx.lineTo(x,y);else ctx.moveTo(x,y);connected=true;}
            }
          }
          prev=q.slice();
        }
      }
      ctx.stroke();ctx.restore();
    }
    if(layers.markers.visible) {
      const projected=data.markers.map(m=>({m,p:projectVoxel(markerPosition(m)).slice()}))
        .filter(({p})=>!sectionRaster?.occludes(...p));
      drawMarkerLabels(ctx,projected,layers.markers);
    }
    drawAxes();
  }

  function schedule(maskChanged=false) {
    if(maskChanged) maskEpoch++;
    if(!timer) timer=setTimeout(render,maskChanged?90:16);
  }
  function reset() {target.copy(homeTarget);yaw=-.26;pitch=.10;zoom=1;schedule();}
  function framePoint(point,field) {
    target.set(...point.map((v,i)=>v*data.spacing[i]));
    zoom=clamp(span/field,.025,16);
    schedule();
  }
  function fitPrediction(indices) {
    if(!data) return;
    const low=[Infinity,Infinity,Infinity],high=[-Infinity,-Infinity,-Infinity];
    for(const group of [data.editor.active,indices]) {
      for(const i of group || []) {
        const p=xyz(i);
        for(let k=0;k<3;k++) {low[k]=Math.min(low[k],p[k]);high[k]=Math.max(high[k],p[k]);}
      }
    }
    if(!Number.isFinite(low[0])) return;
    const center=low.map((v,k)=>(v+high[k])/(2*data.spacing[k]));
    const field=1.12*Math.max(10,high[2]-low[2],Math.hypot(high[0]-low[0],high[1]-low[1]));
    framePoint(center,field);
  }
  function pose() {return {target:target.toArray(),yaw,pitch,zoom};}
  function restorePose(saved) {
    target.fromArray(saved.target);
    yaw=saved.yaw;pitch=saved.pitch;zoom=saved.zoom;schedule();
  }
  canvas.style.touchAction='none';
  canvas.addEventListener('pointerdown',e=>{
    if(!data || e.button!==0 || drag) return;
    e.preventDefault();canvas.setPointerCapture(e.pointerId);
    drag={id:e.pointerId,x:e.clientX,y:e.clientY,moved:0};
    canvas.style.cursor='grabbing';
  });
  canvas.addEventListener('pointermove',e=>{
    if(drag?.id!==e.pointerId) return;
    const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
    yaw-=dx*.012;pitch=clamp(pitch+dy*.01,-1.5,1.5);
    drag.x=e.clientX;drag.y=e.clientY;drag.moved+=Math.hypot(dx,dy);schedule();
  });
  canvas.addEventListener('pointerup',e=>{
    if(drag?.id!==e.pointerId) return;
    if(drag.moved<4 && pick && !settings.peekCT) {
      if(settings.inspect3d && timer) {clearTimeout(timer);render();}
      const box=canvas.getBoundingClientRect(),cx=Math.round(e.clientX-box.left),cy=Math.round(e.clientY-box.top);
      let best=Infinity, selected=-1;
      for(let y=Math.max(0,cy-4);y<=Math.min(canvas.height-1,cy+4);y++) {
        for(let x=Math.max(0,cx-4);x<=Math.min(canvas.width-1,cx+4);x++) {
          const index=pick[y*canvas.width+x], d=(cx-x)**2+(cy-y)**2;
          if(index>=0 && d<best) {best=d;selected=index;}
        }
      }
      if(selected>=0) {
        const point=xyz(selected).map((v,i)=>Math.round(v/data.spacing[i]));
        if(!settings.inspect3d) onPick(point);
        else {
          const {source,labels}=displayedMask();
          if(labels[selected]===1) onPick(point,labels,source);
        }
      }
    }
    drag=null;canvas.style.cursor='grab';
    canvas.releasePointerCapture(e.pointerId);
  });
  canvas.addEventListener('lostpointercapture',()=>{drag=null;canvas.style.cursor='grab';});
  canvas.addEventListener('wheel',e=>{
    e.preventDefault();zoom=clamp(zoom*Math.exp(clamp(-e.deltaY/380,-.5,.5)),.025,16);schedule();
  },{passive:false});
  canvas.style.cursor='grab';
  return {load,reset,schedule,framePoint,pose,restorePose,fitPrediction,displayedMask,setCTSection,faceCTSection,centerCTSection};
}
