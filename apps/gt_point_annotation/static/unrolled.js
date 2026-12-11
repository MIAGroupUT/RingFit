import {WallSampler} from '/static/wall-sampling.js';

const clamp = (x, low, high) => Math.max(low,Math.min(high,x));
const dot = (a,b) => a.reduce((sum,x,i) => sum+x*b[i],0);
const wrap = value => value-Math.floor(value);
const MIN_ZOOM = 0.5, MAX_ZOOM = 8;

export function createUnrolled({onClick}) {
  const $ = id => document.getElementById(id);
  const pane=$('unrolled-pane'), canvas=$('unrolled-image'), branch=$('unrolled-branch');
  const arc=$('unrolled-arc'), extent=$('unrolled-extent'), radius=$('unrolled-radius');
  const ctx=canvas.getContext('2d',{alpha:false});
  const raster=document.createElement('canvas'), raw=raster.getContext('2d');
  let data, sampler, map, offset=0, circumference=0, marks=[], projected=[];
  let centerU=.5, centerV=.5, zoom=1, frame=0, drag=null, window=2000, level=500;

  function close() {
    pane.hidden=true;
    $('grid').hidden=false;
    document.querySelector('.viewport-layout').hidden=false;
    pane.closest('.workspace').classList.remove('unrolled');
    $('unroll-open').textContent='Unrolled CT';
    $('unroll-open').setAttribute('aria-pressed',false);
  }

  function load(next) {
    close();
    data=next;
    sampler=map=null;
    marks=projected=[];
    centerV=.5;
    reset();
  }

  function open(position, preferred) {
    sampler ??= new WallSampler(data);
    for (const option of branch.options) option.disabled=!sampler.branches[option.value];
    pane.hidden=false;
    $('grid').hidden=true;
    document.querySelector('.viewport-layout').hidden=true;
    pane.closest('.workspace').classList.add('unrolled');
    $('unroll-open').textContent='Linked CT';
    $('unroll-open').setAttribute('aria-pressed',true);
    focus(position,preferred);
  }

  function focus(position, preferred, centerLandmark=false) {
    if (pane.hidden) return;
    const nearest=sampler.nearestPosition(position,preferred);
    if (!nearest) return;
    branch.value=nearest.leg;
    if (map?.leg!==nearest.leg) sample();
    centerV=alongImage(nearest.arcMm);
    if (centerLandmark) {
      const point=projectPoint(position,nearest);
      if (point) centerU=point.u;
    }
    schedule();
  }

  function sample() {
    if (pane.hidden) return;
    const length=sampler.branches[branch.value].lengthMm;
    offset=clamp(Number(radius.value)||0,-10,10);
    // Keep the whole branch sampled so scrolling only moves the viewport.
    map=sampler.unroll(branch.value,{lengthMm:length,bins:360,arcStepMm:.65,
      bandMm:9,radiusOffsetMm:offset,interpolation:'nearest',includeLabels:false});
    const average=map.radiiMm.reduce((sum,value)=>sum+value,0)/map.height;
    circumference=2*Math.PI*average;
    projectMarks();
    drawCT();
  }

  function drawCT() {
    if (!map || pane.hidden) return;
    raster.width=map.width; raster.height=map.height;
    const image=raw.createImageData(map.width,map.height), threshold=level-window/2;
    for (let y=0; y<map.height; y++) {
      for (let x=0; x<map.width; x++) {
        const source=x+(map.height-1-y)*map.width, i=4*(x+y*map.width);
        const grey=map.valid[source]?clamp((map.hu[source]-threshold)*255/window,0,255):0;
        image.data[i]=image.data[i+1]=image.data[i+2]=grey;
        image.data[i+3]=255;
      }
    }
    raw.putImageData(image,0,0);
    schedule();
  }

  const branchLength = () => map.endMm-map.startMm;
  const alongImage = arcMm => (map.endMm-arcMm)/branchLength();

  function projectPoint(xyz, place=sampler.nearestPosition(xyz,map.leg)) {
    if (place.arcMm<map.startMm || place.arcMm>map.endMm) return null;
    const frame=sampler.frameAt(map.leg,place.arcMm);
    const delta=xyz.map((value,k)=>value*data.spacing[k]-frame.center[k]);
    const u=dot(delta,frame.u), v=dot(delta,frame.v);
    const expectedRadius=sampler.radiusAt(map.leg,place.arcMm).radius+offset;
    if (Math.abs(Math.hypot(u,v)-expectedRadius)>map.bandMm/2+4) return null;
    return {u:wrap(Math.atan2(v,u)/(2*Math.PI)),v:alongImage(place.arcMm)};
  }

  function projectMarks() {
    projected=[];
    if (!map) return;
    for (const point of marks) {
      const uv=projectPoint(point.xyz);
      if (uv) projected.push({...point,...uv});
    }
  }

  function geometry(box=canvas.getBoundingClientRect()) {
    const {width,height}=box;
    if (!map || pane.hidden || width<=24 || height<=28) return null;
    const length=branchLength();
    const span=extent.value==='full'?length:Math.min(Number(extent.value),length);
    const aspect=clamp(circumference/span,.3,5);
    const fitW=Math.min(width-24,(height-28)*aspect), fitH=fitW/aspect;
    const w=fitW*zoom, h=fitH*zoom*length/span;
    const visibleW=Math.min(width-24,w), visibleH=Math.min(fitH,h);
    const halfV=visibleH/(2*h);
    centerV=clamp(centerV,halfV,1-halfV);
    return {box,w,h,left:width/2-w*centerU,top:height/2-h*centerV,
      x:(width-visibleW)/2,y:(height-visibleH)/2,visibleW,visibleH};
  }

  function drawMark(point,x,y) {
    ctx.strokeStyle=point.muted?'#9ab5e4':'#7cf7ca';
    ctx.lineWidth=point.selected?2.5:1.7;
    ctx.beginPath();ctx.arc(x,y,point.selected?8:5,0,2*Math.PI);ctx.stroke();
    if (point.label) {
      ctx.font='600 12px system-ui';
      ctx.fillStyle='#081217';
      ctx.fillRect(x+9,y-11,ctx.measureText(point.label).width+6,15);
      ctx.fillStyle=ctx.strokeStyle;
      ctx.fillText(point.label,x+12,y);
    }
  }

  function render() {
    frame=0;
    const g=geometry();
    if (!g) return;
    updateSection(g);
    const width=Math.round(g.box.width), height=Math.round(g.box.height);
    if (canvas.width!==width || canvas.height!==height) {
      canvas.width=width;canvas.height=height;
    }
    ctx.fillStyle='#080e13';ctx.fillRect(0,0,width,height);
    ctx.imageSmoothingEnabled=false;
    ctx.save();
    ctx.beginPath();ctx.rect(g.x,g.y,g.visibleW,g.visibleH);ctx.clip();
    // Adjacent turns share an edge, and picking uses the same wrapped coordinate.
    const firstTile=Math.floor((g.x-g.left)/g.w);
    for (let tile=firstTile; g.left+tile*g.w<g.x+g.visibleW; tile++) {
      const left=g.left+tile*g.w;
      ctx.drawImage(raster,left,g.top,g.w,g.h);
    }
    for (const point of projected) {
      const base=g.left+point.u*g.w;
      const firstCopy=Math.ceil((g.x-8-base)/g.w);
      for (let x=base+firstCopy*g.w; x<=g.x+g.visibleW+8; x+=g.w) {
        drawMark(point,x,g.top+point.v*g.h);
      }
    }
    ctx.restore();
  }

  function updateSection(g) {
    const halfSpan=branchLength()*g.visibleH/(2*g.h);
    const center=map.endMm-centerV*branchLength();
    const range=(center+halfSpan).toFixed(0)+'–'+(center-halfSpan).toFixed(0)+' mm from bifurcation';
    const output=$('unrolled-range');
    if (output.textContent!==range) output.textContent=range;
    const min=(map.startMm+halfSpan).toFixed(3), max=(map.endMm-halfSpan).toFixed(3);
    if (arc.min!==min) arc.min=min;
    if (arc.max!==max) arc.max=max;
    arc.disabled=min===max;
    arc.value=center;
  }

  function schedule() {
    if (!pane.hidden && !frame) frame=requestAnimationFrame(render);
  }

  function pick(event) {
    const g=geometry();
    if (!g) return;
    const x=event.clientX-g.box.left, y=event.clientY-g.box.top;
    if (x<g.x || x>=g.x+g.visibleW || y<g.y || y>=g.y+g.visibleH) return;
    const u=wrap((x-g.left)/g.w), v=clamp((y-g.top)/g.h,0,1);
    const row=map.height-1-Math.min(map.height-1,Math.floor(v*map.height));
    const hit=sampler.unrollPoint(map,row,Math.min(map.width-1,Math.floor(u*map.width)));
    if (hit) onClick(hit.voxel,hit.source);
  }

  function pan(dx,dy) {
    const g=geometry();
    if (!g) return;
    centerU=wrap(centerU-dx/g.w);
    centerV-=dy/g.h;
    schedule();
  }

  function updateZoom() {
    $('unrolled-zoom-value').value=Math.round(zoom*100)+'%';
    $('unrolled-zoom-out').disabled=zoom<=MIN_ZOOM;
    $('unrolled-zoom-in').disabled=zoom>=MAX_ZOOM;
  }

  function magnify(factor,event) {
    const g=geometry();
    if (!g) return;
    const next=clamp(zoom*factor,MIN_ZOOM,MAX_ZOOM);
    if (next===zoom) return;
    if (event) {
      const x=event.clientX-g.box.left-g.box.width/2;
      const y=event.clientY-g.box.top-g.box.height/2;
      const change=1-zoom/next;
      centerU=wrap(centerU+change*x/g.w);
      centerV+=change*y/g.h;
    }
    zoom=next;
    updateZoom();
    schedule();
  }

  function reset() {
    centerU=.5;
    zoom=1;
    updateZoom();
    schedule();
  }

  canvas.onpointerdown=event => {
    if (event.button!==0 || drag || !geometry()) return;
    canvas.setPointerCapture(event.pointerId);
    drag={id:event.pointerId,x:event.clientX,y:event.clientY,moved:false};
  };
  function move(event) {
    if (drag?.id!==event.pointerId) return;
    const dx=event.clientX-drag.x, dy=event.clientY-drag.y;
    if (!drag.moved && Math.hypot(dx,dy)<5) return;
    drag.moved=true;
    canvas.classList.add('dragging');
    pan(dx,dy);
    drag.x=event.clientX;drag.y=event.clientY;
  }
  function clearDrag(event) {
    if (drag?.id!==event.pointerId) return;
    drag=null;
    canvas.classList.remove('dragging');
  }
  canvas.onpointermove=move;
  canvas.onpointerup=event => {
    if (drag?.id!==event.pointerId) return;
    move(event);
    const click=!drag.moved;
    clearDrag(event);
    if (click) pick(event);
  };
  canvas.onpointercancel=canvas.onlostpointercapture=clearDrag;
  canvas.addEventListener('wheel',event => {
    if (!map) return;
    event.preventDefault();
    const unit=event.deltaMode===1?16:event.deltaMode===2?canvas.clientHeight:1;
    if (event.ctrlKey || event.metaKey) {
      magnify(Math.exp(clamp(-event.deltaY*unit/320,-.55,.55)),event);
    } else if (event.shiftKey) {
      pan(-(event.deltaX || event.deltaY)*unit,0);
    } else {
      pan(-event.deltaX*unit,-event.deltaY*unit);
    }
  },{passive:false});
  $('unrolled-zoom-in').onclick=() => magnify(1.25);
  $('unrolled-zoom-out').onclick=() => magnify(1/1.25);
  branch.onchange=() => {
    centerV=.5;
    sample();
  };
  extent.onchange=schedule;
  arc.oninput=() => {centerV=alongImage(Number(arc.value));schedule();};
  radius.onchange=sample;
  new ResizeObserver(schedule).observe(canvas);

  return {load,open,close,focus,reset,
    setMarks(points) {marks=points;projectMarks();schedule();},
    setWindow(width,center) {window=width;level=center;drawCT();},
    get visible() {return !pane.hidden;}
  };
}
