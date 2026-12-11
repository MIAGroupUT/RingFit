// Hand-marked crown apices (ground truth). The server places them in viewer millimetres and measures each one
// against the registered mesh on screen: d = distance (mm), q = nearest mesh point.
export const GT_COLORS={near:'#2ecc40',close:'#ffb000',missed:'#ff2020',plain:'#ffe600'};
// `limit` is the largest offset (mm) that still counts: green up to half of it, orange up to the limit, red beyond.
export const gtColor=(d,limit)=>d<=limit/2?GT_COLORS.near:d<=limit?GT_COLORS.close:GT_COLORS.missed;
const DEFAULT_LIMIT=1,LIMIT_CHOICES=[0.5,1,2],LIMIT_RANGE=[0.1,5];
// one decimal, or two where one would round a distance onto the other side of a colour boundary
export const gtText=(d,limit)=>{
  const short=d.toFixed(1),same=edge=>(Number(short)<=edge)===(d<=edge);
  return same(limit)&&same(limit/2)?short:d.toFixed(2);
};
const DEFAULT_OBSERVER='observer2';
const SHAPES=['circle','diamond','square'];
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];

// Points of a planar CT section lying within `depth` mm of the plane, in that image's pixel coordinates.
export function sectionPoints(points,section,depth){
  const {center,n,u,v,width,height}=section,dx=section.dx??section.pixelMm,dy=section.dy??section.pixelMm,out=[];
  for(const point of points){
    const rel=point.p.map((x,k)=>x-center[k]),off=Math.abs(dot(rel,n));
    if(off>depth)continue;
    const x=width/2+dot(rel,u)/dx,y=height/2+dot(rel,v)/dy;
    if(x>=0&&x<=width&&y>=0&&y<=height)out.push({...point,x,y,off});
  }
  return out;
}

// Native axial slice k of the 3D + CT panel.
export function axialPoints(points,spacing,k,depth){
  return points.map(point=>({...point,x:point.p[0]/spacing[0]+.5,y:point.p[1]/spacing[1]+.5,off:Math.abs(point.p[2]-k*spacing[2])}))
    .filter(point=>point.off<=depth);
}

// Unrolled wall: each point goes to the row whose cross-section plane passes through it, on its nearest branch.
// Column = angle in that plane, the same convention as MeshSections.wall. `flip` matches the displayed row order.
export function wallPoints(points,map,nearest,flip){
  const out=[],step=(map.endMm-map.startMm)/Math.max(1,map.height-1);
  for(const point of points){
    const near=nearest(point);
    if(!near||near.leg!==map.leg||near.arcMm<map.startMm-step||near.arcMm>map.endMm+step)continue;
    let best=null;
    for(let row=0;row<map.height;row++){
      if(Math.abs(map.arcMm[row]-near.arcMm)>8)continue;
      const frame=map.frames[row],rel=point.p.map((x,k)=>x-frame.center[k]),off=Math.abs(dot(rel,frame.n));
      if(!best||off<best.off)best={off,row,a:dot(rel,frame.u),b:dot(rel,frame.v)};
    }
    if(!best||best.off>Math.max(1,step))continue;
    const column=(Math.atan2(best.b,best.a)*map.width/(2*Math.PI)+map.width)%map.width;
    out.push({...point,x:column+.5,y:(flip?map.height-1-best.row:best.row)+.5,off:0});
  }
  return out;
}

// Markers keep a constant size on screen even where the image is stretched differently in x and y.
export function drawPoints(canvas,image,points,{plain=false,keepTransform=false,labels=false}={}){
  const ctx=canvas.getContext('2d');
  const shownW=canvas.clientWidth||canvas.width,shownH=canvas.clientHeight||canvas.height;
  const fit=getComputedStyle(canvas).objectFit==='contain'?Math.min(shownW/canvas.width,shownH/canvas.height):null;
  const rx=5*image.width/(fit?canvas.width*fit:shownW),ry=5*image.height/(fit?canvas.height*fit:shownH);
  ctx.save();
  if(!keepTransform)ctx.setTransform(canvas.width/image.width,0,0,canvas.height/image.height,0,0);
  for(const point of points){
    ctx.beginPath();
    if(point.shape==='circle')ctx.ellipse(point.x,point.y,rx,ry,0,0,2*Math.PI);
    else{
      const turn=point.shape==='diamond'?[[0,-1.35],[1.35,0],[0,1.35],[-1.35,0]]:[[-1,-1],[1,-1],[1,1],[-1,1]];
      turn.forEach(([a,b],i)=>ctx[i?'lineTo':'moveTo'](point.x+a*rx,point.y+b*ry));ctx.closePath();
    }
    ctx.fillStyle=plain?GT_COLORS.plain:point.color;ctx.fill();
    ctx.save();ctx.setTransform(1,0,0,1,0,0);ctx.lineWidth=Math.max(1,canvas.width/shownW*1.2);ctx.strokeStyle='#000';ctx.stroke();ctx.restore();
  }
  if(labels&&!plain){
    // text is laid out in screen pixels, so it is not squashed by the image's own aspect ratio
    const place=ctx.getTransform(),kx=fit?1/fit:canvas.width/shownW,ky=fit?1/fit:canvas.height/shownH;
    for(const point of points){
      const at=place.transformPoint(new DOMPoint(point.x,point.y)),text=point.text;
      ctx.save();ctx.setTransform(kx,0,0,ky,at.x,at.y);
      ctx.font='bold 11px sans-serif';ctx.textBaseline='middle';
      const wide=ctx.measureText(text).width,left=at.x+(wide+9)*kx>canvas.width;
      ctx.lineJoin='round';ctx.lineWidth=3;ctx.strokeStyle='#000';ctx.strokeText(text,left?-7-wide:7,-6);
      ctx.fillStyle='#fff';ctx.fillText(text,left?-7-wide:7,-6);ctx.restore();
    }
  }
  ctx.restore();
}

// Toggle button, observer choice and the score line. The settings are remembered while switching between cases.
export function createGroundTruth(raw,changed){
  const $=id=>document.getElementById(id);
  const count=name=>raw.filter(point=>point.observer===name).length;
  const observers=[...new Set(raw.map(point=>point.observer))].sort((a,b)=>(b===DEFAULT_OBSERVER)-(a===DEFAULT_OBSERVER)||count(b)-count(a));  // first = default, circle
  const all=raw.map(point=>({...point,shape:SHAPES[observers.indexOf(point.observer)%SHAPES.length]}));
  const read=key=>{try{return localStorage.getItem('gt-'+key)}catch{return null}};
  const write=(key,value)=>{try{localStorage.setItem('gt-'+key,value)}catch{}};
  let on=all.length>0&&read('on')!=='0',selected=[];
  const clampLimit=value=>Math.min(LIMIT_RANGE[1],Math.max(LIMIT_RANGE[0],Math.round(value*100)/100));
  let limit=Number(read('limit'))>0?clampLimit(Number(read('limit'))):DEFAULT_LIMIT;
  const paint=()=>{for(const point of all){point.color=gtColor(point.d,limit);point.text=gtText(point.d,limit)}};
  paint();
  const printed=$('gt-labels');
  printed.checked=read('labels')!=='0';
  const button=$('gt-toggle'),choice=$('gt-observer'),depth=$('gt-depth'),bar=$('gt-bar');
  for(const name of observers)choice.add(new Option(name,name));
  if(observers.length>1)choice.add(new Option('Both observers','*'));
  const saved=read('observer-choice');
  if([...choice.options].some(o=>o.value===saved))choice.value=saved;
  if(Number(read('depth'))>0)depth.value=read('depth');
  // the few numbers the panel shows, all distances in mm from a clicked point to the nearest part of the mesh
  const stats=name=>{
    const sorted=all.filter(point=>point.observer===name).map(point=>point.d).sort((a,b)=>a-b),n=sorted.length,mid=n>>1;
    const near=sorted.filter(x=>x<=limit/2).length,found=sorted.filter(x=>x<=limit).length;
    return {name,n,near,close:found-near,far:n-found,found,percent:Math.round(100*found/n),
      typical:n%2?sorted[mid]:(sorted[mid-1]+sorted[mid])/2,worst:sorted[n-1]};
  };
  const shownObservers=()=>choice.value==='*'?observers:[choice.value];
  const summary=()=>shownObservers().map(stats).map(r=>r.name+': '+r.found+' of '+r.n+' points within '+limit+' mm ('+r.percent+
    '%), typical distance '+r.typical.toFixed(2)+' mm, largest '+r.worst.toFixed(2)+' mm').join('   |   ');
  const el=(tag,cls,text)=>{const node=document.createElement(tag);if(cls)node.className=cls;if(text!=null)node.textContent=text;return node};
  // one block per observer: three large numbers, then a bar that splits the points into the three colours
  function card(r){
    const block=el('div','gt-card');
    block.append(el('div','gt-who',r.name+'’s '+r.n+' crown points → our mesh'));
    const numbers=el('div','gt-numbers');
    const number=(value,title,help)=>{
      const box=el('div','gt-number');box.title=help;box.append(el('b',null,value),el('span',null,title));numbers.append(box);
    };
    number(r.percent+'%',r.found+' of '+r.n+' within '+limit+' mm','Share of the clicked points with the mesh at most '+limit+' mm away. Higher is better.');
    number(r.typical.toFixed(2)+' mm','typical distance','Median: half of the points are closer than this, half are farther. Lower is better.');
    number(r.worst.toFixed(2)+' mm','largest distance','The clicked point that is farthest from the mesh. Lower is better.');
    const bar=el('div','gt-split'),key=el('div','gt-key');
    const half=Math.round(limit*500)/1000;
    for(const [count,color,title] of [[r.near,GT_COLORS.near,'up to '+half+' mm'],[r.close,GT_COLORS.close,half+'–'+limit+' mm'],[r.far,GT_COLORS.missed,'over '+limit+' mm']]){
      const part=el('i');part.style.background=color;part.style.flexGrow=count;if(count)bar.append(part);
      const item=el('span'),swatch=el('i');swatch.style.background=color;item.append(swatch,el('b',null,String(count)),' '+title);key.append(item);
    }
    block.append(numbers,bar,key);
    return block;
  }
  function setLimit(value){
    if(!(value>0))return update();                // empty or invalid input: show the current value again
    limit=clampLimit(value);write('limit',String(limit));paint();update();changed();
  }
  function limitControl(){
    const row=el('div','gt-limit');
    row.append(el('b',null,'Count a point as matched within'));
    for(const value of LIMIT_CHOICES){
      const choose=el('button',null,value+' mm');choose.type='button';choose.dataset.limit=value;
      choose.setAttribute('aria-pressed',String(value===limit));choose.onclick=()=>setLimit(value);row.append(choose);
    }
    const input=el('input');input.type='number';input.id='gt-limit';input.min=LIMIT_RANGE[0];input.max=LIMIT_RANGE[1];input.step=0.1;input.value=limit;
    input.setAttribute('aria-label','Largest offset in millimetres that counts as matched');input.onchange=()=>setLimit(Number(input.value));
    const custom=el('label',null,'or type ');custom.append(input,' mm');row.append(custom);
    return row;
  }
  function update(){
    selected=on?all.filter(point=>choice.value==='*'||point.observer===choice.value):[];
    button.setAttribute('aria-pressed',String(on));button.textContent='Crown GT: '+(on?'on':'off');
    $('gt-tools').hidden=bar.hidden=!on;
    if(!on)return;
    const cards=el('div','gt-cards');
    cards.append(...shownObservers().map(name=>card(stats(name))));
    const shape=choice.value==='*'?' '+observers.map((name,i)=>name+' = '+SHAPES[i%SHAPES.length]).join(', ')+'.':'';
    bar.replaceChildren(limitControl(),cards,el('div','gt-note','Distance = how far a clicked point is from the nearest wire of our mesh (lower is better). '+
      'In image pairs: left = clicked points (yellow), right = coloured by distance.'+shape));
  }
  if(all.length){
    button.hidden=false;
    button.onclick=()=>{on=!on;write('on',on?'1':'0');update();changed()};
    choice.onchange=()=>{write('observer-choice',choice.value);update();changed()};
    printed.onchange=()=>{write('labels',printed.checked?'1':'0');changed()};
    depth.onchange=()=>{write('depth',depth.value);changed()};
    document.addEventListener('keydown',event=>{
      if(event.code==='KeyG'&&!event.ctrlKey&&!event.metaKey&&!event.altKey&&!event.target.matches('select,input:not([type=range]),textarea'))button.click();
    });
    update();
  }
  return {points:()=>selected,labels:()=>printed.checked,
    preferred:()=>all.filter(point=>choice.value==='*'||point.observer===choice.value),summary,depth:()=>Math.min(10,Math.max(.25,Number(depth.value)||1.5)),
    key:()=>[on,choice.value,depth.value,printed.checked,limit].join(':')};
}
