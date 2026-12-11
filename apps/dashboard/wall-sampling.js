// Dashboard's own copy of gt_annotation_app/static/wall-sampling.js (copied 2026-11-25). Changes are not synced between the two.
// Physical coordinates are crop-relative LPS mm, with the center of voxel
// (0,0,0) as the origin. Branch arc increases away from the bifurcation.
import {Centerlines,coordinates} from './analysis.js';

const clamp=(x,a,b)=>Math.min(b,Math.max(a,x));
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const sub=(a,b)=>a.map((v,k)=>v-b[k]);
const len=a=>Math.hypot(...a);
const mix=(a,b,t)=>a.map((v,k)=>v*(1-t)+b[k]*t);
const unit=a=>{const l=len(a);return l>1e-10?a.map(x=>x/l):[0,0,0];};
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const project=(u,n)=>unit(u.map((v,k)=>v-dot(u,n)*n[k]));
const quantile=(sorted,q)=>sorted[Math.round((sorted.length-1)*q)];
const wireAt=(mask,i)=>mask instanceof Set?mask.has(i):mask?.[i]===1;
const number=(value,fallback)=>Number.isFinite(value)?value:fallback;

function bracket(arcs,s) {
  let low=0,high=arcs.length-1;
  while (high-low>1) {
    const m=(low+high)>>1;
    if (arcs[m]<=s) low=m;
    else high=m;
  }
  return [low,high,clamp((s-arcs[low])/(arcs[high]-arcs[low]),0,1)];
}

function rotateFrame(previous,current,u) {
  const axis=cross(previous,current),s=len(axis),c=clamp(dot(previous,current),-1,1);
  if (s<1e-8) return project(u,current);
  const k=axis.map(v=>v/s),ku=cross(k,u),a=dot(k,u)*(1-c);
  return project(u.map((v,j)=>v*c+ku[j]*s+k[j]*a),current);
}

function branchFrames(points,spacing) {
  const locations=[],arcs=[];
  for (const xyz of points||[]) {
    const p=xyz.map((v,k)=>v*spacing[k]);
    const distance=locations.length?len(sub(p,locations.at(-1))):0;
    if (locations.length && distance<.0001) continue;
    arcs.push((arcs.at(-1)||0)+distance);locations.push(p);
  }
  if (arcs.length<2) return null;
  const lengthMm=arcs.at(-1);
  function position(s) {
    const [i,j,t]=bracket(arcs,clamp(s,0,lengthMm));
    return mix(locations[i],locations[j],t);
  }
  const frames=[];
  for (let i=0;i<arcs.length;i++) {
    let n=unit(sub(position(arcs[i]+2),position(arcs[i]-2)));
    if(len(n)<.5) n=unit(i ? sub(locations[i],locations[i-1]) : sub(locations[1],locations[0]));
    let u=i ? rotateFrame(frames[i-1].n,n,frames[i-1].u)
      : project(Math.abs(n[1])<.94?[0,1,0]:[1,0,0],n);
    if (len(u)<.5) u=project(Math.abs(n[0])<.94?[1,0,0]:[0,1,0],n);
    frames.push({center:locations[i],u,v:unit(cross(n,u)),n,arcMm:arcs[i]});
  }
  return {arcs,frames,lengthMm,wireRangeMm:null};
}

function orientation(vector) {
  const names=[['R','L'],['A','P'],['I','S']];
  return vector.map((v,k)=>({weight:Math.abs(v),letter:names[k][Number(v>=0)]}))
    .sort((a,b)=>b.weight-a.weight).filter(p=>p.weight>=.42).map(p=>p.letter).join('');
}

export class WallSampler {
  constructor({size,spacing,ct,lines={},markers=[],draft,threshold=450}) {
    this.size=size;this.spacing=spacing;this.ct=ct;this.threshold=number(threshold,450);
    [this.nx,this.ny,this.nz]=size;
    this.plane=this.nx*this.ny;
    const geometry=new Centerlines(lines,markers,spacing);
    this.branches={};
    for (const leg of ['trunk','left','right']) {
      const branch=branchFrames(lines[leg],spacing);
      if (!branch) continue;
      branch.cutoffMm=geometry.ends[leg]??null;
      this.branches[leg]=branch;
    }
    const samples={trunk:[],left:[],right:[]};
    const take=i=>{
      const xyz=coordinates(i,size), nearest=geometry.classify(xyz);
      const s=nearest.sample;
      if (!s || !this.branches[s.leg]) return;
      const r=Math.sqrt(nearest.d2),span=s.leg==='trunk'?[2.5,25]:[1.5,17];
      if (r>=span[0] && r<=span[1]) samples[s.leg].push([s.arc,r]);
    };
    if (draft instanceof Set) for(const i of draft)take(i);
    else if (draft) for(let i=0;i<draft.length;i++) if(draft[i]===1)take(i);
    for (const [leg,branch] of Object.entries(this.branches)) {
      const near=samples[leg].sort((a,b)=>a[0]-b[0]);
      if (near.length) branch.wireRangeMm=[quantile(near,.02)[0],quantile(near,.98)[0]];
      const anchors=[];
      const steps=Math.max(1,Math.ceil(branch.lengthMm/5));
      let first=0,last=0;
      for(let k=0;k<=steps;k++) {
        const s=branch.lengthMm*k/steps;
        while (first<near.length && near[first][0]<s-5) first++;
        while (last<near.length && near[last][0]<=s+5) last++;
        const radii=near.slice(first,last).map(pair=>pair[1]).sort((a,b)=>a-b);
        const estimate=radii.length>=4 ? {radius:quantile(radii,.5),source:'draft'} : this.ctRadius(leg,s);
        anchors.push({arc:s,...estimate});
      }
      branch.radiusAnchors=anchors;
    }
  }

  pointFromIndex(i) {return i<0?null:coordinates(i,this.size);}
  nearestPosition(voxel,onlyLeg=null) {
    const point=voxel.map((x,k)=>x*this.spacing[k]);
    let best=null;
    for(const [leg,b] of Object.entries(this.branches)){
      if(onlyLeg && leg!==onlyLeg)continue;
      for(let j=1;j<b.frames.length;j++){
        const a=b.frames[j-1],z=b.frames[j],delta=sub(z.center,a.center);
        const t=clamp(dot(sub(point,a.center),delta)/dot(delta,delta),0,1);
        const d=sub(point,mix(a.center,z.center,t)),distance2=dot(d,d);
        if(!best || distance2<best.distance2)best={leg,arcMm:a.arcMm+t*(z.arcMm-a.arcMm),distance2};
      }
    }
    return best;
  }
  frameAt(leg,arcMm) {
    const b=this.branches[leg];
    if (!b) throw Error('No usable centerline for '+leg+'.');
    const s=clamp(number(arcMm,0),0,b.lengthMm);
    const [i,j,t]=bracket(b.arcs,s),a=b.frames[i],c=b.frames[j];
    const n=unit(mix(a.n,c.n,t)),u=project(mix(a.u,c.u,t),n);
    return {center:mix(a.center,c.center,t),n,u,v:unit(cross(n,u)),arcMm:s};
  }
  radiusAt(leg,s) {
    const branch=this.branches[leg],a=branch.radiusAnchors;
    const pos=clamp(s/branch.lengthMm,0,1)*(a.length-1),i=Math.floor(pos),j=Math.min(i+1,a.length-1),t=pos-i;
    return {radius:a[i].radius*(1-t)+a[j].radius*t,source:a[t<.5?i:j].source};
  }
  // Return the source voxel containing this physical point, or -1 outside
  // the scan. Trilinear interpolation clamps only the half-voxel border.
  nativeIndex(x,y,z) {
    const a=Math.round(x),b=Math.round(y),c=Math.round(z);
    return a<0 || b<0 || c<0 || a>=this.nx || b>=this.ny || c>=this.nz ? -1 : a+b*this.nx+c*this.plane;
  }
  trilinear(x,y,z) {
    const nx=this.nx,ny=this.ny,nz=this.nz,a=this.ct,plane=this.plane;
    x=clamp(x,0,nx-1);y=clamp(y,0,ny-1);z=clamp(z,0,nz-1);
    const ix=Math.floor(x),iy=Math.floor(y),iz=Math.floor(z);
    const base=ix+nx*iy+plane*iz,dx=Number(ix<nx-1),dy=iy<ny-1?nx:0,dz=iz<nz-1?plane:0;
    const fx=x-ix,fy=y-iy,fz=z-iz;
    const low=(a[base]*(1-fx)+a[base+dx]*fx)*(1-fy)+(a[base+dy]*(1-fx)+a[base+dy+dx]*fx)*fy;
    const high=(a[base+dz]*(1-fx)+a[base+dz+dx]*fx)*(1-fy)+(a[base+dy+dz]*(1-fx)+a[base+dy+dz+dx]*fx)*fy;
    return low*(1-fz)+high*fz;
  }
  ctRadius(leg,arc) {
    const f=this.frameAt(leg,arc),trunk=leg==='trunk',min=trunk?4:2,max=trunk?24:16;
    const weighted=new Float32Array(max+1),edges=[];
    for(let i=0;i<24;i++) {
      const theta=2*Math.PI*i/24;
      const d=f.u.map((v,k)=>(v*Math.cos(theta)+f.v[k]*Math.sin(theta))/this.spacing[k]);
      const c=f.center.map((v,k)=>v/this.spacing[k]);
      const hu=[];
      for(let r=0;r<=max+2;r++) {
        const x=c[0]+r*d[0],y=c[1]+r*d[1],z=c[2]+r*d[2];
        hu.push(this.nativeIndex(x,y,z)<0?NaN:this.trilinear(x,y,z));
      }
      const inner=(hu[0]+hu[1]+hu[2])/3;
      let edge=null;
      for(let r=min;r<=max;r++) {
        const peak=hu[r]-Math.max(hu[r-2],hu[r+2]);
        if (hu[r]>this.threshold && peak>35) {
          const score=Math.min(2,peak/120);
          weighted[r]+=score;
          if (r>min) weighted[r-1]+=.4*score;
          if (r<max) weighted[r+1]+=.4*score;
        }
        const fall=Math.max(65,Math.abs(inner)*.22);
        if (edge===null && inner>100 && hu[r]<inner-fall && hu[r+1]<inner-fall) edge=r-.5;
      }
      if(edge!==null)edges.push(edge);
    }
    let best=min;
    for(let r=min+1;r<=max;r++) if(weighted[r]>weighted[best])best=r;
    if(weighted[best]>=3) return {radius:best,source:'CT ridge'};
    if(edges.length>=6) return {radius:quantile(edges.sort((a,b)=>a-b),.5),source:'CT lumen edge'};
    return {radius:trunk?12:6,source:'branch fallback'};
  }

  unroll(leg,{startMm=0,lengthMm=50,arcStepMm=.8,bins=360,radiusMm=null,radiusOffsetMm=0,bandMm=6,mask=null,
      interpolation='linear',includeLabels=true}={}) {
    const branch=this.branches[leg];
    if (!branch) throw Error('No usable centerline for '+leg+'.');
    const start=clamp(number(startMm,0),0,branch.lengthMm);
    const end=clamp(start+Math.max(0,number(lengthMm,50)),start,branch.lengthMm);
    const width=clamp(Math.round(number(bins,360)),8,720),height=1+Math.ceil((end-start)/clamp(number(arcStepMm,.8),.2,4));
    const count=width*height,hu=new Int16Array(count).fill(-1024),valid=new Uint8Array(count);
    const source=new Int32Array(count).fill(-1),peakRadiusMm=new Float64Array(count).fill(NaN);
    const labels=includeLabels?new Uint8Array(count):null;
    const maskSource=includeLabels?new Int32Array(count).fill(-1):null;
    const maskRadiusMm=includeLabels?new Float64Array(count).fill(NaN):null;
    const arcMm=new Float64Array(height),radiiMm=new Float64Array(height),radiusSources=[],frames=[];
    const cos=new Float64Array(width),sin=new Float64Array(width);
    for(let col=0;col<width;col++){const angle=2*Math.PI*col/width;cos[col]=Math.cos(angle);sin[col]=Math.sin(angle);}
    const radialStep=Math.min(.4,Math.min(...this.spacing)/2);
    const band=clamp(number(bandMm,6),0,40),offset=number(radiusOffsetMm,0);
    for(let row=0;row<height;row++) {
      const s=start+(end-start)*row/Math.max(1,height-1),f=this.frameAt(leg,s);
      const estimate=Number.isFinite(radiusMm) ? {radius:radiusMm,source:'manual'} : this.radiusAt(leg,s);
      const r=clamp(estimate.radius+offset,0,45);
      arcMm[row]=s;radiiMm[row]=r;radiusSources.push(estimate.source);frames.push(f);
      const lo=Math.max(0,r-band/2),hi=r+band/2,steps=Math.ceil((hi-lo)/radialStep);
      const c=f.center.map((v,k)=>v/this.spacing[k]);
      for(let col=0;col<width;col++) {
        const out=row*width+col;
        const dx=(f.u[0]*cos[col]+f.v[0]*sin[col])/this.spacing[0];
        const dy=(f.u[1]*cos[col]+f.v[1]*sin[col])/this.spacing[1];
        const dz=(f.u[2]*cos[col]+f.v[2]*sin[col])/this.spacing[2];
        let best=-Infinity,bestLabel=-Infinity;
        for(let j=0;j<=steps;j++) {
          const radius=lo+(hi-lo)*j/Math.max(1,steps);
          const x=c[0]+radius*dx,y=c[1]+radius*dy,z=c[2]+radius*dz;
          const idx=this.nativeIndex(x,y,z);
          if(idx<0)continue;
          const intensity=interpolation==='nearest' ? this.ct[idx] : this.trilinear(x,y,z);
          if(intensity>best || (intensity===best && Math.abs(radius-r)<Math.abs(peakRadiusMm[out]-r))) {
            best=intensity;source[out]=idx;peakRadiusMm[out]=radius;
          }
          if(includeLabels && wireAt(mask,idx) && (intensity>bestLabel || (intensity===bestLabel && Math.abs(radius-r)<Math.abs(maskRadiusMm[out]-r)))) {
            bestLabel=intensity;maskSource[out]=idx;maskRadiusMm[out]=radius;
          }
        }
        if(source[out]>=0){valid[out]=1;hu[out]=Math.round(best);}
        if(maskSource?.[out]>=0) labels[out]=1;
      }
    }
    return {leg,width,height,hu,labels,valid,source,maskSource,peakRadiusMm,maskRadiusMm,arcMm,radiiMm,radiusSources,frames,
      startMm:start,endMm:end,bandMm:band,interpolation};
  }
  unrollPoint(map,row,col,{maskHit=false}={}) {
    row=Math.round(row);col=Math.round(col);
    if(row<0 || row>=map.height || col<0 || col>=map.width)return null;
    const i=row*map.width+col,src=(maskHit?map.maskSource:map.source)[i];
    if(src<0)return null;
    const radians=2*Math.PI*col/map.width,radius=(maskHit?map.maskRadiusMm:map.peakRadiusMm)[i],f=map.frames[row];
    const xyz=f.center.map((v,k)=>v/this.spacing[k]+radius*((f.u[k]*Math.cos(radians)+f.v[k]*Math.sin(radians))/this.spacing[k]));
    const voxel=this.pointFromIndex(src),mm=xyz.map((v,k)=>v*this.spacing[k]);
    return {source:src,voxel,xyz,mm,arcMm:map.arcMm[row],angleDeg:360*col/map.width,radiusMm:radius,
      hu:map.hu[i],sampleHU:map.interpolation==='nearest'?this.ct[src]:this.trilinear(...xyz),nativeHU:this.ct[src]};
  }

  section(leg,arcMm,{mask=null,pixelMm=.5,sideMm=60,angleDeg=0,axialOrientation=false}={}) {
    const frame=this.frameAt(leg,arcMm),{center}=frame;
    let n=frame.n;
    const pixel=clamp(number(pixelMm,.5),.1,3),side=clamp(number(sideMm,60),5,120);
    const width=2*Math.ceil(side/(2*pixel))+1,height=width,mid=(width-1)/2;
    let angle=number(angleDeg,0)*Math.PI/180;
    if(axialOrientation){
      // Start with patient left to screen right, then transport that orientation
      // through bends to avoid flips at horizontal portions of a leg.
      const first=this.branches[leg].frames[0];
      angle+=Math.atan2(first.v[0],first.u[0]);
      if(leg!=='trunk')n=n.map(x=>-x);
    }
    const u=frame.u.map((v,k)=>v*Math.cos(angle)+frame.v[k]*Math.sin(angle)),v=unit(cross(n,u));
    const source=new Int32Array(width*height).fill(-1),labels=new Uint8Array(source.length),hu=new Int16Array(source.length).fill(-1024);
    const c=center.map((x,k)=>x/this.spacing[k]),du=u.map((x,k)=>x*pixel/this.spacing[k]),dv=v.map((x,k)=>x*pixel/this.spacing[k]);
    for(let j=0;j<height;j++) for(let i=0;i<width;i++) {
      const col=i-mid,row=j-mid,k=i+j*width;
      const x=c[0]+col*du[0]+row*dv[0],y=c[1]+col*du[1]+row*dv[1],z=c[2]+col*du[2]+row*dv[2];
      const native=this.nativeIndex(x,y,z);
      if(native<0)continue;
      source[k]=native;hu[k]=Math.round(this.trilinear(x,y,z));labels[k]=Number(wireAt(mask,native));
    }
    return {leg,width,height,center,u,v,n,pixelMm:pixel,source,labels,ct:hu,hu,arcMm:frame.arcMm,
      edgeLetters:{left:orientation(u.map(x=>-x)),right:orientation(u),top:orientation(v.map(x=>-x)),bottom:orientation(v)}};
  }
}
