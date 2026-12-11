// Keep one geometry job running and at most one replacement queued. The keyed
// snapshots are independent of the editor's mutable Set and the camera.
export function createWireCache(onReady) {
  const cache=new Map();
  let worker=null,running=null,wanted=null,sequence=0;
  function dispatch() {
    if(running || !wanted || cache.has(wanted.key)) return;
    const job=wanted;
    running={key:job.key,id:++sequence};
    try {
      if(!worker) {
        const current=new Worker(new URL('./wire-worker.js',import.meta.url),{type:'module'});
        worker=current;
        current.onmessage=({data})=>{if(worker===current && data.id===running?.id) finish(data);};
        current.onerror=event=>{
          event.preventDefault();
          if(worker!==current) return;
          const message=event.message || 'Wire worker failed';
          current.terminate();worker=null;
          finish({error:message});
        };
      }
      const {indices,size,spacing}=job;
      worker.postMessage({id:running.id,indices,size,spacing},[indices.buffer]);
    } catch(error) {finish({error:String(error)});}
  }
  function finish(result) {
    if(!running) return;
    const key=running.key;
    running=null;
    if(wanted?.key===key) {
      cache.set(key,result);
      // Three confidence levels, draft and recent editable masks fit together.
      if(cache.size>7) cache.delete(cache.keys().next().value);
      onReady();
    }
    dispatch();
  }
  function get(key,indices,size,spacing) {
    if(cache.has(key)) {wanted=null;return cache.get(key);}
    if(wanted?.key!==key) wanted={key,size,spacing,indices:Uint32Array.from(indices)};
    dispatch();
    return null;
  }
  function reset() {
    if(worker) worker.terminate();
    worker=null;running=null;wanted=null;cache.clear();
  }
  return {get,reset,pause(){wanted=null;}};
}

// Orthographic ray intersections with round-ended 3D cylinders. The depth and
// nearest source voxel are stored per pixel, including at bends and crossings.
export function createTubeRenderer() {
  let basePixels,projected=new Float32Array(0),signed=new Float32Array(0);
  return function drawTubes({geometry,projectIndex,width,height,scale,radiusMm,depthPerPixel,
                              pixels,depth,pick,style,cutDepth}) {
    const {vertexIndices,edges,isolated}=geometry;
    const count=vertexIndices.length;
    if(!count || !style.visible || style.opacity<=0) return;
    if(!basePixels || basePixels.length!==pixels.length) basePixels=new Uint8ClampedArray(pixels.length);
    basePixels.set(pixels);
    if(projected.length<count*3) projected=new Float32Array(count*3);
    if(cutDepth && signed.length<count) signed=new Float32Array(count);
    for(let v=0;v<count;v++) {
      const q=projectIndex(vertexIndices[v]);
      projected[v*3]=q[0];projected[v*3+1]=q[1];projected[v*3+2]=q[2];
      if(cutDepth) signed[v]=cutDepth(vertexIndices[v]);
    }
    const radius=Math.max(.69,radiusMm*scale), boundary=radius+.5,boundary2=boundary*boundary;
    const color=style.color;
    function segment(a,b) {
      const da=cutDepth?signed[a]:0, db=cutDepth?signed[b]:0;
      if(da>0 && db>0) return;
      const start=a*3,end=b*3;
      let ax=projected[start],ay=projected[start+1],az=projected[start+2];
      let bx=projected[end],by=projected[end+1],bz=projected[end+2];
      let sourceA=vertexIndices[a],sourceB=vertexIndices[b];
      if(da>0 || db>0) {
        const t=da/(da-db);
        const x=ax+t*(bx-ax),y=ay+t*(by-ay),z=az+t*(bz-az);
        if(da>0) {ax=x;ay=y;az=z;sourceA=sourceB;}
        else {bx=x;by=y;bz=z;sourceB=sourceA;}
      }
      const vx=bx-ax,vy=by-ay,vz=(bz-az)/depthPerPixel;
      const screenLength2=vx*vx+vy*vy,length2=screenLength2+vz*vz;
      const x1=Math.max(0,Math.ceil(Math.min(ax,bx)-boundary)),x2=Math.min(width-1,Math.floor(Math.max(ax,bx)+boundary));
      const y1=Math.max(0,Math.ceil(Math.min(ay,by)-boundary)),y2=Math.min(height-1,Math.floor(Math.max(ay,by)+boundary));
      for(let y=y1;y<=y2;y++) for(let x=x1;x<=x2;x++) {
        const dx=x-ax,dy=y-ay;
        const along=dx*vx+dy*vy;
        const u=screenLength2>1e-9 ? along/screenLength2 : 0;
        const bounded=Math.min(1,Math.max(0,u));
        const rx=dx-bounded*vx,ry=dy-bounded*vy;
        const radial2=rx*rx+ry*ry;
        if(radial2>=boundary2) continue;
        let z=Infinity,t=0;
        // Front half of each spherical end cap.
        const frontA=boundary2-dx*dx-dy*dy;
        if(frontA>=0) z=-Math.sqrt(frontA);
        const ex=x-bx,ey=y-by,frontB=boundary2-ex*ex-ey*ey;
        if(frontB>=0) {
          const capB=vz-Math.sqrt(frontB);
          if(capB<z) {z=capB;t=1;}
        }
        // Solve the intersection on the cylindrical side and clip to the physical segment.
        if(screenLength2>1e-9) {
          const wx=dx-u*vx,wy=dy-u*vy,inside=boundary2-wx*wx-wy*wy;
          if(inside>=0) {
            const side=u*vz-Math.sqrt(inside*length2/screenLength2);
            const foot=(along+side*vz)/length2;
            if(side<z && foot>=0 && foot<=1) {z=side;t=foot;}
          }
        }
        const index=x+y*width,dist=az+z*depthPerPixel;
        if(!Number.isFinite(z) || dist>=depth[index]) continue;
        depth[index]=dist;pick[index]=t<.5?sourceA:sourceB;
        const nx=(dx-t*vx)/boundary,ny=(dy-t*vy)/boundary,nz=(z-t*vz)/boundary;
        const diffuse=Math.max(0,-.43*nx-.52*ny-.738*nz);
        const shine=Math.max(0,-.231*nx-.279*ny-.932*nz);
        const cue=Math.min(1.08,Math.max(.54,1-(dist+1/3)*1.55));
        const shade=cue*(.30+.72*diffuse);
        const specular=cue*108*shine**18;
        const alpha=style.opacity*Math.min(1,boundary-Math.sqrt(radial2));
        const j=index*4;
        for(let c=0;c<3;c++) pixels[j+c]=basePixels[j+c]*(1-alpha)+(color[c]*shade+specular)*alpha;
      }
    }
    for(let e=0;e<edges.length;e+=2) segment(edges[e],edges[e+1]);
    for(const v of isolated) segment(v,v);
  };
}
