// Foreground uses 26-connectivity and background uses 6-connectivity. The two
// local connectivity tests follow Bertrand & Malandain, Pattern Recognition
// Letters 15 (1994), doi:10.1016/0167-8655(94)90046-9.
const shell=[];
for (let z=-1;z<=1;z++) for (let y=-1;y<=1;y++) for (let x=-1;x<=1;x++) {
  if (x||y||z) shell.push([x,y,z]);
}
const order=p=>p.reduce((n,v)=>n+Math.abs(v),0);
const near26=new Int32Array(26),near6=new Int32Array(26);
let faces=0,neighborhood18=0;
for (let k=0;k<26;k++) {
  const p=shell[k],length=order(p);
  if (length===1) faces|=1<<k;
  if (length<=2) neighborhood18|=1<<k;
  for (let j=0;j<26;j++) if (j!==k) {
    const delta=p.map((v,a)=>Math.abs(v-shell[j][a]));
    if (Math.max(...delta)<=1) near26[k]|=1<<j;
    if (order(delta)===1) near6[k]|=1<<j;
  }
}

function connectedToFirst(mask,seeds,adjacency) {
  let todo=seeds&-seeds,seen=todo;
  while (todo) {
    const bit=todo&-todo;
    todo^=bit;
    const next=adjacency[31-Math.clz32(bit)] & mask & ~seen;
    todo|=next; seen|=next;
  }
  return seen;
}

function removable(bits) {
  if (!(bits&(bits-1))) return false;
  if (connectedToFirst(bits,bits,near26)!==bits) return false;
  const background=neighborhood18 & ~bits, exposed=background & faces;
  if (!exposed || (connectedToFirst(background,exposed,near6)&exposed)!==exposed) return false;
  return true;
}

function skeletonize(size,spacing,indices) {
  if (!Array.isArray(size) || size.length!==3 || !size.every(v=>Number.isInteger(v)&&v>0)
      || !Array.isArray(spacing) || spacing.length!==3 || !spacing.every(v=>Number.isFinite(v)&&v>0)) {
    throw Error('Expected positive voxel dimensions and physical spacing.');
  }
  const [nx,ny,nz]=size,plane=nx*ny,input=Uint32Array.from(indices).sort();
  if (!input.length) return [];
  const min=[nx,ny,nz],max=[0,0,0];
  for (const i of input) {
    if (i>=plane*nz) throw Error('Wire index outside display mask.');
    const x=i%nx,y=Math.floor(i/nx)%ny,z=Math.floor(i/plane);
    min[0]=Math.min(min[0],x); max[0]=Math.max(max[0],x);
    min[1]=Math.min(min[1],y); max[1]=Math.max(max[1],y);
    min[2]=Math.min(min[2],z); max[2]=Math.max(max[2],z);
  }
  const extent=max.map((v,k)=>v-min[k]+3);
  const sy=extent[0],sz=sy*extent[1],grid=new Uint8Array(sz*extent[2]);
  const offsets=shell.map(([x,y,z])=>x+y*sy+z*sz);
  const indexPairs=[];
  for (const i of input) {
    const j=i%nx-min[0]+1+(Math.floor(i/nx)%ny-min[1]+1)*sy+(Math.floor(i/plane)-min[2]+1)*sz;
    if (!grid[j]) {grid[j]=1;indexPairs.push([j,i]);}
  }
  // A literal bend or T in an already thin input can be simple because
  // neighboring arms touch on diagonals. Keep those original landmarks.
  const protectedVoxels=new Set();
  for (const [j] of indexPairs) {
    let bits=0;
    for (let k=0;k<26;k++) bits|=grid[j+offsets[k]]<<k;
    const rest=bits&(bits-1);
    if (!(rest&(rest-1)) || !(bits&~faces)) protectedVoxels.add(j);
  }
  const dirs=[0,1,2].sort((a,b)=>spacing[a]-spacing[b]).flatMap(k=>{
    const stride=[1,sy,sz][k];
    return [stride,-stride];
  });
  const known=new Map();
  let changed=true,round=0;
  while (changed) {
    changed=false;
    for (let step=0;step<6;step++) {
      const direction=dirs[(step+round)%6];
      const layer=[];
      // Snapshot a directional surface; eroding newly exposed voxels in the
      // same sweep would eat through an entire strut from one end.
      for (const [j] of indexPairs) if (grid[j] && !grid[j+direction] && !protectedVoxels.has(j)) layer.push(j);
      for (const j of layer) {
        let bits=0;
        for (let k=0;k<26;k++) bits|=grid[j+offsets[k]]<<k;
        let simple=known.get(bits);
        if (simple===undefined) {
          simple=removable(bits);
          if (known.size<100000) known.set(bits,simple);
        }
        // Sequentially re-test the current neighborhood before each deletion.
        if (simple) {grid[j]=0;changed=true;}
      }
    }
    round++;
  }
  return indexPairs.filter(([j])=>grid[j]).map(([,i])=>i);
}

class UnionFind {
  constructor(n) { this.parent=Int32Array.from({length:n},(_,i)=>i); }
  root(i) {
    while (this.parent[i]!==i) {
      this.parent[i]=this.parent[this.parent[i]];
      i=this.parent[i];
    }
    return i;
  }
}

// Suppress an edge only when a previously selected path already connects its
// endpoints entirely inside a single 2x2x2 voxel block containing both.
// Rings with a real gap through their middle keep their closing edge.
function localBypass(a,b,points,adjacency) {
  const p=points[a],q=points[b];
  const low=p.map((v,k)=>Math.max(v,q[k])-1),high=p.map((v,k)=>Math.min(v,q[k]));
  for (let z=low[2];z<=high[2];z++) for (let y=low[1];y<=high[1];y++) for (let x=low[0];x<=high[0];x++) {
    const queue=[a],seen=new Set(queue);
    for (let k=0;k<queue.length;k++) for (const next of adjacency[queue[k]]) {
      if (next===b) return true;
      if (seen.has(next)) continue;
      const t=points[next];
      if (t[0]<x || t[0]>x+1 || t[1]<y || t[1]>y+1 || t[2]<z || t[2]>z+1) continue;
      seen.add(next); queue.push(next);
    }
  }
  return false;
}

function graph(vertexIndices,size,spacing) {
  const [nx,ny,nz]=size,plane=nx*ny;
  const lookup=new Map(),points=[];
  vertexIndices.forEach((i,k)=>{lookup.set(i,k);points.push([i%nx,Math.floor(i/nx)%ny,Math.floor(i/plane)]);});
  const adjacency=points.map(()=>[]),groups=new UnionFind(points.length),edges=[];
  const steps=shell.filter(([x,y,z])=>z>0 || (!z && (y>0 || (!y && x>0))))
    .sort((a,b)=>order(a)-order(b) || a.reduce((s,v,k)=>s+(v*spacing[k])**2-(b[k]*spacing[k])**2,0));
  for (const [dx,dy,dz] of steps) {
    const delta=dx+dy*nx+dz*plane;
    for (let a=0;a<points.length;a++) {
      const [x,y,z]=points[a];
      if (x+dx<0 || x+dx>=nx || y+dy<0 || y+dy>=ny || z+dz<0 || z+dz>=nz) continue;
      const b=lookup.get(vertexIndices[a]+delta);
      if (b===undefined) continue;
      const ra=groups.root(a),rb=groups.root(b);
      if (ra===rb && localBypass(a,b,points,adjacency)) continue;
      groups.parent[rb]=ra;
      adjacency[a].push(b);adjacency[b].push(a);edges.push(a,b);
    }
  }
  return {edges:Uint32Array.from(edges),adjacency};
}

function tracePaths(adjacency) {
  const vertices=[],offsets=[0],isolated=[],visited=new Set();
  const edgeKey=(a,b)=>Math.min(a,b)*adjacency.length+Math.max(a,b);
  function follow(start,next) {
    if (visited.has(edgeKey(start,next))) return;
    vertices.push(start);
    let prev=start,here=next;
    while (!visited.has(edgeKey(prev,here))) {
      visited.add(edgeKey(prev,here));vertices.push(here);
      const neighbors=adjacency[here];
      if (neighbors.length!==2) break;
      const onward=neighbors[0]===prev ? neighbors[1] : neighbors[0];
      prev=here;here=onward;
    }
    offsets.push(vertices.length);
  }
  adjacency.forEach((neighbors,j)=>{
    if (!neighbors.length) isolated.push(j);
    else if (neighbors.length!==2) for (const t of neighbors) follow(j,t);
  });
  // Degree-two loops have no terminal or junction at which to start.
  adjacency.forEach((neighbors,j)=>{for (const t of neighbors) follow(j,t);});
  return {isolated:Uint32Array.from(isolated),pathVertices:Uint32Array.from(vertices),pathOffsets:Uint32Array.from(offsets)};
}

export function buildWireGeometry({size,spacing,indices}) {
  const vertexIndices=Uint32Array.from(skeletonize(size,spacing,indices));
  const {edges,adjacency}=graph(vertexIndices,size,spacing);
  return {vertexIndices,edges,...tracePaths(adjacency)};
}
