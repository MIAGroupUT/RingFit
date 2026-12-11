const assert=require('node:assert/strict');
const {readFileSync}=require('node:fs');
const {resolve}=require('node:path');

const worker={};
const source=readFileSync(resolve(__dirname,'../mesh-comparison.js'),'utf8');
const nearestTree=new Function('self',source+'\nreturn nearestTree;')(worker);
const direction=[[1,0,0],[0,1,0],[0,0,1]];
const faces=new Uint32Array([0,1,2,0,2,3,0,3,1,1,3,2]);
const vertices=new Float32Array([0,0,0,12,2,4,3,6,21,1,-4,10]);
const transformed=new Float32Array(vertices.length);
for(let i=0;i<vertices.length;i+=3){
  transformed[i]=vertices[i+1]+75;
  transformed[i+1]=-vertices[i]-52;
  transformed[i+2]=vertices[i+2]+21;
}

function compare(){
  const reference={vertices,faces,direction},visit={vertices:transformed,faces,direction};
  let result;
  worker.postMessage=response=>result=response;
  worker.onmessage({data:{reference,visit,limit:6}});
  assert(!result.error,result.error);
  return result.distances;
}

assert(compare().every(distances=>distances.every(value=>value<1e-5)));
transformed[4]+=7;
assert(compare().every(distances=>Math.max(...distances)>1&&Math.max(...distances)<=6));

let seed=23;
const random=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296)*30-15;
const points=Float64Array.from({length:8001},random),query=Float64Array.from({length:1302},random);
const distances=nearestTree(points)(query,4).distances;
for(let n=0;n<distances.length;n++){
  let best=16;
  for(let i=0;i<points.length;i+=3){
    const dx=query[n*3]-points[i],dy=query[n*3+1]-points[i+1],dz=query[n*3+2]-points[i+2];
    best=Math.min(best,dx*dx+dy*dy+dz*dz);
  }
  assert(Math.abs(Math.sqrt(best)-distances[n])<1e-6);
}
console.log('Passed rigid pose, mesh deformation and nearest-vertex checks.');
