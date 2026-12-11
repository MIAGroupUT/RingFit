// Worker used by both live and offline reports. Geometry stays in each viewer's
// own CT coordinates. Only the comparison uses a rigid fit in LPS axes.
function apply(points, rotation, shift) {
  const result = new Float64Array(points.length);
  for (let i=0;i<points.length;i+=3) {
    const x=points[i],y=points[i+1],z=points[i+2];
    for (let k=0;k<3;k++) {
      const r=rotation[k];
      result[i+k]=r[0]*x+r[1]*y+r[2]*z+shift[k];
    }
  }
  return result;
}

function mean(points) {
  const result=[0,0,0];
  for(let i=0;i<points.length;i++)result[i%3]+=points[i];
  return result.map(sum=>sum/(points.length/3));
}

function largestEigenvector(matrix) {
  // Jacobi rotations diagonalize the symmetric 4 x 4 Horn matrix.
  const vectors=matrix.map((row,i)=>row.map((_,j)=>Number(i===j)));
  for(let sweep=0;sweep<16;sweep++){
    for(let p=0;p<3;p++)for(let q=p+1;q<4;q++){
      const off=matrix[p][q],a=matrix[p][p],b=matrix[q][q];
      if(Math.abs(off)<=1e-14*Math.max(1,Math.abs(a),Math.abs(b)))continue;
      const angle=.5*Math.atan2(2*off,b-a),c=Math.cos(angle),s=Math.sin(angle);
      for(let k=0;k<4;k++){
        if(k!==p&&k!==q){
          const x=matrix[k][p],y=matrix[k][q];
          matrix[k][p]=matrix[p][k]=c*x-s*y;
          matrix[k][q]=matrix[q][k]=s*x+c*y;
        }
        const x=vectors[k][p],y=vectors[k][q];
        vectors[k][p]=c*x-s*y;vectors[k][q]=s*x+c*y;
      }
      matrix[p][p]=c*c*a-2*c*s*off+s*s*b;
      matrix[q][q]=s*s*a+2*c*s*off+c*c*b;
      matrix[p][q]=matrix[q][p]=0;
    }
  }
  const diagonal=matrix.map((row,i)=>row[i]),best=diagonal.indexOf(Math.max(...diagonal));
  return vectors.map(row=>row[best]);
}

function rigidFit(moving,fixed) {
  const m=mean(moving),f=mean(fixed);
  const covariance=new Float64Array(9);
  for(let i=0;i<moving.length;i+=3)for(let a=0;a<3;a++)for(let b=0;b<3;b++){
    covariance[a*3+b]+=(moving[i+a]-m[a])*(fixed[i+b]-f[b]);
  }
  const [xx,xy,xz,yx,yy,yz,zx,zy,zz]=covariance;
  const [w,x,y,z]=largestEigenvector([
    [xx+yy+zz,yz-zy,zx-xz,xy-yx],
    [yz-zy,xx-yy-zz,xy+yx,xz+zx],
    [zx-xz,xy+yx,yy-xx-zz,yz+zy],
    [xy-yx,xz+zx,yz+zy,zz-xx-yy],
  ]);
  const rotation=[
    [1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
    [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
    [2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)],
  ];
  const center=apply(m,rotation,[0,0,0]);
  return {rotation,shift:f.map((value,k)=>value-center[k])};
}

function inverse({rotation,shift}) {
  const transpose=rotation.map((_,i)=>rotation.map(row=>row[i]));
  return {rotation:transpose,shift:apply(shift.map(value=>-value),transpose,[0,0,0])};
}

function samples(vertices,faces) {
  const weights=new Float64Array(vertices.length/3);
  for(let i=0;i<faces.length;i+=3){
    const a=3*faces[i],b=3*faces[i+1],c=3*faces[i+2];
    const ux=vertices[b]-vertices[a],uy=vertices[b+1]-vertices[a+1],uz=vertices[b+2]-vertices[a+2];
    const vx=vertices[c]-vertices[a],vy=vertices[c+1]-vertices[a+1],vz=vertices[c+2]-vertices[a+2];
    const share=Math.hypot(uy*vz-uz*vy,uz*vx-ux*vz,ux*vy-uy*vx)/6;
    for(let k=0;k<3;k++)weights[faces[i+k]]+=share;
  }
  const area=weights.reduce((total,weight)=>total+weight,0);
  if(!(area>0)||!Number.isFinite(area))throw Error('Mesh has no usable surface area.');
  const indices=new Uint32Array(4096);
  let index=0,cumulative=weights[0];
  for(let i=0;i<indices.length;i++){
    const threshold=(i+.5)*area/indices.length;
    while(cumulative<threshold)cumulative+=weights[++index];
    indices[i]=index;
  }
  return indices;
}

function take(vertices,indices,points=new Float64Array(indices.length*3),offset=0) {
  for(let i=0;i<indices.length;i++)for(let k=0;k<3;k++)points[offset+3*i+k]=vertices[3*indices[i]+k];
  return points;
}

function nearestTree(vertices){
  const order=Uint32Array.from({length:vertices.length/3},(_,i)=>i);
  const swap=(a,b)=>{const v=order[a];order[a]=order[b];order[b]=v};
  function build(begin,end,axis){
    if(end-begin<2)return;
    const mid=(begin+end)>>1;
    let lo=begin,hi=end-1;
    while(lo<hi){
      const pivot=vertices[3*order[(lo+hi)>>1]+axis];
      let a=lo,b=hi;
      while(a<=b){
        while(vertices[3*order[a]+axis]<pivot)a++;
        while(vertices[3*order[b]+axis]>pivot)b--;
        if(a<=b)swap(a++,b--);
      }
      if(mid<=b)hi=b;
      else if(mid>=a)lo=a;
      else break;
    }
    build(begin,mid,(axis+1)%3);build(mid+1,end,(axis+1)%3);
  }
  build(0,order.length,0);
  return function query(source,limit=Infinity){
    const distances=new Float32Array(source.length/3),indices=new Uint32Array(distances.length);
    let offset=0,closest=0,best=0;
    function search(begin,end,axis){
      if(begin>=end)return;
      const mid=(begin+end)>>1,id=order[mid],i=3*id;
      const dx=source[offset]-vertices[i],dy=source[offset+1]-vertices[i+1],dz=source[offset+2]-vertices[i+2];
      const squared=dx*dx+dy*dy+dz*dz;
      if(squared<best){best=squared;closest=id}
      const split=source[offset+axis]-vertices[i+axis],next=(axis+1)%3;
      if(split<0){
        search(begin,mid,next);
        if(split*split<best)search(mid+1,end,next);
      }else{
        search(mid+1,end,next);
        if(split*split<best)search(begin,mid,next);
      }
    }
    for(let i=0;i<distances.length;i++){
      offset=3*i;closest=0;best=limit*limit;
      search(0,order.length,0);
      distances[i]=Math.sqrt(best);indices[i]=closest;
    }
    return {distances,indices};
  };
}

function compareMeshes(reference,visit,limit) {
  const zero=[0,0,0];
  const fixed=apply(reference.vertices,reference.direction,zero),moving=apply(visit.vertices,visit.direction,zero);
  const fixedIds=samples(fixed,reference.faces),fixedSample=take(fixed,fixedIds);
  const movingSample=take(moving,samples(moving,visit.faces));
  const fixedTree=nearestTree(fixedSample),movingTree=nearestTree(movingSample);
  const fixedMean=mean(fixedSample),movingMean=mean(movingSample);
  let pose={rotation:[[1,0,0],[0,1,0],[0,0,1]],shift:fixedMean.map((x,i)=>x-movingMean[i])};
  function correspondences(pose){
    const reverse=inverse(pose);
    const f=fixedTree(apply(movingSample,pose.rotation,pose.shift));
    const b=movingTree(apply(fixedSample,reverse.rotation,reverse.shift));
    const squared=distances=>distances.reduce((total,d)=>total+d*d,0);
    return {error:(squared(f.distances)+squared(b.distances))/(f.distances.length+b.distances.length),
      fixed:f.indices,moving:b.indices};
  }
  // Same alignment policy as the Python follow-up summary: try template vertex
  // correspondence as a seed when possible and keep the better surface overlap.
  if(fixed.length===moving.length&&reference.faces.length===visit.faces.length&&
     reference.faces.every((index,i)=>index===visit.faces[i])){
    const seed=rigidFit(take(moving,fixedIds),fixedSample);
    if(correspondences(seed).error<correspondences(pose).error)pose=seed;
  }
  let prior=Infinity;
  const a=new Float64Array(movingSample.length*2),b=new Float64Array(fixedSample.length*2);
  a.set(movingSample);b.set(fixedSample,fixedSample.length);
  for(let i=0;i<30;i++){
    const match=correspondences(pose);
    if(Math.abs(prior-match.error)<1e-4)break;
    prior=match.error;
    take(movingSample,match.moving,a,movingSample.length);
    take(fixedSample,match.fixed,b);
    pose=rigidFit(a,b);
  }
  const aligned=apply(moving,pose.rotation,pose.shift);
  // Values beyond the shared legend's upper bound have the same color.
  return [nearestTree(aligned)(fixed,limit).distances,nearestTree(fixed)(aligned,limit).distances];
}

self.onmessage=({data:{reference,visit,limit}})=>{
  try{
    const distances=compareMeshes(reference,visit,limit);
    self.postMessage({distances},distances.map(values=>values.buffer));
  }catch(error){
    self.postMessage({error:error.message});
  }
};
