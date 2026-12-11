// Group adjacent line segments by bounding box so nearest-axis queries can skip
// long stretches of vessel. All distances are in physical millimetres.
function segmentGroups(lines, spacing) {
  const groups=[];
  for (const branch of Object.values(lines)) {
    const points=branch.map(p=>p.map((v,k)=>v*spacing[k]));
    if (points.length===1) points.push(points[0]);
    for (let start=0;start+1<points.length;start+=12) {
      const group={segments:[],low:[Infinity,Infinity,Infinity],high:[-Infinity,-Infinity,-Infinity]};
      for (let i=start;i<Math.min(start+12,points.length-1);i++) {
        const a=points[i],b=points[i+1];
        const dx=b[0]-a[0],dy=b[1]-a[1],dz=b[2]-a[2];
        group.segments.push({a,dx,dy,dz,length2:dx*dx+dy*dy+dz*dz});
        for(let k=0;k<3;k++){
          group.low[k]=Math.min(group.low[k],a[k],b[k]);
          group.high[k]=Math.max(group.high[k],a[k],b[k]);
        }
      }
      groups.push(group);
    }
  }
  return groups;
}

export function createCutaway({size:[nx,ny], spacing, lines={}}) {
  const groups=segmentGroups(lines,spacing), radialVectors=new Map();
  if(!groups.length)return {signedDepth:()=>0};

  function radialVector(index) {
    const point=[index%nx*spacing[0],Math.floor(index/nx)%ny*spacing[1],Math.floor(index/(nx*ny))*spacing[2]];
    let best=Infinity;
    const vector=[0,0,0];
    for(const {segments,low,high} of groups){
      let boxDistance=0;
      for(let k=0;k<3;k++){
        const gap=Math.max(low[k]-point[k],point[k]-high[k],0);
        boxDistance+=gap*gap;
      }
      if(boxDistance>=best)continue;
      for(const {a,dx,dy,dz,length2} of segments){
        const x=point[0]-a[0],y=point[1]-a[1],z=point[2]-a[2];
        const t=length2 ? Math.max(0,Math.min(1,(x*dx+y*dy+z*dz)/length2)) : 0;
        const rx=x-t*dx,ry=y-t*dy,rz=z-t*dz,dist=rx*rx+ry*ry+rz*rz;
        if(dist<best){best=dist;vector[0]=rx;vector[1]=ry;vector[2]=rz}
      }
    }
    radialVectors.set(index,vector);
    return vector;
  }
  return {
    signedDepth(index,matrix) {
      const r=radialVectors.get(index) ?? radialVector(index);
      return r[0]*matrix[2]+r[1]*matrix[6]+r[2]*matrix[10];
    }
  };
}
