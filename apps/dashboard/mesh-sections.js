// Cut the selected OBJ itself. Buckets only accelerate rejection; every segment
// is an intersection with an original triangle in CT-local physical millimetres.
export class MeshSections {
  constructor(vertices,faces){
    this.v=vertices;this.f=faces;
    const bins=new Map();
    for(let i=0;i<faces.length;i+=3){
      const a=3*faces[i],v=vertices;
      const key=[0,1,2].map(k=>Math.floor(v[a+k]/5)).join('/');
      let bin=bins.get(key);
      if(!bin){bin={faces:[],lo:[Infinity,Infinity,Infinity],hi:[-Infinity,-Infinity,-Infinity]};bins.set(key,bin)}
      bin.faces.push(i);
      for(let j=0;j<3;j++)for(let k=0;k<3;k++){
        const x=v[3*faces[i+j]+k];
        if(x<bin.lo[k])bin.lo[k]=x;
        if(x>bin.hi[k])bin.hi[k]=x;
      }
    }
    this.bins=Array.from(bins.values(),b=>({faces:b.faces,
      mid:b.lo.map((x,i)=>(x+b.hi[i])/2),half:b.lo.map((x,i)=>(b.hi[i]-x)/2)}));
  }
  cut({center,n,u,v},radius,emit){
    const verts=this.v,f=this.f,ids=[0,0,0],d=[0,0,0];
    for(const b of this.bins){
      let signed=0,extent=0,squared=0;
      for(let k=0;k<3;k++){
        const diff=b.mid[k]-center[k];
        signed+=diff*n[k];extent+=b.half[k]*Math.abs(n[k]);
        squared+=Math.max(0,Math.abs(diff)-b.half[k])**2;
      }
      if(Math.abs(signed)>extent+1e-6||squared>radius*radius)continue;
      for(const i of b.faces){
        for(let k=0;k<3;k++){
          const j=ids[k]=3*f[i+k];
          d[k]=(verts[j]-center[0])*n[0]+(verts[j+1]-center[1])*n[1]+(verts[j+2]-center[2])*n[2];
        }
        if((d[0]>0)===(d[1]>0)&&(d[0]>0)===(d[2]>0))continue;
        let x0,y0;
        for(let k=0;k<3;k++){
          const l=(k+1)%3;
          if((d[k]>0)===(d[l]>0))continue;
          const a=ids[k],b=ids[l],t=d[k]/(d[k]-d[l]);
          const x=verts[a]+t*(verts[b]-verts[a])-center[0];
          const y=verts[a+1]+t*(verts[b+1]-verts[a+1])-center[1];
          const z=verts[a+2]+t*(verts[b+2]-verts[a+2])-center[2];
          const px=x*u[0]+y*u[1]+z*u[2],py=x*v[0]+y*v[1]+z*v[2];
          if(x0===undefined){x0=px;y0=py}else emit(x0,y0,px,py);
        }
      }
    }
  }
  wall(map){
    const labels=new Uint8Array(map.width*map.height),angles=map.width/(2*Math.PI);
    for(let row=0;row<map.height;row++){
      const lo=Math.max(0,map.radiiMm[row]-map.bandMm/2),hi=map.radiiMm[row]+map.bandMm/2;
      const base=row*map.width;
      this.cut(map.frames[row],hi,(x,y,x1,y1)=>{
        const dx=x1-x,dy=y1-y,A=dx*dx+dy*dy,B=x*dx+y*dy,C=x*x+y*y;
        const ends=[0,1];
        if(A>1e-14)for(const r of [lo,hi]){
          const det=B*B-A*(C-r*r);
          if(det<=0)continue;
          for(const t of [(-B-Math.sqrt(det))/A,(-B+Math.sqrt(det))/A])if(t>0&&t<1)ends.push(t);
        }
        if(ends.length>2)ends.sort((a,b)=>a-b);
        for(let j=1;j<ends.length;j++){
          const a=ends[j-1],b=ends[j],mid=(a+b)/2,r=Math.hypot(x+mid*dx,y+mid*dy);
          if(r<lo||r>hi)continue;
          const start=Math.atan2(y+a*dy,x+a*dx)*angles;
          let delta=Math.atan2(y+b*dy,x+b*dx)*angles-start;
          if(delta>map.width/2)delta-=map.width;
          if(delta< -map.width/2)delta+=map.width;
          const end=start+delta;
          for(let c=Math.round(Math.min(start,end));c<=Math.round(Math.max(start,end));c++)
            labels[base+(c+map.width)%map.width]=1;
        }
      });
    }
    return labels;
  }
}
