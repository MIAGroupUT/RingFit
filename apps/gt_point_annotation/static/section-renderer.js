// Project the same sampled, branch-normal CT slice used in the wall review.
// Pixel-centre coordinates and its nearest-native-voxel index map are shared
// with the 2D section, including voxels on oblique anisotropic grids.
export function drawCTSection(section,{project,pixels,width,height,depth,pick,labels,style,window,level}) {
  const {center,u,v,pixelMm,hu,source,width:cols,height:rows}=section;
  const sx=u.map(c=>c*pixelMm),sy=v.map(c=>c*pixelMm);
  const corner=center.map((c,k)=>c-sx[k]*(cols-1)/2-sy[k]*(rows-1)/2);
  const origin=project(...corner).slice();
  const du=project(...corner.map((c,k)=>c+sx[k])).map((c,k)=>c-origin[k]);
  const dv=project(...corner.map((c,k)=>c+sy[k])).map((c,k)=>c-origin[k]);
  const det=du[0]*dv[1]-du[1]*dv[0];
  // An exactly edge-on zero-thickness section has no area along this ray.
  if(Math.abs(det)<1e-9) return null;
  const ix=dv[1]/det,iy=-dv[0]/det,jx=-du[1]/det,jy=du[0]/det;
  const left=origin[0]-(du[0]+dv[0])*.5,top=origin[1]-(du[1]+dv[1])*.5;
  const colX=cols*du[0],rowX=rows*dv[0],colY=cols*du[1],rowY=rows*dv[1];
  const x1=Math.max(0,Math.ceil(left+Math.min(0,colX)+Math.min(0,rowX)));
  const x2=Math.min(width-1,Math.floor(left+Math.max(0,colX)+Math.max(0,rowX)));
  const y1=Math.max(0,Math.ceil(top+Math.min(0,colY)+Math.min(0,rowY)));
  const y2=Math.min(height-1,Math.floor(top+Math.max(0,colY)+Math.max(0,rowY)));
  const range=Math.max(1,window), min=level-range/2, intensityScale=255/range;
  const colored=style.visible && style.opacity>0 && section.showLabels!==false;
  const tint=style.color,alpha=style.opacity;
  let drawn=0;
  for(let y=y1;y<=y2;y++) {
    const dx=x1-origin[0],dy=y-origin[1];
    let i=ix*dx+iy*dy,j=jx*dx+jy*dy;
    for(let x=x1;x<=x2;x++,i+=ix,j+=jx) {
      const col=Math.round(i),row=Math.round(j);
      if(col<0 || col>=cols || row<0 || row>=rows) continue;
      const texel=col+row*cols,voxel=source[texel],value=hu[texel];
      if(voxel<0 || voxel>=labels.length || !Number.isFinite(value)) continue;
      const z=origin[2]+du[2]*i+dv[2]*j;
      const target=x+y*width;
      if(z>=depth[target]) continue;
      drawn++;
      const grey=Math.max(0,Math.min(255,(value-min)*intensityScale)),p=target*4;
      const foreground=colored && labels[voxel]===1;
      if(foreground) {
        pixels[p]=grey*(1-alpha)+tint[0]*alpha;
        pixels[p+1]=grey*(1-alpha)+tint[1]*alpha;
        pixels[p+2]=grey*(1-alpha)+tint[2]*alpha;
      } else {
        pixels[p]=grey;pixels[p+1]=grey;pixels[p+2]=grey;
      }
      depth[target]=z;pick[target]=foreground ? voxel : -1;
    }
  }
  // Text and line annotations draw after the bitmap. The same plane equation
  // prevents their hidden portions from showing through valid CT samples.
  function occludes(x,y,z) {
    if(x<x1 || x>x2 || y<y1 || y>y2) return false;
    const dx=x-origin[0],dy=y-origin[1];
    const i=ix*dx+iy*dy,j=jx*dx+jy*dy,col=Math.round(i),row=Math.round(j);
    if(col<0 || col>=cols || row<0 || row>=rows) return false;
    const texel=col+row*cols;
    return source[texel]>=0 && Number.isFinite(hu[texel]) && z>origin[2]+du[2]*i+dv[2]*j+1e-6;
  }
  return {drawn,occludes};
}
