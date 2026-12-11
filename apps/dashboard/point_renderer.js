// Canvas fallback for browsers without WebGL. Reuse the scene and camera so
// orbit, visibility, screenshots and physical coordinates agree with the 3D view.
export function pointRenderer(){
  const canvas=document.createElement('canvas'),ctx=canvas.getContext('2d');
  const styles=new WeakMap();
  function pointColor(attribute,index){
    let palette=styles.get(attribute);
    if(!palette){palette=new Map();styles.set(attribute,palette)}
    const srgb=value=>Math.round(255*(value<=.0031308?12.92*value:1.055*value**(1/2.4)-.055));
    const r=srgb(attribute.getX(index)),g=srgb(attribute.getY(index)),b=srgb(attribute.getZ(index));
    const key=(r<<16)|(g<<8)|b;
    if(!palette.has(key))palette.set(key,'#'+key.toString(16).padStart(6,'0'));
    return palette.get(key);
  }
  return {
    domElement:canvas,
    setSize(w,h){canvas.width=w;canvas.height=h;},
    render(scene,camera){
      ctx.fillStyle='#112329';ctx.fillRect(0,0,canvas.width,canvas.height);
      camera.updateMatrixWorld();scene.updateMatrixWorld();
      scene.traverseVisible(mesh=>{
        if(!mesh.isMesh||mesh.material.map)return;
        const pos=mesh.geometry.attributes.position,colors=mesh.geometry.attributes.color;
        const projection=camera.projectionMatrix.clone().multiply(camera.matrixWorldInverse).multiply(mesh.matrixWorld).elements;
        const stride=Math.max(1,Math.ceil(pos.count/24000));
        ctx.globalAlpha=mesh.material.opacity;
        ctx.fillStyle='#'+mesh.material.color.getHexString();
        for(let i=0;i<pos.count;i+=stride){
          const x=pos.getX(i),y=pos.getY(i),z=pos.getZ(i);
          const w=projection[3]*x+projection[7]*y+projection[11]*z+projection[15];
          if(w<=0)continue;
          const px=(1+(projection[0]*x+projection[4]*y+projection[8]*z+projection[12])/w)*canvas.width/2;
          const py=(1-(projection[1]*x+projection[5]*y+projection[9]*z+projection[13])/w)*canvas.height/2;
          if(mesh.material.vertexColors&&colors)ctx.fillStyle=pointColor(colors,i);
          ctx.fillRect(Math.round(px),Math.round(py),2,2);
        }
        ctx.globalAlpha=1;
      });
    }
  };
}
