import * as T from 'three';
import {createReview} from './review.js';
import {pointRenderer} from './point_renderer.js';
import {createGroundTruth,axialPoints,drawPoints} from './gt-points.js';
import {gunzipSync} from 'three/addons/libs/fflate.module.js';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
const el=id=>document.getElementById(id);
const rgb={template:'#ff9468',mask:'#4de0dd',uncertain:'#b89bff',lines:'#ffdb64',plane:'#ccd6d7'};
const names={template:'Registered template',mask:'Step 05 mask',uncertain:'Uncertain',lines:'Centerline',plane:'CT plane'};
const checked={template:true,mask:true,uncertain:false,lines:false,plane:false};
const visitFrame=window.parent!==window&&window.name.startsWith('stent-visit-');
const sendVisit=(type,details)=>parent.postMessage({type,...details},'*');
if(visitFrame)document.body.setAttribute('data-visit','');
function unpack(s,Type){
 if(Uint8Array.fromBase64)return new Type(Uint8Array.fromBase64(s).buffer);
 const text=atob(s),bytes=new Uint8Array(text.length);
 for(let i=0;i<text.length;i++)bytes[i]=text.charCodeAt(i);
 return new Type(bytes.buffer);
}
async function start(){
 const bytes=unpack(el('data').textContent.trim(),Uint8Array);
 const json=typeof DecompressionStream==='function'
   ?await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).text()
   :new TextDecoder().decode(gunzipSync(bytes));
 const d=JSON.parse(json);
 const [run,scan,device,step]=d.key;
 names.lines=d.axis.startsWith('centerlines_stent/')?'Strut-refined graft axis':'Lumen axis';
 el('name').textContent=scan; document.title=scan+' · Registration review';
 const subtitle=[run.replace('stents_automatic_ALL_',''),device,step==='local'?'09 · Local refinement':'07 · Registered'].join('   /   ');
 el('subtitle').textContent=subtitle;el('source').textContent='Mesh   '+d.source+'   |   Axis   '+d.axis;
 const [nx,ny,nz]=d.size,[sx,sy,sz]=d.spacing,ct=unpack(d.ct,Int16Array);
 const labels=unpack(d.labels,Uint8Array);
 const scene=new T.Scene();scene.background=new T.Color('#112329');
 let renderer,pointsOnly=false;
 try{
   renderer=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});
   renderer.setPixelRatio(Math.min(devicePixelRatio,2));
 }catch(error){
   console.warn('WebGL unavailable; using canvas points.',error);
   renderer=pointRenderer();pointsOnly=true;
   el('render-note').textContent='Point view · WebGL unavailable';
 }
 el('stage').prepend(renderer.domElement);
 const camera=new T.PerspectiveCamera(32,1,.1,5000);
 const controls=new OrbitControls(camera,renderer.domElement);
 scene.add(new T.HemisphereLight(0xffffff,0x9baeb7,1.7));
 const light=new T.DirectionalLight(0xffffff,2.2);scene.add(light);
 const objects={},geo={};
 function surface(data,k){
   const v=unpack(data.v,Float32Array),f=unpack(data.f,Uint32Array);
   if(k==='template')geo.template={v,f};
   const g=new T.BufferGeometry();g.setAttribute('position',new T.BufferAttribute(v,3));g.setIndex(new T.BufferAttribute(f,1));g.computeVertexNormals();
   const mesh=new T.Mesh(g,new T.MeshStandardMaterial({color:rgb[k],side:T.DoubleSide,roughness:.68,metalness:.06}));
   if(k!=='template'){
     mesh.material.transparent=true;mesh.material.depthWrite=false;
     mesh.material.opacity=.26;mesh.material.forceSinglePass=true;
   }
   mesh.visible=false;scene.add(mesh);return mesh;
 }
 objects.template=surface(d.template,'template');
 const overlayMaterial=objects.template.material;
 const ramp=['#46d4c0','#ffce68','#ff546b'].map(c=>new T.Color(c));
 const distanceMaterial=new T.MeshBasicMaterial({vertexColors:true,side:T.DoubleSide});
 function distanceColors(distance,limit){
   if(!distance)return null;
   const colors=new Float32Array(distance.length*3);
   const color=new T.Color();
   for(let i=0;i<distance.length;i++){
     const t=Math.min(2,2*distance[i]/limit),lo=Math.min(1,Math.floor(t));
     color.lerpColors(ramp[lo],ramp[lo+1],t-lo).toArray(colors,3*i);
   }
   return new T.BufferAttribute(colors,3);
 }
 for(const k of ['mask','uncertain']){
   if(d[k])objects[k]=surface(d[k],k);
 }
 const stepColors=distanceColors(d.distance&&unpack(d.distance,Float32Array),3);
 const peerOption=el('mode').querySelector('[value="follow-up"]');
 let peer=null;
 if(!stepColors){
   el('mode').querySelector('[value="distance"]').disabled=true;el('mode').value='overlay';
   el('status').textContent='No confirmed strut voxels in this mask.';
 }
 function syncMode(){
   const mode=el('mode').value,followUp=mode==='follow-up';
   const colors=followUp?peer?.colors:mode==='distance'?stepColors:null;
   const geometry=objects.template.geometry;
   if(colors&&geometry.getAttribute('color')!==colors)geometry.setAttribute('color',colors);
   objects.template.material=colors?distanceMaterial:overlayMaterial;
   if(objects.mask)objects.mask.visible=checked.mask&&mode==='overlay';
   if(objects.uncertain)objects.uncertain.visible=checked.uncertain&&mode==='overlay';
   el('opacity').disabled=mode!=='overlay';
   el('key').hidden=mode==='overlay';el('distance-scale').hidden=!colors;
   if(followUp&&peer){
     el('distance-description').textContent=peer.error?'Could not compare meshes. '+peer.error:
       colors?'Nearest vertex in '+peer.scan+' after rigid alignment'+(peer.differentFit?' · Different template or stage':''):
         'Comparing with '+peer.scan+'…';
     el('distance-range').textContent='0 · '+peer.limit/2+' · ≥'+peer.limit+' mm';
   }else{
     el('distance-description').textContent='Mesh to nearest Step 05 strut voxel center';
     el('distance-range').textContent='0 · 1.5 · ≥3 mm';
   }
   if(review?.classic)fitPanels();
   draw();
 }
 objects.lines=new T.Group();scene.add(objects.lines);
 for(const line of d.lines){
   const curve=new T.CurvePath();
   for(let i=1;i<line.length;i++)curve.add(new T.LineCurve3(new T.Vector3(...line[i-1]),new T.Vector3(...line[i])));
   if(curve.getLength()>0)objects.lines.add(new T.Mesh(new T.TubeGeometry(curve,line.length*2,.45,6,false),new T.MeshBasicMaterial({color:rgb.lines})));
 }
 let embedded=null,sectionTexture=null,textureSize='';
 const slice=el('slice'),ctx=slice.getContext('2d');
 const base=document.createElement('canvas');base.width=nx;base.height=ny;const bctx=base.getContext('2d');
 // Use physical pixel aspect ratio for anisotropic acquisitions.
 const scale=4/Math.min(sx,sy);slice.width=Math.round(nx*sx*scale);slice.height=Math.round(ny*sy*scale);
 const texture=new T.CanvasTexture(base);texture.colorSpace=T.SRGBColorSpace;
 objects.plane=new T.Mesh(new T.PlaneGeometry(nx*sx,ny*sy),new T.MeshBasicMaterial({map:texture,side:T.DoubleSide}));
 objects.plane.rotation.x=Math.PI;objects.plane.position.set((nx-1)*sx/2,(ny-1)*sy/2,0);scene.add(objects.plane);
 const depth=el('depth');depth.max=nz-1;depth.value=Math.max(0,Math.min(nz-1,Math.round(d.center[2]/sz)));
 const isAxial=d.direction[2][2]>.999;
 el('planeName').textContent=isAxial?'Axial · R → L':'Acquisition plane';
 // hand-marked crown apices: spheres coloured by distance to this mesh, with a line to the nearest mesh point
 let review=null,onState=()=>{};
 const gtGroup=new T.Group();scene.add(gtGroup);
 const ball=new T.SphereGeometry(.7,12,8),diamond=new T.OctahedronGeometry(1);
 const gt=createGroundTruth(d.gt||[],()=>{rebuildGt();if(review?.classic){fitPanels();resize()}renderSlice();review?.redraw()});
 function distanceTag(point){
   const canvas=document.createElement('canvas');canvas.width=96;canvas.height=40;
   const c=canvas.getContext('2d');c.font='bold 28px sans-serif';c.textAlign='center';c.textBaseline='middle';
   c.lineJoin='round';c.lineWidth=7;c.strokeStyle='#000';c.strokeText(point.text,48,20);c.fillStyle='#fff';c.fillText(point.text,48,20);
   const map=new T.CanvasTexture(canvas);map.colorSpace=T.SRGBColorSpace;
   const tag=new T.Sprite(new T.SpriteMaterial({map,depthTest:false,transparent:true,sizeAttenuation:false}));
   tag.position.fromArray(point.p);tag.center.set(0,0);tag.scale.set(.0432,.018,1);tag.renderOrder=2;
   return tag;
 }
 function rebuildGt(){
   for(const child of gtGroup.children){child.material.map?.dispose();child.material.dispose()}
   gtGroup.clear();
   for(const point of gt.points()){
     const marker=new T.Mesh(point.shape==='diamond'?diamond:ball,new T.MeshBasicMaterial({color:point.color}));
     marker.position.fromArray(point.p);gtGroup.add(marker);
     const line=new T.BufferGeometry().setFromPoints([new T.Vector3(...point.p),new T.Vector3(...point.q)]);
     gtGroup.add(new T.Line(line,new T.LineBasicMaterial({color:point.color})));
     if(gt.labels()&&!pointsOnly)gtGroup.add(distanceTag(point));
   }
 }
 rebuildGt();
 function draw(){light.position.copy(camera.position);light.target.position.copy(controls.target);light.target.updateMatrixWorld();renderer.render(scene,camera);
   const q=camera.position.clone().sub(controls.target).normalize().toArray();
   const dirs=d.direction.map(row=>row.reduce((sum,x,i)=>sum+x*q[i],0));
   const sides=[['R','L'],['A','P'],['I','S']];el('viewdir').textContent='View from '+dirs.map((x,i)=>Math.abs(x)>.24?sides[i][+(x>0)]:'').join('');}
 controls.addEventListener('change',draw);
 function reset(){
   const bounds=new T.Box3().setFromObject(objects.template);if(objects.mask && el('mode').value==='overlay')bounds.expandByObject(objects.mask);
   const sphere=bounds.getBoundingSphere(new T.Sphere()),dist=sphere.radius/Math.sin(camera.fov*Math.PI/360)/Math.min(1,camera.aspect);
   controls.target.copy(sphere.center);camera.up.set(0,0,1);camera.position.copy(sphere.center).addScaledVector(new T.Vector3(.28,-1,.13).normalize(),dist);
   controls.update();draw();
 }
 function fitPanels(){
   if(!el('stage').clientWidth)return;
   for(const box of [el('stage'),el('slice').parentElement]){
     let below=0;for(let next=box.nextElementSibling;next;next=next.nextElementSibling)below+=next.offsetHeight;
     box.style.height=Math.max(150,Math.floor(innerHeight-(box.getBoundingClientRect().top+scrollY)-below-14))+'px';
   }
 }
 addEventListener('resize',()=>{if(review?.classic)fitPanels()});
 new ResizeObserver(()=>{if(review?.classic)requestAnimationFrame(fitPanels)}).observe(document.querySelector('.workspace'));
 function resize(){const {clientWidth:w,clientHeight:h}=el('stage');if(!w||!h)return;renderer.setSize(w,h);camera.aspect=w/h;camera.updateProjectionMatrix();draw()}
 resize();reset();new ResizeObserver(resize).observe(el('stage'));el('reset').onclick=reset;
 const bySlice=Array.from({length:nz},()=>[]),contours=new Map();
 const {v,f}=geo.template;
 for(let i=0;i<f.length;i+=3){
   const a=v[3*f[i]+2],b=v[3*f[i+1]+2],c=v[3*f[i+2]+2];
   const first=Math.max(0,Math.ceil(Math.min(a,b,c)/sz));
   const end=Math.min(nz,Math.ceil(Math.max(a,b,c)/sz));
   for(let k=first;k<end;k++)bySlice[k].push(i);
 }
 function templateContour(k){
   if(contours.has(k))return contours.get(k);
   const path=new Path2D(),z=k*sz;
     for(const i of bySlice[k]){let n=0;
       for(let j=0;j<3;j++){let a=3*f[i+j],b=3*f[i+(j+1)%3];if((v[a+2]>z)===(v[b+2]>z))continue;
         let t=(z-v[a+2])/(v[b+2]-v[a+2]),x=(v[a]+t*(v[b]-v[a]))/sx+.5,y=(v[a+1]+t*(v[b+1]-v[a+1]))/sy+.5;
         if(n++)path.lineTo(x,y);else path.moveTo(x,y);}
     }
   contours.set(k,path);return path;
 }
 function renderSlice(){
   if(embedded){draw();return}
   if(slice.width!==Math.round(nx*sx*scale)||slice.height!==Math.round(ny*sy*scale)){slice.width=Math.round(nx*sx*scale);slice.height=Math.round(ny*sy*scale)}
   const k=Number(depth.value),z=k*sz,[lo,hi]=el('window').value.split(',').map(Number);
   const showMask=el('ct-mask').checked;
   const im=bctx.createImageData(nx,ny),off=k*nx*ny;
   for(let i=0;i<nx*ny;i++){let j=4*i;im.data[j]=im.data[j+1]=im.data[j+2]=255*(ct[off+i]-lo)/(hi-lo);im.data[j+3]=255;}
   bctx.putImageData(im,0,0);texture.needsUpdate=true;
   objects.plane.position.z=z;ctx.setTransform(slice.width/nx,0,0,slice.height/ny,0,0);ctx.imageSmoothingEnabled=false;ctx.drawImage(base,0,0);
   ctx.globalAlpha=Number(el('ct-mask-opacity').value)/100;
   for(let i=0;i<nx*ny;i++){const id=labels[off+i];if((id===1&&showMask)||(id===2&&showMask&&checked.uncertain)){
     ctx.fillStyle=id===1?rgb.mask:rgb.uncertain;ctx.fillRect(i%nx,Math.floor(i/nx),1,1);}}
   ctx.globalAlpha=Number(el('ct-template-opacity').value)/100;
   if(el('ct-template').checked){
     const path=templateContour(k);ctx.lineCap='round';
     ctx.strokeStyle='#331b13';ctx.lineWidth=1.65;ctx.stroke(path);
     ctx.strokeStyle=rgb.template;ctx.lineWidth=.95;ctx.stroke(path);
   }
   ctx.globalAlpha=1;
   if(gt.points().length)drawPoints(slice,{width:nx,height:ny},axialPoints(gt.points(),d.spacing,k,gt.depth()),{keepTransform:true,labels:gt.labels()});
   if(checked.lines){ctx.fillStyle=rgb.lines;for(const line of d.lines)for(let j=1;j<line.length;j++){
     let a=line[j-1],b=line[j];if((a[2]>z)===(b[2]>z))continue;let t=(z-a[2])/(b[2]-a[2]);ctx.beginPath();ctx.arc(.5+(a[0]+t*(b[0]-a[0]))/sx,.5+(a[1]+t*(b[1]-a[1]))/sy,1.6,0,2*Math.PI);ctx.fill();}}
   el('position').value=(k+1)+' / '+nz+'   ·   '+(isAxial?(d.origin[2]+d.direction[2][2]*z).toFixed(1)+' mm S':z.toFixed(1)+' mm from crop origin');draw();
 }
 for(const [key,title] of Object.entries(names)){const label=document.createElement('label'),input=document.createElement('input'),dot=document.createElement('i');
   input.id='layer-'+key;input.type='checkbox';input.disabled=!objects[key]||(pointsOnly&&key==='plane');input.checked=!!objects[key]&&checked[key];dot.className='dot';dot.style.background=rgb[key];
   if(objects[key])objects[key].visible=input.checked;
   input.onchange=()=>{checked[key]=objects[key].visible=input.checked;syncMode();renderSlice()};
   label.append(input,dot,['template','mask'].includes(key)?title+' · 3D':title);el('layers').append(label);
 }
 let pending=false;function queue(){if(!pending){pending=true;requestAnimationFrame(()=>{pending=false;renderSlice()})}}
 el('opacity').oninput=()=>{for(const k of ['mask','uncertain'])if(objects[k])objects[k].material.opacity=Number(el('opacity').value)/100;draw()};
 el('mode').onchange=()=>{
   syncMode();
   if(visitFrame)sendVisit('stent-mesh-mode',{scan,mode:el('mode').value});
 };
 syncMode();
 el('ct-mask').disabled=!objects.mask&&!objects.uncertain;
 for(const id of ['ct-template','ct-mask']){
   const toggle=el(id),slider=el(id+'-opacity'),percent=el(id+'-value');
   slider.disabled=toggle.disabled||!toggle.checked;
   toggle.onchange=()=>{slider.disabled=toggle.disabled||!toggle.checked;renderSlice()};
   slider.oninput=()=>{percent.value=slider.value+'%';queue()};
 }
 depth.oninput=()=>{queue();onState()};el('window').onchange=queue;renderSlice();
 function faceSection(){
   if(!embedded)return;
   const s=embedded.section,normal=new T.Vector3(...s.n),vertical=new T.Vector3(...s.v);
   const center=new T.Vector3(...s.center);
   if(normal.dot(camera.position.clone().sub(center))<0)normal.negate();
   controls.target.copy(center);camera.up.copy(vertical).negate();
   const distance=s.width*s.pixelMm*1.5/(2*Math.tan(camera.fov*Math.PI/360)*Math.min(1,camera.aspect));
   camera.position.copy(center).addScaledVector(normal,.92*distance).addScaledVector(vertical,-.4*distance);
   controls.update();draw();
 }
 function setEmbedded(next){
   const prev=embedded;embedded=next;
   const plane=objects.plane;
   if(!next){
     if(prev){plane.material.map=texture;sectionTexture.dispose();sectionTexture=null;textureSize='';
       plane.scale.set(1,1,1);plane.rotation.set(Math.PI,0,0);
       plane.position.set((nx-1)*sx/2,(ny-1)*sy/2,Number(depth.value)*sz);
       el('planeName').textContent=isAxial?'Axial · R → L':'Acquisition plane';}
     return;
   }
   const s=next.section,c=next.canvas;
   slice.width=c.width;slice.height=c.height;ctx.drawImage(c,0,0);
   // WebGL allocates immutable storage per texture size. A perpendicular
   // section can have different dimensions from the native CT or previous field.
   const size=c.width+'x'+c.height;
   if(textureSize!==size){
     sectionTexture?.dispose();sectionTexture=new T.CanvasTexture(c);
     sectionTexture.colorSpace=T.SRGBColorSpace;plane.material.map=sectionTexture;textureSize=size;
   }
   sectionTexture.needsUpdate=true;
   const u=new T.Vector3(...s.u),y=new T.Vector3(...s.v).negate();
   plane.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(u,y,new T.Vector3().crossVectors(u,y)));
   plane.position.fromArray(s.center);plane.scale.set(s.width*s.pixelMm/(nx*sx),s.height*s.pixelMm/(ny*sy),1);
   el('planeName').textContent=el('review-branch').selectedOptions[0].text+' · '+s.arcMm.toFixed(1)+' mm';
   el('position').value=next.name;
   if(!prev){
     if(!pointsOnly){checked.plane=true;plane.visible=true;el('layer-plane').checked=true}
     faceSection();
   }else{
     const delta=new T.Vector3(...s.center).sub(new T.Vector3(...prev.section.center));
     controls.target.add(delta);camera.position.add(delta);controls.update();draw();
   }
 }
 review=createReview({d,ct,labels,geometry:geo.template,setEmbedded,faceSection,gt,onState:()=>onState(),classicSlice:()=>Number(depth.value),
   setClassicSlice:k=>{if(Number(depth.value)!==k){depth.value=k;queue()}},onClassic:mesh=>{
     el('ct-template').checked=mesh;el('ct-mask').checked=!mesh;
     for(const id of ['ct-template','ct-mask'])el(id+'-opacity').disabled=el(id).disabled||!el(id).checked;
     fitPanels();resize();queue();
   }});
 if(visitFrame){
   const toLps=v=>d.direction.map(row=>row.reduce((sum,x,i)=>sum+x*v.getComponent(i),0));
   const fromLps=v=>new T.Vector3(...[0,1,2].map(i=>d.direction.reduce((sum,row,j)=>sum+row[i]*v[j],0)));
   function capture(){
     const state=review.linkState();
     if(state.view==='classic'&&state.scenePlane==='axial'){
       state.camera={offset:toLps(camera.position.clone().sub(controls.target)),up:toLps(camera.up)};
     }
     return state;
   }
   let applying=false,queued=false,last='';
   onState=()=>{
     if(applying||queued)return;
     queued=true;
     requestAnimationFrame(()=>{
       queued=false;
       const state=capture(),json=JSON.stringify(state);
       if(json!==last){last=json;sendVisit('stent-state',{scan,state})}
     });
   };
   controls.addEventListener('change',onState);
   addEventListener('message',event=>{
     if(event.source!==parent||!event.data)return;
     const message=event.data;
     if(message.type==='stent-snapshot'){
       try{
         snapshot().canvas.toBlob(image=>sendVisit('stent-snapshot-result',{scan,id:message.id,image}));
       }catch(error){
         sendVisit('stent-snapshot-result',{scan,id:message.id,error:error.message});
       }
       return;
     }
     if(message.type==='stent-surface-mode'){
       const option=[...el('mode').options].find(option=>option.value===message.mode&&!option.disabled);
       if(option){el('mode').value=option.value;syncMode()}
       return;
     }
     if(message.type==='stent-mesh-peer'){
       peer=message.id?message:null;
       peerOption.hidden=peerOption.disabled=!peer;
       if(peer&&message.active)el('mode').value='follow-up';
       if(!peer&&el('mode').value==='follow-up')el('mode').value=stepColors?'distance':'overlay';
       syncMode();
       return;
     }
     if(message.type==='stent-mesh-request'&&message.id===peer?.id){
       sendVisit('stent-mesh',{scan,id:message.id,mesh:{vertices:geo.template.v,faces:geo.template.f,direction:d.direction}});
       return;
     }
     if(message.type==='stent-mesh-result'&&message.id===peer?.id){
       peer.error=message.error;
       peer.colors=distanceColors(message.values,peer.limit);
       if(el('mode').value==='follow-up')syncMode();
       return;
     }
     if(message.type!=='stent-config')return;
     const {paired,state}=message;
     document.body.toggleAttribute('data-paired',paired);
     if(state){
       applying=true;
       try{
         review.applyLinkState(state);
         if(state.camera&&review.classic&&el('scene-plane').value==='axial'){
           const up=fromLps(state.camera.up),position=fromLps(state.camera.offset).add(controls.target);
           if(camera.up.distanceToSquared(up)>1e-12||camera.position.distanceToSquared(position)>1e-12){
             camera.up.copy(up);camera.position.copy(position);controls.update();draw();
           }
         }
         const applied=capture();
         last=JSON.stringify(applied);
         sendVisit('stent-applied',{scan,state:applied});
       }finally{applying=false}
     }
     review.redraw();
   });
   const state=capture();last=JSON.stringify(state);
   sendVisit('stent-ready',{scan,state,mode:el('mode').value});
 }
 slice.addEventListener('wheel',e=>{e.preventDefault();if(embedded){
   const slider=el('review-depth'),sign=el('review-branch').value==='trunk'?-1:1;
   slider.value=Number(slider.value)+sign*(e.deltaY>0?1:-1);slider.dispatchEvent(new Event('input'));return}
   depth.value=Number(depth.value)+(e.deltaY>0?-1:1);depth.dispatchEvent(new Event('input'))},{passive:false});
 el('reset').onclick=()=>review.classic?reset():review.reset();
 function snapshot(){
   if(!review.classic)return review.snapshot();
   renderSlice();
   const out=document.createElement('canvas');out.width=1800;out.height=1080;const c=out.getContext('2d');
   c.fillStyle='#112329';c.fillRect(0,0,out.width,out.height);c.fillStyle='#fff';c.font='bold 38px sans-serif';c.fillText(scan,44,60);
   c.font='23px sans-serif';c.fillText(pointsOnly?subtitle+'   /   Point view':subtitle,44,98);
   function fit(img,x,y,w,h){const r=Math.min(w/img.width,h/img.height);c.drawImage(img,x+(w-img.width*r)/2,y+(h-img.height*r)/2,img.width*r,img.height*r)}
   const showCT=!document.body.hasAttribute('data-mesh-focus');
   fit(renderer.domElement,12,136,showCT?1040:1776,810);
   if(showCT)fit(slice,1070,136,705,810);
   c.fillStyle='#fff';c.fillText(el('viewdir').textContent,44,956);
   const followUp=el('mode').value==='follow-up'&&peer?.colors;
   if(el('mode').value==='distance'||followUp){
     const grad=c.createLinearGradient(300,0,520,0);ramp.forEach((col,i)=>grad.addColorStop(i/2,'#'+col.getHexString()));
     c.fillStyle=grad;c.fillRect(300,940,220,15);c.fillStyle='#fff';
     c.fillText(el('distance-range').textContent+(followUp?'':' to mask voxel center'),540,956);
     if(followUp)c.fillText(el('distance-description').textContent,44,128,1680);
   }
   if(showCT)c.fillText(el('planeName').textContent+'   '+el('position').value,1070,956);
   function legend(items,startX){
     let x=startX;
     for(const [color,title] of items){
       c.fillStyle=color;c.fillRect(x,1004,14,14);c.fillStyle='#fff';c.fillText(title,x+22,1019);
       x+=c.measureText(title).width+48;
     }
   }
   const shown=Object.keys(names).filter(k=>objects[k]?.visible);
   legend(shown.map(k=>[rgb[k],k==='template'&&(el('mode').value==='distance'||followUp)?'Distance map':names[k]]),44);
   const sliceLegend=[];
   if(embedded)sliceLegend.push([el('review-source').value==='mesh'?rgb.template:rgb.mask,embedded.name+' '+Math.round(embedded.alpha*100)+'%']);
   if(!embedded&&el('ct-template').checked)sliceLegend.push([rgb.template,'Template '+el('ct-template-opacity').value+'%']);
   if(!embedded&&el('ct-mask').checked)sliceLegend.push([rgb.mask,'Step 05 mask '+el('ct-mask-opacity').value+'%']);
   if(showCT)legend(sliceLegend,1070);
   if(gt.points().length){c.fillStyle='#ffe066';c.font='20px sans-serif';c.fillText(gt.summary(),44,978)}
   c.fillStyle='#b4c8ca';c.font='18px sans-serif';c.fillText('CT window '+el('window').value.replace(',', ' to ')+' HU    ·    3D mask opacity '+el('opacity').value+'%    ·    '+d.source,44,1056);
   return {canvas:out,filename:[scan,run,step,'review.png'].join('_')};
 }
 el('snapshot').onclick=()=>{
   const {canvas,filename}=snapshot();
   const a=document.createElement('a');a.download=filename;a.href=canvas.toDataURL();a.click();
 };
}
start().then(()=>{el('loading').hidden=true}).catch(err=>{
 el('loading').textContent='Could not open the preview: '+err.message;
 if(visitFrame)sendVisit('stent-error',{message:err.message});
 console.error(err);
});
