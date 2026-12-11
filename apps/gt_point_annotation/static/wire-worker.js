import {buildWireGeometry} from './wire-geometry.js';
self.onmessage=({data})=>{
  try {
    const geometry=buildWireGeometry(data);
    self.postMessage({id:data.id,...geometry},Object.values(geometry).map(array=>array.buffer));
  } catch (error) {
    self.postMessage({id:data.id,error:error.message});
  }
};
