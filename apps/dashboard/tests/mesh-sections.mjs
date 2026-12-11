import assert from 'node:assert/strict';
import {MeshSections} from '../mesh-sections.js';

// A tilted triangle cuts z=0 along a line crossing the angular seam at radius 10 mm.
const frame={center:[0,0,0],u:[1,0,0],v:[0,1,0],n:[0,0,1]};
const mesh=new MeshSections([10,-2,-1,10,2,-1,10,0,1],[0,1,2]);
const hits=[];mesh.cut(frame,14,(...s)=>hits.push(s));assert.equal(hits.length,1);
assert(hits[0][0]===10&&hits[0][2]===10);
assert.deepEqual([hits[0][1],hits[0][3]].sort((a,b)=>a-b),[-1,1]);
const wall=(radius,band)=>mesh.wall({width:360,height:1,frames:[frame],radiiMm:[radius],bandMm:band});
const trace=wall(10,1);
assert(trace[359]&&trace[0]&&trace[1]);assert(!trace[90]&&!trace[180]);
assert.equal(wall(12,1).reduce((a,b)=>a+b),0);
// The endpoints lie beyond the band, but its interior intersects both sides of the annulus.
const long=new MeshSections([1,-20,-1,1,20,-1,1,0,1],[0,1,2]);
const clipped=long.wall({width:360,height:1,frames:[frame],radiiMm:[5],bandMm:1});
assert(clipped[78]&&clipped[282]);assert(!clipped[0]&&!clipped[180]);
const off={...frame,center:[0,0,4]};mesh.cut(off,20,()=>assert.fail('Triangle outside section'));
console.log('Passed registered triangle section, seam and radial clipping checks.');
