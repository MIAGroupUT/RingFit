// Dashboard's own copy of gt_annotation_app/static/analysis.js (copied 2026-11-25). Changes are not synced between the two.
// Crop coordinates are x, y, z. Flat arrays have x as their fastest axis.
export function coordinates(i, [nx, ny]) {
  return [i % nx, Math.floor(i / nx) % ny, Math.floor(i / (nx * ny))];
}
export function indexOf(point, size) {
  if (!point || point.length !== 3) return -1;
  const [x,y,z] = point.map(Math.round);
  if (![x,y,z].every(Number.isFinite) || x < 0 || x >= size[0] || y < 0 || y >= size[1] || z < 0 || z >= size[2]) return -1;
  return x + size[0] * (y + size[1] * z);
}

// The callback claims a voxel when first visited, so each is queued once.
export function flood(seed, size, claim, limit = Infinity) {
  if (seed < 0 || !claim(seed)) return {indices: [], capped: false};
  const [nx,ny,nz] = size, plane = nx * ny;
  const indices = [seed];
  for (let head = 0; head < indices.length; head++) {
    const [x,y,z] = coordinates(indices[head], size);
    for (let k = Math.max(0,z-1); k <= Math.min(nz-1,z+1); k++) {
      for (let j = Math.max(0,y-1); j <= Math.min(ny-1,y+1); j++) {
        const row = k * plane + j * nx;
        for (let a = Math.max(0,x-1); a <= Math.min(nx-1,x+1); a++) {
          if (!claim(row+a)) continue;
          if (indices.length >= limit) return {indices, capped: true};
          indices.push(row+a);
        }
      }
    }
  }
  return {indices, capped: false};
}

function squaredDistance(a,b) {
  return (a[0]-b[0])**2 + (a[1]-b[1])**2 + (a[2]-b[2])**2;
}
function tree(samples, depth = 0) {
  if (!samples.length) return null;
  const axis = depth % 3;
  samples.sort((a,b) => a.point[axis] - b.point[axis]);
  const mid = samples.length >> 1;
  return {axis, sample: samples[mid], left: tree(samples.slice(0,mid),depth+1), right: tree(samples.slice(mid+1),depth+1)};
}
function nearest(root, point) {
  const best = {sample: null, d2: Infinity};
  function visit(node) {
    if (!node) return;
    const d = squaredDistance(point, node.sample.point);
    if (d < best.d2) {
      best.d2 = d;
      best.sample = node.sample;
    }
    const delta = point[node.axis] - node.sample.point[node.axis];
    visit(delta < 0 ? node.left : node.right);
    if (delta * delta <= best.d2) visit(delta < 0 ? node.right : node.left);
  }
  visit(root);
  return best;
}

export class Centerlines {
  constructor(lines, markers, spacing) {
    this.spacing = spacing;
    this.samples = {};
    this.ends = {};
    for (const leg of ['trunk','left','right']) {
      let arc = 0;
      const branch = [];
      for (const xyz of lines[leg] || []) {
        const point = this.mm(xyz);
        if (branch.length) arc += Math.sqrt(squaredDistance(point,branch[branch.length-1].point));
        branch.push({point, arc, leg});
      }
      this.samples[leg] = branch;
    }
    this.root = tree(Object.values(this.samples).flat());
    for (const leg of ['left','right']) {
      const marker = [6,7].map(t => markers.find(m => m.leg === leg && Number(m.type) === t)).find(Boolean);
      if (marker && this.samples[leg].length) this.ends[leg] = this.position(leg,marker.point);
    }
  }
  mm(xyz) { return xyz.map((x,k) => x * this.spacing[k]); }
  classify(xyz) { return nearest(this.root, this.mm(xyz)); }
  position(leg, xyz) {
    const samples = this.samples[leg];
    if (!samples?.length) throw Error('No centerline available for the selected leg.');
    const p = this.mm(xyz);
    let best = samples[0], d = Infinity;
    for (const sample of samples) {
      const ds = squaredDistance(sample.point,p);
      if (ds < d) { d = ds; best = sample; }
    }
    return best.arc;
  }
}

export function isolated(component, all, size, spacing) {
  const members = new Set(component);
  const radius = spacing.map(s => Math.floor(3 / s));
  for (const voxel of component) {
    const [x,y,z] = coordinates(voxel,size);
    for (let dz=-radius[2]; dz<=radius[2]; dz++) {
      for (let dy=-radius[1]; dy<=radius[1]; dy++) {
        for (let dx=-radius[0]; dx<=radius[0]; dx++) {
          if ((dx*spacing[0])**2 + (dy*spacing[1])**2 + (dz*spacing[2])**2 > 9) continue;
          const i = indexOf([x+dx,y+dy,z+dz],size);
          if (all.has(i) && !members.has(i)) return false;
        }
      }
    }
  }
  return true;
}
function isSuspicious(component, all, data, centerlines) {
  const {size, spacing} = data;
  if (component.length <= 3 && isolated(component,all,size,spacing)) return true;
  const min = [Infinity,Infinity,Infinity], max = [-1,-1,-1];
  let allFar = !!centerlines.root, allDistal = true;
  for (const i of component) {
    const p = coordinates(i,size);
    for (let k=0; k<3; k++) { min[k] = Math.min(min[k],p[k]); max[k] = Math.max(max[k],p[k]); }
    if (allFar || allDistal) {
      const {sample,d2} = centerlines.classify(p);
      allFar &&= d2 > 25**2;
      allDistal &&= !!sample && sample.arc > (centerlines.ends[sample.leg] ?? Infinity);
    }
  }
  const ext = max.map((n,k) => n-min[k]+1);
  const compact = component.length >= 160 && ext.every((n,k) => n*spacing[k] >= 3)
    && component.length >= .4 * ext[0] * ext[1] * ext[2];
  return allFar || allDistal || compact;
}

export function components(indices, data, centerlines = null) {
  const remaining = new Set(indices), flagged = [];
  const all = centerlines ? new Set(indices) : null;
  let count = 0, suspiciousCount = 0;
  for (const i of remaining) {
    const component = flood(i,data.size,j => remaining.delete(j)).indices;
    count++;
    if (centerlines && isSuspicious(component,all,data,centerlines)) {
      suspiciousCount++;
      for (const j of component) flagged.push(j);
    }
  }
  return {count,suspiciousCount,flagged: Uint32Array.from(flagged)};
}

// Exact Euclidean dilation in millimetres. Each ellipsoid contributes one interval
// per intersecting voxel row. Prefix sums avoid walking every overlapping sphere.
export function candidateField(indices, data, threshold, radius, ignored = []) {
  const {size:[nx,ny,nz], spacing:[sx,sy,sz], ct} = data;
  const n = ct.length;
  const labels = new Int32Array(n);
  const spans = [];
  const rz = Math.floor(radius/sz), ry = Math.floor(radius/sy);
  for (let dz=-rz; dz<=rz; dz++) {
    for (let dy=-ry; dy<=ry; dy++) {
      const remaining = radius**2 - (dz*sz)**2 - (dy*sy)**2;
      if (remaining >= 0) spans.push([dz,dy,Math.floor(Math.sqrt(remaining)/sx)]);
    }
  }
  for (const i of indices) {
    const [x,y,z] = coordinates(i,data.size);
    for (const [dz,dy,r] of spans) {
      const k=z+dz, j=y+dy;
      if (k<0 || k>=nz || j<0 || j>=ny) continue;
      const row = (k*ny+j)*nx;
      labels[row+Math.max(0,x-r)]++;
      if (x+r+1<nx) labels[row+x+r+1]--;
    }
  }
  for (let row=0; row<n; row+=nx) {
    let overlaps = 0;
    for (let i=row; i<row+nx; i++) {
      overlaps += labels[i];
      labels[i] = overlaps && ct[i] > threshold ? -1 : 0;
    }
  }
  for (const i of indices) labels[i] = 0;
  for (const i of ignored) labels[i] = 0;
  return labels;
}

export function findCandidates(indices, data, threshold, radius, ignored = []) {
  const labels = candidateField(indices,data,threshold,radius,ignored);
  let count = 0;
  for (let i=0; i<labels.length; i++) {
    if (labels[i] !== -1) continue;
    count++;
    flood(i,data.size,j => {
      if (labels[j] !== -1) return false;
      labels[j] = count;
      return true;
    });
  }
  return {labels,count};
}
