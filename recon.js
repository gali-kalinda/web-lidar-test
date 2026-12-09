// Depth (relative, from the model) + a known camera pose and floor -> metric points, classes, walls.
import * as THREE from 'https://cdn.jsdelivr.net/npm/three@0.173.0/build/three.module.js';

export const CLASS = {none: 0, floor: 1, wall: 2, ceiling: 3, furniture: 4};
export const COLOR = [[0, 0, 0], [92, 178, 209], [255, 200, 87], [180, 120, 255], [120, 220, 120]];

// The camera ray through each sampled pixel: world direction and camera-space depth per metre of ray.
export function rays(cam, W, H, step) {
  const out = [], inv = cam.projectionMatrixInverse, rot = new THREE.Matrix4().extractRotation(cam.matrixWorld);
  for (let v = step / 2; v < H; v += step) for (let u = step / 2; u < W; u += step) {
    const p = new THREE.Vector3(u / W * 2 - 1, -(v / H * 2 - 1), .5).applyMatrix4(inv);
    const zPerT = -p.z / p.length();
    out.push({u, v, d: p.normalize().applyMatrix4(rot), zPerT});
  }
  return out;
}
export function sampler(t) {
  const [h, w] = t.dims.slice(-2), a = t.data;
  return (x, y) => {
    const fx = Math.min(w - 1.001, Math.max(0, x * w - .5)), fy = Math.min(h - 1.001, Math.max(0, y * h - .5));
    const i = Math.floor(fx), j = Math.floor(fy), s = fx - i, r = fy - j;
    return (a[j * w + i] * (1 - s) + a[j * w + i + 1] * s) * (1 - r) + (a[(j + 1) * w + i] * (1 - s) + a[(j + 1) * w + i + 1] * s) * r;
  };
}
// 1/z = a*disp + b, fitted on the pixels whose ray meets the known floor (RANSAC, then least squares).
export function fitScale(samples, cam, floorY) {
  const cand = [];
  for (const s of samples) if (s.d.y < -.05) {
    const t = (floorY - cam.position.y) / s.d.y; if (t > 0 && t < 12) cand.push({disp: s.disp, iz: 1 / (t * s.zPerT)});
  }
  if (cand.length < 50) return null;
  let best = null, bestN = 0;
  for (let k = 0; k < 300; k++) {
    const p = cand[Math.random() * cand.length | 0], q = cand[Math.random() * cand.length | 0];
    if (Math.abs(p.disp - q.disp) < 1e-3) continue;
    const a = (p.iz - q.iz) / (p.disp - q.disp), b = p.iz - a * p.disp; if (a <= 0) continue;
    let n = 0; for (const c of cand) if (Math.abs((a * c.disp + b) / c.iz - 1) < .05) n++;
    if (n > bestN) { bestN = n; best = {a, b}; }
  }
  if (!best) return null;
  let sx = 0, sy = 0, sxx = 0, sxy = 0, n = 0;
  for (const c of cand) if (Math.abs((best.a * c.disp + best.b) / c.iz - 1) < .05) { sx += c.disp; sy += c.iz; sxx += c.disp * c.disp; sxy += c.disp * c.iz; n++; }
  const a = (n * sxy - sx * sy) / (n * sxx - sx * sx), b = (sy - a * sx) / n;
  return a > 0 ? {a, b, inliers: n, candidates: cand.length} : null;
}
export function reconstruct(samples, cam, scale, floorY, W, H, step, {floorTol = .06} = {}) {
  const gw = Math.ceil((W - step / 2) / step), gh = Math.ceil((H - step / 2) / step);
  const pts = samples.map(s => {
    const iz = scale.a * s.disp + scale.b; if (iz <= .02) return null;
    const t = 1 / iz / s.zPerT; return t > 15 ? null : cam.position.clone().addScaledVector(s.d, t);
  });
  const at = (i, j) => (i >= 0 && j >= 0 && i < gw && j < gh) ? pts[j * gw + i] : null;
  const normals = pts.map((p, k) => {
    if (!p) return null; const i = k % gw, j = k / gw | 0;
    const a = at(i - 2, j), b = at(i + 2, j), c = at(i, j - 2), d = at(i, j + 2); if (!a || !b || !c || !d) return null;
    const dx = b.clone().sub(a), dy = d.clone().sub(c), r = p.distanceTo(cam.position);
    if (dx.length() > .12 * r || dy.length() > .12 * r) return null;
    const n = dx.cross(dy).normalize(); if (n.dot(cam.position.clone().sub(p)) < 0) n.negate(); return n;
  });
  const downs = pts.filter((p, k) => p && normals[k] && normals[k].y < -.85).map(p => p.y).sort((x, y) => x - y);
  const ceilingY = downs.length > 30 ? downs[Math.floor(downs.length * .5)] : null;
  const vert = []; pts.forEach((p, k) => { if (p && normals[k] && Math.abs(normals[k].y) < .25 && p.y > floorY + .9) vert.push({p, n: normals[k], k}); });
  const walls = []; let left = vert.slice(); const minPts = Math.max(40, vert.length * .08);
  for (let w = 0; w < 5 && left.length > minPts; w++) {
    let best = null, bestIn = [];
    for (let it = 0; it < 200; it++) {
      const s = left[Math.random() * left.length | 0], l = Math.hypot(s.n.x, s.n.z); if (l < .5) continue;
      const ux = s.n.x / l, uz = s.n.z / l, c = ux * s.p.x + uz * s.p.z;
      const inl = left.filter(o => Math.abs(ux * o.p.x + uz * o.p.z - c) < .06 && Math.abs(o.n.x * ux + o.n.z * uz) > .8);
      if (inl.length > bestIn.length) { bestIn = inl; best = {ux, uz}; }
    }
    if (bestIn.length < minPts) break;
    const offs = bestIn.map(o => best.ux * o.p.x + best.uz * o.p.z).sort((x, y) => x - y), c = offs[offs.length >> 1];
    // the same wall found twice (a second, slightly turned fit of it) is merged into the first
    const twin = walls.find(w => w.nx * best.ux + w.nz * best.uz > .97 && Math.abs(w.c - c) < .15);
    if (twin) twin.points += bestIn.length;
    else walls.push({nx: best.ux, nz: best.uz, c, points: bestIn.length});
    const used = new Set(bestIn.map(o => o.k)); left = left.filter(o => !used.has(o.k));
  }
  const onWall = p => walls.some(w => Math.abs(w.nx * p.x + w.nz * p.z - w.c) < .08);
  const cls = pts.map((p, k) => {
    if (!p) return CLASS.none; const n = normals[k];
    if (Math.abs(p.y - floorY) < floorTol && (!n || n.y > .75)) return CLASS.floor;
    if (ceilingY !== null && Math.abs(p.y - ceilingY) < .12 && (!n || n.y < -.75)) return CLASS.ceiling;
    if (onWall(p) && (!n || Math.abs(n.y) < .5)) return CLASS.wall;
    return n ? CLASS.furniture : CLASS.none;
  });
  return {pts, normals, cls, walls, ceilingY, gw, gh};
}
