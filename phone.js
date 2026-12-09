// Phone test: camera frames -> depth model -> metric points (phone pitch from the motion sensor, a set
// phone height, the floor as the reference) -> floor / wall / ceiling / furniture over the camera picture,
// and the distance at the crosshair.
import * as THREE from 'three';
import {Tensor} from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.js';
import {rays, sampler, fitScale, reconstruct, COLOR} from './recon.js';
import {loadDepth} from './loader.js';

const $ = id => document.getElementById(id);
const logEl = $('log'), big = $('big'), out = $('out'), og = out.getContext('2d');
const log = t => { logEl.textContent = t + '\n' + logEl.textContent.slice(0, 3000); };
for (const [id, unit, f] of [['h', ' m', v => (+v).toFixed(2)], ['fov', '°', v => v]]) $(id).oninput = () => { $(id + 'v').textContent = f($(id).value) + unit; };

const STEP = 6;
let model = null, modelKey = '';
async function loadModel() {
  const dtype = $('dtype').value, choice = $('host').value;
  let device = navigator.gpu ? 'webgpu' : 'wasm';
  if (model && modelKey === dtype + choice) return model;
  const t = performance.now(), report = text => { big.textContent = text; log(text); };
  let got;
  try { got = await loadDepth({dtype, device, choice, report}); }
  catch (e) {
    if (device !== 'webgpu' || !/gpu/i.test(e.message)) throw e;
    device = 'wasm'; report('WebGPU 跑不了这个模型，改用 WASM（慢）…');
    got = await loadDepth({dtype, device, choice, report});
  }
  model = got.model; modelKey = dtype + choice;
  log(`模型 ${dtype} 来自 ${got.source}，在 ${device} 上，加载 ${((performance.now() - t) / 1000).toFixed(1)} s${device === 'wasm' ? '（没有 WebGPU，会很慢）' : ''}`);
  big.textContent = '';
  return model;
}

// ----- motion sensor: the phone's pitch (portrait, rear camera): beta 90 = upright = looking level -----
let beta = null;
addEventListener('deviceorientation', e => { if (e.beta !== null) beta = e.beta; });

function cameraFor(W, H, pitchDeg) {
  const cam = new THREE.PerspectiveCamera(+$('fov').value, W / H, .05, 30);
  cam.position.set(0, +$('h').value, 0);
  cam.rotation.order = 'YXZ'; cam.rotation.set(THREE.MathUtils.degToRad(pitchDeg), 0, 0);
  cam.updateMatrixWorld(); cam.updateProjectionMatrix();
  return cam;
}

// The overlay: only the classes (the live camera shows under it), or the frame too (speed test).
function paint(W, H, rec, frame = null) {
  out.width = W; out.height = H;
  og.clearRect(0, 0, W, H);
  if (frame) og.drawImage(frame, 0, 0, W, H);
  if (!rec) return;
  rec.cls.forEach((c, k) => {
    if (!c) return; const [r, g, b] = COLOR[c];
    og.fillStyle = `rgba(${r},${g},${b},.45)`; og.fillRect((k % rec.gw) * STEP, (k / rec.gw | 0) * STEP, STEP, STEP);
  });
}

// The model is fed a small picture straight away (sides multiples of 14, as it wants), skipping the
// pipeline's resize to 518 px: at that size an iPhone's tab crashed after a few seconds. Input and output are freed
// every frame.
const MEAN = [.485, .456, .406], STD = [.229, .224, .225];
let pixels = null;
async function depthOf(frame, W, H) {
  const data = frame.getContext('2d', {willReadFrequently: true}).getImageData(0, 0, W, H).data, n = W * H;
  if (!pixels || pixels.length !== 3 * n) pixels = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) pixels[c * n + i] = (data[i * 4 + c] / 255 - MEAN[c]) / STD[c];
  const input = new Tensor('float32', pixels, [1, 3, H, W]);
  const {predicted_depth} = await model.model({pixel_values: input});
  const [h, w] = predicted_depth.dims.slice(-2), copy = {dims: [h, w], data: Float32Array.from(predicted_depth.data)};
  predicted_depth.dispose?.(); input.dispose?.();
  return copy;
}
// The picture's size for the model: the long side `long` px, both sides multiples of 14.
function modelSize(vw, vh, long) {
  const r14 = x => Math.max(14, Math.round(x / 14) * 14);
  return vh >= vw ? [r14(long * vw / vh), r14(long)] : [r14(long), r14(long * vh / vw)];
}

async function analyse(frame, W, H, pitch) {
  const t0 = performance.now();
  const depth = await depthOf(frame, W, H);
  const t1 = performance.now();
  const cam = cameraFor(W, H, pitch), disp = sampler(depth);
  const samples = rays(cam, W, H, STEP); for (const s of samples) s.disp = disp(s.u / W, s.v / H);
  const scale = fitScale(samples, cam, 0);
  const rec = scale && reconstruct(samples, cam, scale, 0, W, H, STEP, {floorTol: .08});
  const t2 = performance.now();
  let ahead = null;
  if (rec) {   // distance at the crosshair: median of the 3x3 samples around the centre
    const ci = rec.gw >> 1, cj = rec.gh >> 1, ds = [];
    for (let j = cj - 1; j <= cj + 1; j++) for (let i = ci - 1; i <= ci + 1; i++) { const p = rec.pts[j * rec.gw + i]; if (p) ds.push(p.distanceTo(cam.position)); }
    ds.sort((a, b) => a - b); ahead = ds.length ? ds[ds.length >> 1] : null;
  }
  return {rec, scale, ahead, ms: {model: t1 - t0, geometry: t2 - t1}};
}

// ----- live camera: the video plays on its own; a frame is analysed, then a pause, then the next -----
let running = false;
const pause = ms => new Promise(r => setTimeout(r, ms));
$('go').onclick = async () => {
  if (running) { running = false; $('go').textContent = '开始（摄像头）'; return; }
  let stream = null;
  try {
    if (typeof DeviceOrientationEvent !== 'undefined' && DeviceOrientationEvent.requestPermission) await DeviceOrientationEvent.requestPermission().catch(() => {});
    stream = await navigator.mediaDevices.getUserMedia({video: {facingMode: 'environment', width: {ideal: 640}, height: {ideal: 480}}, audio: false});
    const video = $('vid'); video.srcObject = stream; await video.play();
    await loadModel();
    $('intro').style.display = 'none'; $('cross').style.display = 'block'; $('stage').classList.add('live');
    running = true; $('go').textContent = '停止';
    const work = document.createElement('canvas');
    const times = [];
    while (running) {
      const started = performance.now();
      const [W, H] = modelSize(video.videoWidth, video.videoHeight, +$('res').value);
      if (work.width !== W || work.height !== H) { work.width = W; work.height = H; }
      work.getContext('2d', {willReadFrequently: true}).drawImage(video, 0, 0, W, H);
      const pitch = beta === null ? 0 : beta - 90;
      const r = await analyse(work, W, H, pitch);
      if (!running) break;
      paint(W, H, r.rec);
      times.push(r.ms.model); if (times.length > 10) times.shift();
      const avg = times.reduce((a, b) => a + b, 0) / times.length;
      big.textContent = r.ahead ? `准星处 ${r.ahead.toFixed(2)} m` : (r.scale ? '' : '对准地板一些');
      const ceil = r.rec?.ceilingY != null ? `，天花板高 ${r.rec.ceilingY.toFixed(2)} m` : '';
      log(`${W}×${H}：模型 ${r.ms.model.toFixed(0)} ms（近10帧平均 ${avg.toFixed(0)}），几何 ${r.ms.geometry.toFixed(0)} ms；俯仰 ${pitch.toFixed(0)}°${beta === null ? '（没有陀螺仪数据，按水平算）' : ''}；墙 ${r.rec?.walls.length ?? 0} 面${ceil}；地板吻合 ${r.scale ? Math.round(r.scale.inliers / r.scale.candidates * 100) : 0}%`);
      // rest between frames: at least the set gap, and as long as the frame took, so the phone keeps up
      await pause(Math.max(+$('gap').value, performance.now() - started));
    }
  } catch (e) { running = false; log('出错：' + (e.message || e)); big.textContent = ''; }
  stream?.getTracks().forEach(t => t.stop());
  $('stage').classList.remove('live'); $('go').textContent = '开始（摄像头）';
};

// ----- speed only: the room photo, five runs -----
$('bench').onclick = async () => {
  try {
    await loadModel();
    const im = new Image(); im.src = './img/classic.jpg'; await im.decode();
    const [W, H] = modelSize(4, 3, +$('res').value), c = document.createElement('canvas'); c.width = W; c.height = H;
    const g = c.getContext('2d', {willReadFrequently: true}), s = Math.max(W / im.width, H / im.height); g.drawImage(im, (W - im.width * s) / 2, (H - im.height * s) / 2, im.width * s, im.height * s);
    const ms = [];
    let r;
    for (let i = 0; i < 5; i++) { big.textContent = `测速 ${i + 1}/5`; r = await analyse(c, W, H, -32); ms.push(r.ms.model); await pause(100); }
    paint(W, H, r.rec, c); big.textContent = '';
    log(`测速 ${W}×${H}（${$('dtype').value}，${navigator.gpu ? 'WebGPU' : 'WASM'}）：${ms.map(x => x.toFixed(0)).join(', ')} ms（第一次含预热）`);
  } catch (e) { log('出错：' + (e.message || e)); big.textContent = ''; }
};
log(navigator.gpu ? '这台设备支持 WebGPU。' : '这台设备不支持 WebGPU：只能用 WASM，会很慢。');
