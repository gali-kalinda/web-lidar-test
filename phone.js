// Phone test: camera frames -> depth model -> metric points (phone pitch from the motion sensor, a set
// phone height, the floor as the reference) -> floor / wall / ceiling / furniture over the camera picture,
// and the distance at the crosshair.
import * as THREE from 'three';
import {pipeline, env, RawImage} from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.js';
import {rays, sampler, fitScale, reconstruct, COLOR} from './recon.js';

// The model and the runtime come from public CDNs (the page's own link is slow): Hugging Face, or its
// mirror hf-mirror.com where huggingface.co does not open.
env.allowRemoteModels = true; env.allowLocalModels = false;
env.backends.onnx.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.0-dev.20260914-8d85527a0/dist/';
const MODEL = 'onnx-community/depth-anything-v2-small';
// Hugging Face, or its mirror hf-mirror.com where huggingface.co does not open (checked with a quick request).
async function pickHost(choice) {
  if (choice !== 'auto') return choice;
  for (const h of ['https://huggingface.co/', 'https://hf-mirror.com/']) {
    try { const c = new AbortController(), t = setTimeout(() => c.abort(), 5000);
      const r = await fetch(h + 'onnx-community/depth-anything-v2-small/resolve/main/config.json', {signal: c.signal}); clearTimeout(t);
      if (r.ok) return h; } catch {}
  }
  return 'https://hf-mirror.com/';
}


const $ = id => document.getElementById(id);
const logEl = $('log'), big = $('big'), out = $('out'), og = out.getContext('2d');
const log = t => { logEl.textContent = t + '\n' + logEl.textContent.slice(0, 3000); };
for (const [id, unit, f] of [['h', ' m', v => (+v).toFixed(2)], ['fov', '°', v => v]]) $(id).oninput = () => { $(id + 'v').textContent = f($(id).value) + unit; };

const STEP = 6;
let model = null, modelKey = '';
async function loadModel() {
  const dtype = $('dtype').value, device = navigator.gpu ? 'webgpu' : 'wasm';
  big.textContent = '连接模型服务器…';
  const host = await pickHost($('host').value);
  if (model && modelKey === dtype + device + host) return model;
  env.remoteHost = host;
  big.textContent = '下载模型中…';
  const t = performance.now();
  model = await pipeline('depth-estimation', MODEL, {device, dtype,
    progress_callback: p => { if (p.status === 'progress' && p.total) big.textContent = `下载模型 ${Math.round(p.loaded / 1e6)}/${Math.round(p.total / 1e6)} MB`; }});
  modelKey = dtype + device + host;
  log(`模型来源 ${host}`);
  log(`模型 ${dtype} 在 ${device} 上，加载 ${((performance.now() - t) / 1000).toFixed(1)} s${device === 'wasm' ? '（这台手机没有 WebGPU，会很慢）' : ''}`);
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

function paint(frame, W, H, rec) {
  out.width = W; out.height = H;
  og.drawImage(frame, 0, 0, W, H);
  if (!rec) return;
  rec.cls.forEach((c, k) => {
    if (!c) return; const [r, g, b] = COLOR[c];
    og.fillStyle = `rgba(${r},${g},${b},.45)`; og.fillRect((k % rec.gw) * STEP, (k / rec.gw | 0) * STEP, STEP, STEP);
  });
}

async function analyse(frame, W, H, pitch) {
  const t0 = performance.now();
  const res = await model(RawImage.fromCanvas(frame));
  const t1 = performance.now();
  const cam = cameraFor(W, H, pitch), disp = sampler(res.predicted_depth);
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

// ----- live camera -----
let running = false;
$('go').onclick = async () => {
  if (running) { running = false; $('go').textContent = '开始（摄像头）'; return; }
  try {
    if (typeof DeviceOrientationEvent !== 'undefined' && DeviceOrientationEvent.requestPermission) await DeviceOrientationEvent.requestPermission().catch(() => {});
    const stream = await navigator.mediaDevices.getUserMedia({video: {facingMode: 'environment', width: {ideal: 640}, height: {ideal: 480}}, audio: false});
    const video = document.createElement('video'); video.playsInline = true; video.muted = true; video.srcObject = stream; await video.play();
    await loadModel();
    $('intro').style.display = 'none'; $('cross').style.display = 'block';
    running = true; $('go').textContent = '停止';
    const work = document.createElement('canvas');
    const times = [];
    while (running) {
      const vw = video.videoWidth, vh = video.videoHeight, s = Math.min(1, 360 / Math.min(vw, vh));
      const W = Math.round(vw * s), H = Math.round(vh * s); work.width = W; work.height = H;
      work.getContext('2d').drawImage(video, 0, 0, W, H);
      const pitch = beta === null ? 0 : beta - 90;
      const r = await analyse(work, W, H, pitch);
      paint(work, W, H, r.rec);
      times.push(r.ms.model); if (times.length > 10) times.shift();
      const avg = times.reduce((a, b) => a + b, 0) / times.length;
      big.textContent = r.ahead ? `准星处 ${r.ahead.toFixed(2)} m` : (r.scale ? '' : '对准地板一些');
      const ceil = r.rec?.ceilingY != null ? `，天花板高 ${r.rec.ceilingY.toFixed(2)} m` : '';
      log(`模型 ${r.ms.model.toFixed(0)} ms（近10帧平均 ${avg.toFixed(0)}），几何 ${r.ms.geometry.toFixed(0)} ms；俯仰 ${pitch.toFixed(0)}°${beta === null ? '（没有陀螺仪数据，按水平算）' : ''}；墙 ${r.rec?.walls.length ?? 0} 面${ceil}；地板吻合 ${r.scale ? Math.round(r.scale.inliers / r.scale.candidates * 100) : 0}%`);
    }
    stream.getTracks().forEach(t => t.stop());
  } catch (e) { running = false; log('出错：' + (e.message || e)); big.textContent = ''; }
};

// ----- speed only: the room photo, five runs -----
$('bench').onclick = async () => {
  try {
    await loadModel();
    const im = new Image(); im.src = './img/classic.jpg'; await im.decode();
    const W = 480, H = 360, c = document.createElement('canvas'); c.width = W; c.height = H;
    const g = c.getContext('2d'), s = Math.max(W / im.width, H / im.height); g.drawImage(im, (W - im.width * s) / 2, (H - im.height * s) / 2, im.width * s, im.height * s);
    const ms = [];
    let r;
    for (let i = 0; i < 5; i++) { big.textContent = `测速 ${i + 1}/5`; r = await analyse(c, W, H, -32); ms.push(r.ms.model); }
    paint(c, W, H, r.rec); big.textContent = '';
    log(`测速（${$('dtype').value}，${navigator.gpu ? 'WebGPU' : 'WASM'}）：${ms.map(x => x.toFixed(0)).join(', ')} ms（第一次含预热）`);
  } catch (e) { log('出错：' + (e.message || e)); big.textContent = ''; }
};
log(navigator.gpu ? '这台设备支持 WebGPU。' : '这台设备不支持 WebGPU：只能用 WASM，会很慢。');
