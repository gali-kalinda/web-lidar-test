// Loads the depth model from the first source that works on this network. In mainland China
// huggingface.co (and hf-mirror.com, which sends large files back to it) does not open, so the model
// is also kept in this repo: through jsDelivr (fast in China; files up to 20 MB, so the small model
// only) and through GitHub Pages itself.
import {pipeline, env} from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.js';

env.allowRemoteModels = true; env.allowLocalModels = false;
env.backends.onnx.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.0-dev.20260914-8d85527a0/dist/';

const REPO_COMMIT = 'b545063dbdf3439220429ff5690d44d6e90b24d8';
export const SOURCES = {
  jsdelivr: {label: 'jsDelivr', host: `https://cdn.jsdelivr.net/gh/gali-kalinda/web-lidar-test@${REPO_COMMIT}/models/`, template: '{model}/', model: 'depth-anything-v2-small', maxDtype: 'q4f16'},
  pages: {label: 'GitHub Pages', host: new URL('./models/', location.href).href, template: '{model}/', model: 'depth-anything-v2-small'},
  hf: {label: 'Hugging Face', host: 'https://huggingface.co/', template: '{model}/resolve/{revision}/', model: 'onnx-community/depth-anything-v2-small', revision: 'main'},
};

/**
 * The depth pipeline, from `choice` ('auto' tries jsDelivr, GitHub Pages, Hugging Face in turn).
 * report(text) gets progress lines.
 */
export async function loadDepth({dtype, device, choice = 'auto', report = () => {}}) {
  const order = choice === 'auto' ? ['jsdelivr', 'pages', 'hf'] : [choice];
  const errors = [];
  for (const key of order) {
    const src = SOURCES[key];
    if (src.maxDtype && src.maxDtype !== dtype) continue;
    env.remoteHost = src.host; env.remotePathTemplate = src.template;
    report(`从 ${src.label} 加载模型…`);
    try {
      // revision only keys the runtime's caches apart per source (it is not in our sources' URLs)
      const model = await pipeline('depth-estimation', src.model, {device, dtype, revision: src.revision || key,
        progress_callback: p => { if (p.status === 'progress' && p.total && p.total > 1e6) report(`从 ${src.label} 下载 ${Math.round(p.loaded / 1e6)}/${Math.round(p.total / 1e6)} MB`); }});
      return {model, source: src.label};
    } catch (e) {
      errors.push(`${src.label}: ${e.message || e}`);
      report(`${src.label} 不行（${e.message || e}），换下一个…`);
    }
  }
  throw new Error('所有模型来源都失败了：' + errors.join('；'));
}
