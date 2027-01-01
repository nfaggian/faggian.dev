// Sorts each part of the picture into skin, hair, glasses and the rest, in a square round the head.
export const BOX = 256;
const at = (p) => new URL(p, import.meta.url).href;

/** Try each way a browser may allow: on the GPU then the CPU, drawing off screen or in the page. */
export async function create(Task, options, id, check) {
  const files = { wasmLoaderPath: at('lib/vision_wasm_internal.js'), wasmBinaryPath: at('lib/vision_wasm_internal.wasm') };
  const canvases = [() => new OffscreenCanvas(1, 1), () => { document.getElementById(id)?.remove(); const c = Object.assign(document.createElement('canvas'), { id, hidden: true }); document.body.prepend(c); return c; }];
  let why;
  for (const delegate of ['GPU', 'CPU']) for (const canvas of canvases) {
    let made;
    try { made = await Task.createFromOptions(files, { ...options, baseOptions: { ...options.baseOptions, delegate }, canvas: canvas() }); check(made); return [made, delegate]; }
    catch (e) { why ||= e; console.warn(`${id} (${delegate}, ${canvas === canvases[0] ? 'offscreen' : 'page'} canvas):`, e); try { made?.close(); } catch {} }
  }
  throw why;
}

export class Segmenter {
  static async load() {
    const { ImageSegmenter } = await import('./lib/vision_bundle.mjs'), s = new Segmenter();
    s.input = Object.assign(document.createElement('canvas'), { width: BOX, height: BOX }); s.ctx = s.input.getContext('2d'); s.ctx.fillRect(0, 0, BOX, BOX); s.data = new Uint8Array(BOX * BOX * 4);
    [s.task, s.delegate] = await create(ImageSegmenter, { baseOptions: { modelAssetPath: at('lib/selfie_multiclass.tflite') }, runningMode: 'IMAGE', outputConfidenceMasks: true, outputCategoryMask: false }, 'segmenter', (t) => t.segment(s.input).close());
    return s;
  }
  /** Returns RGBA bytes, bottom row first: glasses and other things worn, hair, skin, clothes. */
  run(still, pose) {
    const W = still.width, H = still.height, r = 170 * pose.s, cx = W / 2 + pose.t[0], cy = H / 2 - pose.t[1] - 8 * pose.s, c = this.ctx;
    c.fillStyle = '#777'; c.fillRect(0, 0, BOX, BOX); c.drawImage(still, cx - r, cy - r, 2 * r, 2 * r, 0, 0, BOX, BOX);
    const out = this.task.segment(this.input), m = out.confidenceMasks.map((k) => k.getAsFloat32Array()), { data } = this;   // background, hair, body, face, clothes, other
    for (let y = 0; y < BOX; y++) for (let x = 0, i = (BOX - 1 - y) * BOX * 4, j = y * BOX; x < BOX; x++, i += 4, j++) { data[i] = 255 * m[5][j]; data[i + 1] = 255 * m[1][j]; data[i + 2] = 255 * Math.min(1, m[2][j] + m[3][j]); data[i + 3] = 255 * m[4][j]; }
    out.close();
    this.crop = [(cx - r) / W, 1 - (cy + r) / H, 2 * r / W, 2 * r / H]; return data;
  }
  /** What is at a point of the image, x and y from 0 to 1 with y up. */
  kind(x, y) { const u = Math.min(BOX - 1, Math.max(0, Math.round((x - this.crop[0]) / this.crop[2] * BOX))), v = Math.min(BOX - 1, Math.max(0, Math.round((y - this.crop[1]) / this.crop[3] * BOX))), i = (v * BOX + u) * 4, d = this.data; return [d[i] / 255, d[i + 1] / 255, d[i + 2] / 255, d[i + 3] / 255]; }
}
