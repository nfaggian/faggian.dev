// Sorts each part of the picture into skin, hair, glasses and the rest, in a square round the head.
import { bytes, forget } from './load.js';
export const BOX = 256;
const at = (p) => new URL(p, import.meta.url).href;

/**
 * The detectors use WebGL just to read a picture's pixels when they run on the CPU. This does that one job with a
 * plain canvas, so they can run without WebGL, and without adding to what the phone's graphics have to do.
 */
function plainReader() {
  const canvas = document.createElement('canvas'),
    copy = document.createElement('canvas').getContext('2d', { willReadFrequently: true });
  let held = null,
    bound = null,
    source = null;
  const gl = {
    canvas,
    drawingBufferWidth: 1,
    drawingBufferHeight: 1,
    getContextAttributes: () => ({ alpha: true, antialias: false }),
    getSupportedExtensions: () => [],
    getExtension: () => null,
    isContextLost: () => false,
    getError: () => 0,
    getParameter: (k) =>
      k === 7938
        ? 'WebGL 2.0'
        : k === 7937 || k === 7936
          ? 'Plain'
          : k === 34921
            ? 16
            : k === 35724
              ? 'WebGL GLSL ES 3.00'
              : 4096,
    createTexture: () => ({}),
    bindTexture: (_, t) => {
      bound = t;
    },
    createFramebuffer: () => ({}),
    framebufferTexture2D: (a, b, c, t) => {
      source = t;
    },
    checkFramebufferStatus: () => 36053,
    fenceSync: () => ({}),
    clientWaitSync: () => 37146,
    getSyncParameter: () => 37145,
    texImage2D: (...a) => {
      const el = a[a.length - 1];
      if (bound && el && typeof el === 'object' && !ArrayBuffer.isView(el)) bound.el = held = el;
    },
    readPixels: (x, y, w, h, format, type, out, at = 0) => {
      const el = source?.el || held,
        W = el.videoWidth || el.width,
        H = el.videoHeight || el.height;
      if (copy.canvas.width !== W || copy.canvas.height !== H) {
        copy.canvas.width = W;
        copy.canvas.height = H;
      }
      copy.drawImage(el, 0, 0);
      const d = copy.getImageData(x, y, w, h).data;
      if (out.BYTES_PER_ELEMENT === 1) out.set(d, at);
      else new Uint8Array(out.buffer, out.byteOffset + at * out.BYTES_PER_ELEMENT, d.length).set(d);
    },
  };
  for (const k of [
    'activeTexture',
    'texParameteri',
    'bindFramebuffer',
    'deleteSync',
    'deleteTexture',
    'deleteFramebuffer',
    'pixelStorei',
    'viewport',
    'flush',
    'finish',
    'waitSync',
    'enable',
    'disable',
    'bindBuffer',
    'bindVertexArray',
    'useProgram',
  ])
    gl[k] = () => {};
  canvas.getContext = () => gl;
  return canvas;
}

// Safari can stop giving out WebGL altogether if a page asks a lot of the phone's graphics, so there the detectors stay off them.
const safari =
  /AppleWebKit/.test(navigator.userAgent) && !/Chrome\/|Chromium\/|Android/.test(navigator.userAgent);
let wasm;
/** Start a detector, trying each way a browser may allow. plain: only without WebGL. */
export async function create(Task, options, model, check, plain = safari) {
  wasm ||= bytes('lib/vision_wasm_internal.wasm').then(
    (b) => {
      forget('lib/vision_wasm_internal.wasm');
      return URL.createObjectURL(new Blob([b], { type: 'application/wasm' }));
    },
    (e) => {
      wasm = null;
      throw e;
    },
  );
  const files = { wasmLoaderPath: at('lib/vision_wasm_internal.js'), wasmBinaryPath: await wasm },
    off = () => new OffscreenCanvas(1, 1),
    none = ['CPU', plainReader];
  let why;
  for (const [delegate, canvas] of plain
    ? [none, ['CPU', off]]
    : [['GPU', off], ['GPU', () => document.createElement('canvas')], none]) {
    let made;
    try {
      made = await Task.createFromOptions(files, {
        ...options,
        baseOptions: { modelAssetBuffer: (await bytes(model)).slice(), delegate },
        canvas: canvas(),
      });
      check(made);
      forget(model);
      return [made, canvas === plainReader ? 'CPU, no WebGL' : delegate];
    } catch (e) {
      if (e.name === 'DownloadError') throw e;
      why ||= e;
      console.warn(`${model} (${delegate}):`, e);
      try {
        made?.close();
      } catch {}
    }
  }
  throw Object.assign(new Error(String(why?.message || why).split('\n')[0]), { name: 'DetectorError' });
}

export class Segmenter {
  static async load(plain) {
    const { ImageSegmenter } = await import('./lib/vision_bundle.mjs'),
      s = new Segmenter();
    s.input = Object.assign(document.createElement('canvas'), { width: BOX, height: BOX });
    s.ctx = s.input.getContext('2d');
    s.ctx.fillRect(0, 0, BOX, BOX);
    s.data = new Uint8Array(BOX * BOX * 4);
    s.kinds = new Uint8Array(BOX * BOX);
    [s.task, s.delegate] = await create(
      ImageSegmenter,
      { runningMode: 'IMAGE', outputConfidenceMasks: true, outputCategoryMask: false },
      'lib/selfie_multiclass.tflite',
      (t) => t.segment(s.input).close(),
      plain,
    );
    return s;
  }
  /** Returns RGBA bytes, bottom row first: glasses and other things worn, hair, skin, clothes. */
  run(still, pose) {
    const W = still.width,
      H = still.height,
      r = 195 * pose.s,
      cx = W / 2 + pose.t[0],
      cy = H / 2 - pose.t[1] - 6 * pose.s,
      c = this.ctx;
    c.fillStyle = '#777';
    c.fillRect(0, 0, BOX, BOX);
    c.drawImage(still, cx - r, cy - r, 2 * r, 2 * r, 0, 0, BOX, BOX);
    const out = this.task.segment(this.input),
      m = out.confidenceMasks.map((k) => k.getAsFloat32Array()),
      { data } = this; // background, hair, body, face, clothes, other
    for (let y = 0; y < BOX; y++)
      for (let x = 0, i = (BOX - 1 - y) * BOX * 4, j = y * BOX; x < BOX; x++, i += 4, j++) {
        data[i] = 255 * m[5][j];
        data[i + 1] = 255 * m[1][j];
        data[i + 2] = 255 * Math.min(1, m[2][j] + m[3][j]);
        data[i + 3] = 255 * m[4][j];
        let b = 0;
        for (let c = 1; c < 6; c++) if (m[c][j] > m[b][j]) b = c;
        this.kinds[i >> 2] = b;
      }
    out.close();
    this.crop = [(cx - r) / W, 1 - (cy + r) / H, (2 * r) / W, (2 * r) / H];
    return data;
  }
  /** What is at a point of the image, x and y from 0 to 1 with y up. */
  kind(x, y) {
    const u = Math.min(BOX - 1, Math.max(0, Math.round(((x - this.crop[0]) / this.crop[2]) * BOX))),
      v = Math.min(BOX - 1, Math.max(0, Math.round(((y - this.crop[1]) / this.crop[3]) * BOX))),
      i = (v * BOX + u) * 4,
      d = this.data;
    return [d[i] / 255, d[i + 1] / 255, d[i + 2] / 255, d[i + 3] / 255];
  }
}
