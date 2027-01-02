// Downloads with progress and second tries, for phones on patchy connections.
const at = (p) => new URL(p, import.meta.url).href;
// The size of each file in bytes, to show how far along the download is.
export const SIZE = {
  'model.bin.gz': 3257159,
  'habits.bin.gz': 284221,
  'lib/vision_wasm_internal.wasm': 13793926,
  'lib/face_landmarker.task': 3758596,
  'lib/selfie_multiclass.tflite': 8284944,
  'lib/ort-wasm-simd-threaded.wasm': 14848852,
  'lib/sface.onnx': 9896933,
  'guess.bin': 35800,
};
const got = {},
  files = {};
let tell = () => {};
export const onProgress = (f) => {
  tell = f;
};
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

async function read(path) {
  for (let turn = 0; ; turn++) {
    const stop = new AbortController();
    let timer;
    const alive = () => {
      clearTimeout(timer);
      timer = setTimeout(() => stop.abort(), 20000);
    }; // give up on a stalled download
    try {
      alive();
      got[path] = 0;
      const r = await fetch(at(path), { signal: stop.signal });
      if (!r.ok) throw new Error(`${path}: ${r.status}`);
      const parts = [],
        body = r.body.getReader();
      for (;;) {
        const { done, value } = await body.read();
        if (done) break;
        alive();
        parts.push(value);
        got[path] += value.length;
        progress();
      }
      return new Uint8Array(await new Blob(parts).arrayBuffer());
    } catch (e) {
      if (turn > 1) throw Object.assign(new Error(e.message), { name: 'DownloadError' });
      await wait(700 * (turn + 1));
    } finally {
      clearTimeout(timer);
    }
  }
}
function progress() {
  let a = 0,
    b = 0;
  for (const k in got) {
    const n = SIZE[k] || got[k];
    a += Math.min(n, got[k]);
    b += n;
  }
  tell(b ? a / b : 0);
}

/** A file's bytes. Kept only until it has been used, because phones are short of memory. */
export const bytes = (path) =>
  (files[path] ||= read(path).catch((e) => {
    delete files[path];
    throw e;
  }));
export const forget = (path) => {
  delete files[path];
};
