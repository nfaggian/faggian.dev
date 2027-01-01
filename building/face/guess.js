// A first guess at a face's shape, from a network that was trained to recognise people (SFace). It takes the average
// face's place in the equations, see refine.js. Runs in a worker of its own, which is closed afterwards to give the memory back.
import { bytes, forget, onProgress } from './load.js';
const N = 50,
  D = 128,
  here = (p) => new URL(p, import.meta.url).href;
export const SIDE = 112;
// Where the network expects the eyes, the tip of the nose and the corners of the mouth, and the landmarks to take them from.
const TO = [
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
  ],
  FROM = [[145, 159], [374, 386], [4], [57], [287]];

/** Cut a face out of the picture the way the network expects it. p: landmarks, pixels from the centre, y up. index: which landmark each one is. */
export function cut(still, p, index, [big, mid, small]) {
  const q = FROM.map((a) =>
      a.reduce(
        (s, j) => {
          const i = index.indexOf(j);
          return [
            s[0] + (still.width / 2 + p[i * 2]) / a.length,
            s[1] + (still.height / 2 - p[i * 2 + 1]) / a.length,
          ];
        },
        [0, 0],
      ),
    ),
    [A, B] = [q[3], q[4]];
  q[3] = A.map((v, z) => v + 0.05 * (B[z] - v));
  q[4] = B.map((v, z) => v + 0.05 * (A[z] - v));
  const mean = (a) => [0, 1].map((z) => a.reduce((s, v) => s + v[z] / 5, 0)),
    m = mean(q),
    t = mean(TO);
  let a = 0,
    b = 0,
    s = 0;
  for (let k = 0; k < 5; k++) {
    const x = q[k][0] - m[0],
      y = q[k][1] - m[1],
      X = TO[k][0] - t[0],
      Y = TO[k][1] - t[1];
    a += x * X + y * Y;
    b += x * Y - y * X;
    s += x * x + y * y;
  }
  a *= 4 / s;
  b *= 4 / s;
  // Shrink it in steps, so no pixels are skipped.
  const g = big.getContext('2d');
  g.setTransform(1, 0, 0, 1, 0, 0);
  g.clearRect(0, 0, 448, 448);
  g.setTransform(a, b, -b, a, 4 * t[0] - a * m[0] + b * m[1], 4 * t[1] - b * m[0] - a * m[1]);
  g.drawImage(still, 0, 0);
  const h = mid.getContext('2d');
  h.clearRect(0, 0, 224, 224);
  h.drawImage(big, 0, 0, 224, 224);
  const o = small.getContext('2d', { willReadFrequently: true });
  o.clearRect(0, 0, SIDE, SIDE);
  o.drawImage(mid, 0, 0, SIDE, SIDE);
  return o.getImageData(0, 0, SIDE, SIDE).data;
}

if (typeof WorkerGlobalScope !== 'undefined' && self instanceof WorkerGlobalScope && self.name === 'guess') {
  let ready;
  const load = async () => {
    onProgress((p) => postMessage({ progress: p }));
    const [ort, wasm, net, map] = await Promise.all([
      import('./lib/ort.wasm.min.mjs'),
      bytes('lib/ort-wasm-simd-threaded.wasm'),
      bytes('lib/sface.onnx'),
      bytes('guess.bin'),
    ]);
    Object.assign(ort.env.wasm, {
      numThreads: 1,
      wasmBinary: wasm,
      wasmPaths: { mjs: here('lib/ort-wasm-simd-threaded.mjs') },
    });
    const session = await ort.InferenceSession.create(net, { logSeverityLevel: 3 });
    ['lib/ort-wasm-simd-threaded.wasm', 'lib/sface.onnx'].forEach(forget);
    return { ort, session, map: new Float32Array(map.buffer, map.byteOffset, map.length / 4) };
  };
  onmessage = async ({ data: { faces } }) => {
    try {
      const { ort, session, map } = await (ready ||= load());
      if (!faces) {
        postMessage({ ready: true });
        return;
      }
      const mean = new Float64Array(D);
      for (const [i, d] of faces.entries()) {
        const x = new Float32Array(3 * SIDE * SIDE);
        for (let q = 0; q < SIDE * SIDE; q++)
          for (let c = 0; c < 3; c++) x[c * SIDE * SIDE + q] = d[q * 4 + c];
        const f = Object.values(
            await session.run({ data: new ort.Tensor('float32', x, [1, 3, SIDE, SIDE]) }),
          )[0].data,
          l = Math.hypot(...f);
        for (let k = 0; k < D; k++) mean[k] += f[k] / l / faces.length;
        postMessage({ read: i + 1, of: faces.length });
      }
      const mu = new Float64Array(N);
      for (let k = 0; k < N; k++) {
        mu[k] = map[k];
        for (let j = 0; j < D; j++) mu[k] += mean[j] * map[(j + 1) * N + k];
      }
      postMessage({ guess: { mu, P: Float64Array.from(map.subarray((D + 1) * N)) } });
    } catch (e) {
      postMessage({ failed: String(e?.message || e) });
    }
  };
}
