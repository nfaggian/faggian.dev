// A made-up person: a random draw from the model, watched by a made-up camera.
// The true shape is known, so the error of the fit can be measured.

export function rng(seed) {
  let a = seed >>> 0;
  const u = () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return { u, n: () => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(6.283185307 * u()) };
}

export const euler = (yaw, pitch, roll) => {
  // Rz * Rx * Ry, radians
  const [a, b, c, d, e, f] = [
    Math.cos(yaw),
    Math.sin(yaw),
    Math.cos(pitch),
    Math.sin(pitch),
    Math.cos(roll),
    Math.sin(roll),
  ];
  return [
    e * a - f * d * b,
    -f * c,
    e * b + f * d * a,
    f * a + e * d * b,
    e * c,
    f * b - e * d * a,
    -c * b,
    d,
    c * a,
  ];
};

export class Person {
  constructor(fitter, seed, { bias = 1, jitter = 0.7, spread = 1 } = {}) {
    const r = (this.r = rng(seed)),
      { n, K } = fitter;
    this.fitter = fitter;
    this.jitter = jitter;
    this.alpha = Float64Array.from({ length: K }, () => spread * Math.max(-2.5, Math.min(2.5, r.n())));
    this.offset = Float64Array.from({ length: n * 3 }, () => bias * r.n()); // the detector is wrong the same way each time
  }
  /** Landmarks in pixels, seen from distance mm away by a camera with focal length f. */
  look(R, f, distance, w, at = [0, 0]) {
    const F = this.fitter,
      {
        n,
        K,
        S,
        E,
        X0,
        model: { nex },
      } = F,
      p = new Float64Array(n * 2),
      X = [0, 0, 0];
    for (let i = 0; i < n; i++) {
      for (let a = 0; a < 3; a++) {
        let v = X0[i * 3 + a] + this.offset[i * 3 + a] + this.jitter * this.r.n();
        for (let k = 0; k < K; k++) v += this.alpha[k] * S[(i * 3 + a) * K + k];
        for (let k = 0; k < nex; k++) if (w[k]) v += w[k] * E[(i * 3 + a) * nex + k];
        X[a] = v;
      }
      const c = [0, 1, 2].map((a) => R[a * 3] * X[0] + R[a * 3 + 1] * X[1] + R[a * 3 + 2] * X[2]),
        k = f / (distance - c[2]);
      p[i * 2] = (c[0] + at[0]) * k;
      p[i * 2 + 1] = (c[1] + at[1]) * k;
    }
    return p;
  }
}

/** Distance in mm from each point of one shape to the same point on another, after removing position, turn and size. */
export function gaps(a, b, out, count = 6706, step = 7) {
  // Linearised similarity alignment: both shapes share the model's frame, so the correction is small.
  const A = new Float64Array(49),
    g = new Float64Array(7);
  const row = (i, k) => {
    const x = a[i * 3],
      y = a[i * 3 + 1],
      z = a[i * 3 + 2];
    return k === 0 ? [0, z, -y, x, 1, 0, 0] : k === 1 ? [-z, 0, x, y, 0, 1, 0] : [y, -x, 0, z, 0, 0, 1];
  };
  for (let i = 0; i < count; i += step)
    for (let k = 0; k < 3; k++) {
      const h = row(i, k),
        e = b[i * 3 + k] - a[i * 3 + k];
      for (let u = 0; u < 7; u++) {
        g[u] += h[u] * e;
        for (let v = 0; v < 7; v++) A[u * 7 + v] += h[u] * h[v];
      }
    }
  const q = gauss(A, g, 7);
  for (let i = 0; i < out.length; i++) {
    const x = a[i * 3],
      y = a[i * 3 + 1],
      z = a[i * 3 + 2];
    out[i] = Math.hypot(
      b[i * 3] - x - z * q[1] + y * q[2] - x * q[3] - q[4],
      b[i * 3 + 1] - y + z * q[0] - x * q[2] - y * q[3] - q[5],
      b[i * 3 + 2] - z - y * q[0] + x * q[1] - z * q[3] - q[6],
    );
  }
  return out;
}
/** The average of those over the face. */
export function shapeError(a, b, count = 6706, step = 7) {
  const d = gaps(a, b, new Float32Array(count), count, step);
  let s = 0,
    n = 0;
  for (let i = 0; i < count; i += step) {
    s += d[i];
    n++;
  }
  return s / n;
}
import { solve as gauss } from './fit.js';
