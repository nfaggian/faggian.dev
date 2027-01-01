// Carries values known at a few hundred points to the whole head: the landmarks' own offsets,
// how far each landmark is from where the model put it in this frame, and the expected error.
import { solve } from './fit.js';

const REACH = 12,
  CLOSE = 0.25,
  SMOOTH = 2; // mm, and how much to smooth rather than hit each landmark exactly

export class Field {
  constructor(model, fitter) {
    const { nv, mean, nid, id, idScale } = model,
      { n, X0 } = fitter;
    Object.assign(this, { model, fitter, n });
    const k = (d2) => Math.exp(-d2 / (2 * REACH * REACH));
    // Smoothing spline: values at the vertices = k(vertex, landmark) (K + smoothing)^-1 values at the landmarks.
    const G = new Float64Array(n * n),
      eye = new Float64Array(n * n);
    for (let i = 0; i < n; i++) {
      eye[i * n + i] = 1;
      for (let j = 0; j < n; j++) {
        let d = 0;
        for (let a = 0; a < 3; a++) d += (X0[i * 3 + a] - X0[j * 3 + a]) ** 2;
        G[i * n + j] = k(d);
      }
    }
    const inverse = (s) => {
      const A = Float64Array.from(G);
      for (let i = 0; i < n; i++) A[i * n + i] += s;
      return solve(A, eye, n, n);
    };
    this.close = inverse(CLOSE);
    this.smooth = inverse(SMOOTH);
    // An eyeball moves as one piece, so all of it uses its centre.
    const at = Float32Array.from(mean),
      ball = {};
    for (let i = 0; i < model.rv.length; i++) {
      const m = model.mat[i];
      if (m > 3) {
        const b = (ball[m < 6 ? 0 : 1] ||= { c: [0, 0, 0], v: new Set() });
        b.v.add(model.rv[i]);
      }
    }
    this.eyes = [0, 1].map((e) => {
      const b = ball[e];
      for (const v of b.v) for (let a = 0; a < 3; a++) b.c[a] += mean[v * 3 + a] / b.v.size;
      for (const v of b.v) {
        at[v * 3] = b.c[0];
        at[v * 3 + 1] = b.c[1];
        at[v * 3 + 2] = b.c[2] + 12;
      }
      return b.c;
    });
    this.pupils = [0, 1].map((e) =>
      [...ball[e].v].reduce((a, b) => (mean[b * 3 + 2] > mean[a * 3 + 2] ? b : a)),
    );
    this.at = at;
    const start = new Uint32Array(nv + 1),
      idx = [],
      val = [];
    for (let v = 0; v < nv; v++) {
      for (let j = 0; j < n; j++) {
        const d =
          (at[v * 3] - X0[j * 3]) ** 2 +
          (at[v * 3 + 1] - X0[j * 3 + 1]) ** 2 +
          (at[v * 3 + 2] - X0[j * 3 + 2]) ** 2;
        if (d < 900) {
          idx.push(j);
          val.push(k(d));
        }
      }
      start[v + 1] = idx.length;
    }
    this.start = start;
    this.idx = Uint16Array.from(idx);
    this.val = Float32Array.from(val);

    // Points spread over the skin where the expected error is worked out, and each vertex's nearest few.
    const cell = new Map(),
      used = new Uint8Array(nv);
    for (let i = 0; i < model.rv.length; i++) if (model.mat[i] < 2) used[model.rv[i]] = 1;
    for (let v = 0; v < nv; v++)
      if (used[v]) {
        const c = [0, 1, 2].map((a) => Math.round(mean[v * 3 + a] / 16)).join();
        if (!cell.has(c)) cell.set(c, v);
      }
    const pts = (this.points = [...cell.values()]),
      m = pts.length;
    this.rows = new Float64Array(m * 3 * nid);
    pts.forEach((v, i) => {
      for (let a = 0; a < 3; a++)
        for (let q = 0; q < nid; q++)
          this.rows[(i * 3 + a) * nid + q] = id[q * nv * 3 + v * 3 + a] * idScale[q];
    });
    this.near = new Uint16Array(nv * 4);
    this.share = new Float32Array(nv * 4);
    for (let v = 0; v < nv; v++) {
      const best = [
        [1e9, 0],
        [1e9, 0],
        [1e9, 0],
        [1e9, 0],
      ];
      for (let i = 0; i < m; i++) {
        const p = pts[i] * 3,
          d =
            (at[v * 3] - mean[p]) ** 2 +
            (at[v * 3 + 1] - mean[p + 1]) ** 2 +
            (at[v * 3 + 2] - mean[p + 2]) ** 2;
        if (d < best[3][0]) {
          best[3] = [d, i];
          best.sort((x, y) => x[0] - y[0]);
        }
      }
      const w = best.map(([d]) => Math.exp(-d / 200) + 1e-9),
        s = w.reduce((a, b) => a + b);
      best.forEach(([, i], j) => {
        this.near[v * 4 + j] = i;
        this.share[v * 4 + j] = w[j] / s;
      });
    }
  }

  /** Spread values known at the landmarks (dims numbers each) over the vertices. */
  carry(values, dims, out, inverse = this.smooth) {
    const {
        n,
        start,
        idx,
        val,
        model: { nv },
      } = this,
      c = new Float64Array(n * dims);
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++) {
        const g = inverse[i * n + j];
        for (let a = 0; a < dims; a++) c[i * dims + a] += g * values[j * dims + a];
      }
    for (let v = 0; v < nv; v++)
      for (let a = 0; a < dims; a++) {
        let s = 0;
        for (let k = start[v]; k < start[v + 1]; k++) s += val[k] * c[idx[k] * dims + a];
        out[v * dims + a] = s;
      }
    return out;
  }

  /** How far an eyeball has moved from where the average face has it. */
  move(local, e) {
    const v = this.pupils[e] * 3,
      { neutral, mean } = this.model;
    return [0, 1, 2].map((a) => neutral[v + a] + local[v + a] - mean[v + a]);
  }

  /** Expected error in mm at every vertex. */
  error(out, e = this.fitter.spread(this.rows)) {
    const {
      near,
      share,
      model: { nv },
    } = this;
    for (let v = 0; v < nv; v++) {
      let s = 0;
      for (let j = 0; j < 4; j++) s += share[v * 4 + j] * e[near[v * 4 + j]];
      out[v] = s;
    }
    return out;
  }
}
