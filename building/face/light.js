// The light in the room, from how the brightness of plain skin changes with the way it faces.
// For each colour: brightness = a + b . normal, a first-order lighting model fitted to points on the
// forehead, cheeks and nose. Dividing it out leaves the skin's own colour.
import { solve } from './fit.js';

export class Light {
  constructor(model, eyes) {
    const cell = new Set();
    this.points = [];
    this.beard = [];
    for (let i = 0; i < model.rv.length; i++)
      if (model.mat[i] === 0) {
        const v = model.rv[i],
          [x, y, z] = model.mean.subarray(v * 3, v * 3 + 3),
          c = [x, y].map((a) => Math.round(a / 7)).join();
        if (z < 25 || cell.has(c) || Math.hypot(x / 62, (y + 12) / 78) > 0.95) continue;
        cell.add(c);
        const eye = Math.min(...eyes.map((e) => Math.hypot(x - e[0], (y - e[1] - 5) * 0.9)));
        if (y > -18 && eye > 21 && y < 62) this.points.push([v, i]);
        else if (y < -36 && Math.hypot(x / 30, (y + 42) / 13) > 1) this.beard.push([v, i]);
      }
    this.canvas = Object.assign(document.createElement('canvas'), { width: 128, height: 128 }).getContext(
      '2d',
      { willReadFrequently: true },
    );
    this.reset();
  }
  reset() {
    this.rows = null;
    this.skin = [0.45, 0.28, 0.2];
    this.beardness = 0;
    this.n = 0;
  }

  /** still: the frame. kind(x, y): what the camera shows there. */
  read(still, pose, verts, normals, f, kind) {
    const { R, s, t } = pose,
      W = still.width,
      H = still.height,
      r = 105 * s,
      x0 = W / 2 + t[0] - r,
      y0 = H / 2 - t[1] - r,
      c = this.canvas;
    c.fillRect(0, 0, 128, 128);
    c.drawImage(still, x0, y0, 2 * r, 2 * r, 0, 0, 128, 128);
    const d = c.getImageData(0, 0, 128, 128).data;
    this.at = (x, y) => {
      let m = 9;
      for (let j = -1; j < 2; j++)
        for (let i = -1; i < 2; i++) {
          const o =
            ((Math.round(((y - y0) / (2 * r)) * 128) + j) * 128 +
              Math.round(((x - x0) / (2 * r)) * 128) +
              i) *
            4;
          m = Math.min(m, (d[o] * 0.3 + d[o + 1] * 0.6 + d[o + 2] * 0.1) / 255);
        }
      return m ** 2.2;
    }; // darkest spot near a pixel
    const sample = (list) =>
      list
        .map(([v, i]) => {
          const turn = (a, o) =>
              [0, 3, 6].map((q) => R[q] * a[o] + R[q + 1] * a[o + 1] + R[q + 2] * a[o + 2]),
            p = turn(verts, v * 3),
            n = turn(normals, i * 3),
            k = 1 - (p[2] * s) / f;
          const x = W / 2 + (p[0] * s + t[0]) / k,
            y = H / 2 - (p[1] * s + t[1]) / k,
            px = Math.round(((x - x0) / (2 * r)) * 128),
            py = Math.round(((y - y0) / (2 * r)) * 128);
          if (n[2] < 0.25 || px < 0 || py < 0 || px > 127 || py > 127) return null;
          const q = kind(x / W, 1 - y / H);
          if (q[0] > 0.15 || q[2] < 0.7) return null;
          const o = (py * 128 + px) * 4;
          return { n: [1, ...n], c: [0, 1, 2].map((a) => (d[o + a] / 255) ** 2.2) };
        })
        .filter(Boolean);
    const pts = sample(this.points);
    if (pts.length < 25) return;
    const sum = (p) => p.c[0] + p.c[1] + p.c[2],
      order = pts.map(sum).sort((a, b) => a - b),
      mid = order[order.length >> 1];
    let weight = pts.map(() => 1),
      rows;
    for (let turn = 0; turn < 3; turn++) {
      const A = new Float64Array(16),
        B = new Float64Array(12);
      pts.forEach((p, i) => {
        for (let a = 0; a < 4; a++) {
          for (let b = 0; b < 4; b++) A[a * 4 + b] += weight[i] * p.n[a] * p.n[b];
          for (let k = 0; k < 3; k++) B[a * 3 + k] += weight[i] * p.n[a] * p.c[k];
        }
      });
      for (let a = 0; a < 4; a++) A[a * 5] += a ? 0.04 * pts.length : 1e-6;
      const x = solve(A, B, 4, 3);
      rows = [0, 1, 2].map((k) => [0, 1, 2, 3].map((a) => x[a * 3 + k]));
      weight = pts.map((p) => {
        const e = (sum(p) - rows.reduce((s, q) => s + q.reduce((u, v, a) => u + v * p.n[a], 0), 0)) / mid;
        return 1 / (1 + (e / 0.12) ** 2);
      });
    }
    const mix = this.rows ? 0.35 : 1;
    this.rows = this.rows ? this.rows.map((q, k) => q.map((v, a) => v + mix * (rows[k][a] - v))) : rows;
    // Skin that faces the light evenly, at a normal exposure: keep the hue, and fix the brightness once.
    const face = this.rows.map((q) => q[0] + 0.75 * q[3]),
      g = face[0] * 0.3 + face[1] * 0.6 + face[2] * 0.1;
    if (this.n++ < 12) {
      const level = Math.max(0.09, Math.min(0.46, g * 1.05)) / g,
        h = 1 / this.n;
      this.skin = this.skin.map((v, k) => v + h * (Math.max(0.01, face[k] * level) - v));
    }
    // A beard: points on the jaw and chin whose colour doesn't match skin in the same light.
    const low = sample(this.beard);
    if (low.length > 8) {
      const off = low.map((p) => {
        const w = this.rows.map((q) =>
            Math.max(
              0.01,
              q.reduce((u, v, a) => u + v * p.n[a], 0),
            ),
          ),
          e = p.c.map((v, k) => Math.log(Math.max(v, 0.002) / w[k])),
          l = e[0] * 0.3 + e[1] * 0.6 + e[2] * 0.1;
        return Math.hypot(l, 1.6 * (e[0] - e[1]), 1.6 * (e[2] - e[1])) > 0.55 ? 1 : 0;
      });
      this.beardness += 0.15 * (off.reduce((a, b) => a + b) / off.length - this.beardness);
    }
  }
}
