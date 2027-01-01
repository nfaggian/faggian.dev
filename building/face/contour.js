// Where the face turns away from the camera, and how far that is from the edge in the picture.
// Each point on a contour adds one row to the equations in refine.js: its distance to the picture's edge, along its normal.
const SAY = 0.15; // a contour point's say, against a landmark's 0.05 for each square mm
const SOFT = 1; // mm. Further off than this counts for less
const GAP = 1.5; // mm between points
const BEHIND = 4,
  DROP = 8; // mm: how far in front something must be to hide a point, and how far back the surface behind must be to make an edge
const REACH = 6,
  NEAR = 3; // mm: how far to look for the edge, and how close to the edge of the skin it must be
const CLEAR = 1.5; // mm: an edge inside the face, such as the side of the nose, must be at least this far from where the face ends
const LEAST = 2; // grey levels across an edge

export class Contours {
  constructor(model, fit) {
    this.M = model;
    this.fit = fit;
    const { rv, tri, mat, mean, nv } = model,
      ok = new Uint8Array(nv);
    for (let v = 0; v < nv; v++)
      ok[v] = Math.hypot(mean[v * 3] / 72, (mean[v * 3 + 1] + 12) / 88) < 1 && mean[v * 3 + 2] > 5 ? 1 : 0;
    const T = [],
      seen = new Set(),
      E = [];
    for (let q = 0; q < tri.length; q += 3) {
      const m = mat[tri[q]];
      if (m === 2 || m === 3) continue;
      const v = [0, 1, 2].map((k) => rv[tri[q + k]]);
      T.push(...v);
      if (m) continue;
      for (let k = 0; k < 3; k++) {
        const a = Math.min(v[k], v[(k + 1) % 3]),
          b = Math.max(v[k], v[(k + 1) % 3]),
          key = a * nv + b;
        if (ok[a] && ok[b] && !seen.has(key)) {
          seen.add(key);
          E.push(a, b);
        }
      }
    }
    this.T = Int32Array.from(T);
    this.E = Int32Array.from(E);
    this.verts = new Float32Array(nv * 3);
    this.nor = new Float32Array(nv * 3);
    this.cache = new Map();
  }
  /** The whole face as it now stands, with one view's expression. */
  mesh(x, w) {
    const { M, fit, verts } = this,
      { nv, nid, ex, exScale } = M,
      { K } = fit.habits;
    let same = !!this.face;
    for (let i = 0; same && i < K; i++) same = this.face[i] === x[i];
    if (!same) {
      this.face = Float64Array.from(x.subarray(0, K));
      M.setIdentity(x);
      const d = fit.bumps.spread(x.subarray(nid, K), M.mean, new Float32Array(nv * 3));
      this.still = Float32Array.from(M.neutral, (c, i) => c + d[i]);
    }
    verts.set(this.still); // the same for every view
    for (let k = 0; k < M.nex; k++) {
      const s = w[k] * exScale[k],
        o = k * nv * 3;
      if (Math.abs(s) > 1e-4) for (let i = 0; i < nv * 3; i++) verts[i] += s * ex[o + i];
    }
    return verts;
  }
  normals(P) {
    const { T, nor: N } = this;
    N.fill(0);
    for (let q = 0; q < T.length; q += 3) {
      const A = T[q] * 3,
        B = T[q + 1] * 3,
        C = T[q + 2] * 3,
        e0 = P[B] - P[A],
        e1 = P[B + 1] - P[A + 1],
        e2 = P[B + 2] - P[A + 2],
        d0 = P[C] - P[A],
        d1 = P[C + 1] - P[A + 1],
        d2 = P[C + 2] - P[A + 2],
        x = e1 * d2 - e2 * d1,
        y = e2 * d0 - e0 * d2,
        z = e0 * d1 - e1 * d0;
      for (const k of [A, B, C]) {
        N[k] += x;
        N[k + 1] += y;
        N[k + 2] += z;
      }
    }
    for (let i = 0; i < N.length; i += 3) {
      const l = Math.hypot(N[i], N[i + 1], N[i + 2]) || 1;
      N[i] /= l;
      N[i + 1] /= l;
      N[i + 2] /= l;
    }
    return N;
  }
  /** The contour points you can see. box: part of the picture to look in, pixels from its centre [x0, x1, y0, y1], y up. kind: 0 against the background, 1 against more of the face. */
  find(P, N, R, t, f, box) {
    const { T, E } = this,
      s = Math.min(0.5, 200 / (box[1] - box[0])),
      w = Math.ceil((box[1] - box[0]) * s),
      h = Math.ceil((box[3] - box[2]) * s),
      Z = new Float32Array(w * h).fill(Infinity),
      nv = P.length / 3,
      C = new Float32Array(nv * 3),
      S = new Float32Array(nv * 2),
      G = new Float32Array(nv);
    for (let v = 0, i = 0; v < nv; v++, i += 3) {
      const x = P[i],
        y = P[i + 1],
        z = P[i + 2],
        dz = t[2] - (R[6] * x + R[7] * y + R[8] * z);
      C[i] = R[0] * x + R[1] * y + R[2] * z + t[0];
      C[i + 1] = R[3] * x + R[4] * y + R[5] * z + t[1];
      C[i + 2] = dz;
      S[v * 2] = ((f * C[i]) / dz - box[0]) * s;
      S[v * 2 + 1] = (box[3] - (f * C[i + 1]) / dz) * s;
      const nx = R[0] * N[i] + R[1] * N[i + 1] + R[2] * N[i + 2],
        ny = R[3] * N[i] + R[4] * N[i + 1] + R[5] * N[i + 2],
        nz = R[6] * N[i] + R[7] * N[i + 1] + R[8] * N[i + 2];
      G[v] = (-C[i] * nx - C[i + 1] * ny + dz * nz) / Math.hypot(C[i], C[i + 1], dz);
    }
    // How far away the nearest surface is, for each pixel of a small picture.
    for (let q = 0; q < T.length; q += 3) {
      const a = T[q],
        b = T[q + 1],
        c = T[q + 2],
        x0 = S[a * 2],
        y0 = S[a * 2 + 1],
        x1 = S[b * 2],
        y1 = S[b * 2 + 1],
        x2 = S[c * 2],
        y2 = S[c * 2 + 1],
        ar = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
      if (Math.abs(ar) < 1e-9) continue;
      const lx = Math.max(0, Math.ceil(Math.min(x0, x1, x2))),
        hx = Math.min(w - 1, Math.floor(Math.max(x0, x1, x2))),
        ly = Math.max(0, Math.ceil(Math.min(y0, y1, y2))),
        hy = Math.min(h - 1, Math.floor(Math.max(y0, y1, y2)));
      for (let y = ly; y <= hy; y++)
        for (let x = lx; x <= hx; x++) {
          const p = ((x1 - x) * (y2 - y) - (x2 - x) * (y1 - y)) / ar,
            r = ((x2 - x) * (y0 - y) - (x0 - x) * (y2 - y)) / ar,
            m = 1 - p - r;
          if (p < -1e-4 || r < -1e-4 || m < -1e-4) continue;
          const d = p * C[a * 3 + 2] + r * C[b * 3 + 2] + m * C[c * 3 + 2];
          if (d < Z[y * w + x]) Z[y * w + x] = d;
        }
    }
    const out = [],
      taken = new Set();
    for (let e = 0; e < E.length; e += 2) {
      const a = E[e],
        b = E[e + 1],
        ga = G[a],
        gb = G[b];
      if (ga * gb > 0 || ga === gb) continue;
      const k = ga / (ga - gb),
        m = 1 - k,
        c = [0, 1, 2].map((r) => m * C[a * 3 + r] + k * C[b * 3 + r]),
        dz = c[2],
        u = c[0] / dz,
        v = c[1] / dz,
        n = [0, 1, 2].map((r) => m * N[a * 3 + r] + k * N[b * 3 + r]),
        D0 = [R[0] + u * R[6], R[1] + u * R[7], R[2] + u * R[8]],
        D1 = [R[3] + v * R[6], R[4] + v * R[7], R[5] + v * R[8]];
      let nx = D0[0] * n[0] + D0[1] * n[1] + D0[2] * n[2],
        ny = D1[0] * n[0] + D1[1] * n[1] + D1[2] * n[2];
      const l = Math.hypot(nx, ny);
      if (l < 0.5) continue;
      nx /= l;
      ny /= l;
      const sx = (f * u - box[0]) * s,
        sy = (box[3] - f * v) * s;
      let hidden = false,
        kind = 0;
      for (const st of [1.2, 2.2]) {
        const X = Math.round(sx + nx * st),
          Y = Math.round(sy - ny * st);
        if (X < 0 || Y < 0 || X >= w || Y >= h) continue;
        const z = Z[Y * w + X];
        if (z < dz - BEHIND) hidden = true;
        else if (z < Infinity && st > 2) kind = z > dz + DROP ? 1 : 2;
      }
      if (hidden || kind === 2) continue;
      const key = Math.round(c[0] / GAP) + ',' + Math.round(c[1] / GAP);
      if (taken.has(key)) continue;
      taken.add(key);
      out.push({ a, b, s: k, x: f * u, y: f * v, nx, ny, u, w: v, dz, c, kind });
    }
    return out;
  }
  rowsOf(v) {
    let r = this.cache.get(v);
    if (!r) this.cache.set(v, (r = this.fit.rows(v)));
    return r;
  }
  /** For drawing: each contour point of the face as it stands, and where the picture's edge is, as x, y, x, y in pixels from the picture's centre. The second pair is NaN where no edge was found. gap: the middle distance between them in mm. */
  show(view) {
    const { R, t, f } = view,
      P = this.mesh(this.fit.x, view.w),
      out = [],
      far = [];
    for (const p of this.find(P, this.normals(P), R, t, f, view.box)) {
      let hit = view.probe(p);
      if (hit !== null && Math.abs((hit / f) * p.dz) > REACH) hit = null;
      if (hit !== null) far.push(Math.abs((hit / f) * p.dz));
      out.push(p.x, p.y, hit === null ? NaN : p.x + p.nx * hit, hit === null ? NaN : p.y + p.ny * hit);
    }
    return { points: Float32Array.from(out), gaps: far };
  }
  /** Add one view's contour points to the equations A d = g. at: where this view's pose sits in them. */
  add(view, A, g, T, at) {
    const K = this.fit.habits.K,
      { R, t, f } = view,
      h = new Float64Array(K + 6),
      P = this.mesh(this.fit.x, view.w);
    let used = 0;
    for (const p of this.find(P, this.normals(P), R, t, f, view.box)) {
      const hit = view.probe(p);
      if (hit === null) continue;
      const e = (hit / f) * p.dz;
      if (Math.abs(e) > REACH) continue;
      const wt = SAY * Math.min(1, SOFT / Math.abs(e));
      const ra = this.rowsOf(p.a),
        rb = this.rowsOf(p.b),
        m = 1 - p.s,
        k = p.s,
        { u, w, dz, nx, ny } = p,
        d = [0, 1, 2].map((q) => nx * (R[q] + u * R[6 + q]) + ny * (R[3 + q] + w * R[6 + q]));
      for (let q = 0; q < K; q++)
        h[q] =
          d[0] * (m * ra[q] + k * rb[q]) +
          d[1] * (m * ra[K + q] + k * rb[K + q]) +
          d[2] * (m * ra[2 * K + q] + k * rb[2 * K + q]);
      const c0 = p.c[0] - t[0],
        c1 = p.c[1] - t[1],
        c2 = t[2] - p.c[2],
        j0 = [u * c1, c2 - u * c0, -c1, 1, 0, -u],
        j1 = [-c2 + w * c1, -w * c0, c0, 0, 1, -w];
      for (let q = 0; q < 6; q++) h[K + q] = nx * j0[q] + ny * j1[q];
      for (let i = 0; i < K + 6; i++) {
        const hi = wt * h[i];
        if (!hi) continue;
        const a = i < K ? i : at + i - K;
        g[a] += hi * e;
        for (let j = 0; j <= i; j++) A[a * T + (j < K ? j : at + j - K)] += hi * h[j];
      }
      used++;
    }
    view.edges = used;
  }
}

/**
 * Looks along a contour point's normal for the edge, and returns how far off it is in pixels, or null.
 * grey: w by h picture, its pixel (i, j) at (x + i / k, y - j / k) from the centre of the whole one. kind: (x, y) => what is there: 0 background, 1 hair, 2 body, 3 face, 4 clothes, 5 something worn, -1 not known. size: pixels of the whole picture in a mm.
 */
export function prober({ grey, w, h, x: gx, y: gy, k, kind, size }) {
  const mm = size * k,
    reach = Math.ceil(REACH * mm) + 4,
    N = 2 * reach + 1,
    near = NEAR * mm,
    I = new Float32Array(N),
    J = new Float32Array(N),
    what = (x, y) => kind(gx + x / k, gy - y / k),
    at = (x, y) => {
      x = Math.min(w - 1.001, Math.max(0, x));
      y = Math.min(h - 1.001, Math.max(0, y));
      const X = x | 0,
        Y = y | 0,
        a = x - X,
        b = y - Y,
        q = Y * w + X;
      return (
        (grey[q] * (1 - a) + grey[q + 1] * a) * (1 - b) + (grey[q + w] * (1 - a) + grey[q + w + 1] * a) * b
      );
    };
  return (p) => {
    const x = (p.x - gx) * k,
      y = (gy - p.y) * k,
      dx = p.nx,
      dy = -p.ny;
    if (x < 2 || y < 2 || x > w - 3 || y > h - 3) return null;
    let c = null;
    if (p.kind === 0) {
      // the nearest place the skin stops. It has to stop at the background, clothes or neck, because hair and glasses hide the real edge
      let best = 1e9;
      for (let s = -reach; s < reach; s++)
        if (
          Math.abs(s + 0.5) < best &&
          what(x + dx * s, y + dy * s) === 3 &&
          what(x + dx * (s + 1), y + dy * (s + 1)) !== 3
        ) {
          best = Math.abs(s + 0.5);
          c = s + 0.5;
        }
      if (
        c === null ||
        [2, 4].some((m) => [3, 5, 1, -1].includes(what(x + dx * (c + m * mm), y + dy * (c + m * mm))))
      )
        return null;
    }
    for (let i = 0; i < N; i++) {
      const s = i - reach;
      let v = 0;
      for (let a = -2; a < 3; a++) v += at(x + dx * s - dy * a, y + dy * s + dx * a);
      I[i] = v / 5;
    }
    for (let i = 0; i < N; i++) {
      let v = 0,
        w = 0;
      for (let j = -3; j <= 3; j++) {
        const q = Math.exp((-j * j) / 3);
        v += q * I[Math.min(N - 1, Math.max(0, i + j))];
        w += q;
      }
      J[i] = v / w;
    }
    const G = (i) => Math.abs(J[Math.min(N - 1, i + 1)] - J[Math.max(0, i - 1)]) / 2;
    let lo = Math.max(1, Math.round((c === null ? -reach : c - near) + reach)),
      hi = Math.min(N - 2, Math.round((c === null ? reach : c + near) + reach)),
      plain = c === null ? null : c / k;
    if (c === null) {
      // stay inside the face, because where it ends is a stronger edge than the one wanted
      const ends = (d) => {
        let i = reach;
        while (i > 0 && i < N - 1 && what(x + dx * (i - reach), y + dy * (i - reach)) === 3) i += d;
        return i > 0 && i < N - 1 ? i - d * Math.round(CLEAR * mm) : i;
      };
      lo = Math.max(lo, ends(-1));
      hi = Math.min(hi, ends(1));
      if (lo > reach || hi < reach) return null;
    }
    let bi = -1,
      bg = 0,
      second = 0;
    for (let i = lo; i <= hi; i++)
      if (G(i) > bg) {
        bg = G(i);
        bi = i;
      }
    if (bi < 0 || bg < LEAST) return plain;
    for (let i = lo; i <= hi; i++) if (Math.abs(i - bi) > 5) second = Math.max(second, G(i));
    return second > 0.6 * bg ? plain : (bi - reach) / k;
  };
}
