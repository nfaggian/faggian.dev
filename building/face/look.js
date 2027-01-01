// Render and compare: each vertex of bare skin has a brightness in the picture, and one the model expects from its shape and the light.
//
//   log picture(i, v) = gain(v) + log(1 + light(v) . harmonics(normal of i in the camera of v)) + skin(i)
//
// skin(i) is six fixed maps (brows, lips ...) plus one number for each vertex, the same in every view and held near zero.
// That number is solved for and taken out vertex by vertex, so what moves the shape is mostly how the brightness of one piece of
// skin changes from view to view. The light and gains are solved for robustly each time, then taken out too (Schur complement).
// What's left goes into the same normal equations as the landmarks, see Refiner.step.
export const LO = {
  say: 720, // the say of one vertex for a unit of log brightness squared, shared between the views, because what the light model can't make repeats in all of them
  most: 180, // and at most this in one view. A landmark has 0.05 for a square mm
  alb: 0.02, // how hard each vertex's own skin colour is held to the maps
  share: 0, // 1: one light for all the views. 0: one for each
  gain: 1, // a brightness for each view, on top of a shared light
  blur: 1, // mm
  gam: 1, // the picture's gamma. 1: leave it as it is
  cut: 0.3, // log units: further off than this, a vertex in a view has no say
  lmin: 0.3, // cosine of the steepest angle to the camera that is used
  edge: 1, // leave out vertices whose blur reaches past the outline or over a fold: this many blurs
  every: 9, // use one vertex in this many
  ridge: 1e-3, // holds light and maps near none, as a share of the total weight
  its: 3, // rounds for the light at each call, and 8 at the first
  min: 50, // used places needed, over all the views, to do anything
};
const SH = (x, y, z, o, O) => {
  o[O] = x;
  o[O + 1] = y;
  o[O + 2] = z;
  o[O + 3] = x * y;
  o[O + 4] = x * z;
  o[O + 5] = y * z;
  o[O + 6] = x * x - y * y;
  o[O + 7] = 3 * z * z - 1;
};
const GW = 200; // the depth picture is GW square, 0.8 of a cell to a mm

export class Look {
  constructor(M, R, C) {
    Object.assign(this, { M, R, C });
    const { mean, nv, rv, mat } = M,
      skin = new Uint8Array(nv),
      gone = new Uint8Array(nv);
    for (let i = 0; i < rv.length; i++) {
      if (mat[i] === 0) skin[rv[i]] = 1;
      if (mat[i] > 1) gone[rv[i]] = 1;
    }
    const at = (v) => [mean[v * 3], mean[v * 3 + 1], mean[v * 3 + 2]],
      G = (p, x, y, a, b) => Math.exp(-(((Math.abs(p[0]) - x) / a) ** 2) - ((p[1] - y) / b) ** 2),
      eye = (p) => ((Math.abs(p[0]) - 31) / 19) ** 2 + ((p[1] - 36) / 9) ** 2 < 1;
    this.all0 = [];
    for (let v = 0; v < nv; v++) {
      const p = at(v);
      if (!skin[v] || gone[v] || p[2] < 15 || Math.hypot(p[0] / 70, (p[1] + 5) / 82) > 1 || eye(p)) continue;
      this.all0.push(v);
    }
    this.mapOf = (v) => {
      const p = at(v);
      return [
        G(p, 32, 53, 20, 5),
        G(p, 0, -41, 24, 8),
        G(p, 46, 0, 18, 16),
        Math.min(1, G(p, 0, -66, 50, 26) + 0.8 * G(p, 0, -24, 28, 7)),
        G(p, 31, 24, 15, 6),
        G(p, 12, -14, 5, 4),
      ];
    }; // brows, lips, cheeks, beard, under the eyes, nostrils
    this.pick(LO.every);
  }
  /** Choose the vertices: one in `every`. */
  pick(every) {
    const { C, R, M } = this,
      K = R.habits.K,
      ne = R.ne;
    this.every = every;
    const V = (this.V = this.all0.filter((_, i) => i % every === 0)),
      m = V.length,
      slot = new Map(V.map((v, i) => [v, i]));
    this.maps = new Float64Array(m * 6);
    V.forEach((v, i) => this.maps.set(this.mapOf(v), i * 6));
    this.ring = V.map(() => []);
    const T = C.T;
    for (let q = 0; q < T.length; q += 3)
      for (let k = 0; k < 3; k++) {
        const s = slot.get(T[q + k]);
        if (s !== undefined) this.ring[s].push(T[q], T[q + 1], T[q + 2]);
      }
    // how each expression number of the refiner moves each vertex (as Refiner's own landmarks use it)
    const { nex, ex, exScale, nv } = M,
      Em = R.habits.Em;
    this.face = new Float32Array(m * 3 * ne);
    V.forEach((v, i) => {
      for (let a = 0; a < 3; a++)
        for (let k = 0; k < nex; k++) {
          const e = ex[(k * nv + v) * 3 + a] * exScale[k];
          if (e) for (let j = 0; j < ne; j++) this.face[(i * 3 + a) * ne + j] += e * Em[k * ne + j];
        }
    });
    this.rows = new Float32Array(m * 3 * K);
    V.forEach((v, i) => this.rows.set(C.rowsOf(v), i * 3 * K));
    this.Nx = new Float32Array(m * 3 * K);
    this.th = null;
    this.calls = 0;
  }
  /** The blurred, linear picture round the head. pic: { grey, n (width), h, k: its pixels to one of the whole picture, cx, cy: the centre in its pixels, mask(x, y): bare skin? }. box: pixels to cover. */
  ready(pic, px, box) {
    const s = LO.blur * px,
      r = Math.max(1, Math.ceil(2.5 * s)),
      pad = r + Math.ceil(12 * px),
      { n, h } = pic,
      x0 = Math.max(0, Math.floor(box[0]) - pad),
      x1 = Math.min(n, Math.ceil(box[1]) + pad),
      y0 = Math.max(0, Math.floor(box[2]) - pad),
      y1 = Math.min(h, Math.ceil(box[3]) + pad),
      w = x1 - x0,
      hh = y1 - y0;
    const k = Float64Array.from({ length: r + 1 }, (_, i) => Math.exp((-i * i) / 2 / s / s));
    let t = 0;
    k.forEach((b, i) => {
      t += (i ? 2 : 1) * b;
    });
    for (let i = 0; i <= r; i++) k[i] /= t;
    const lin = Float32Array.from({ length: 256 }, (_, i) => (i / 255) ** LO.gam),
      a = new Float32Array(w * hh),
      b = new Float32Array(w * hh),
      row = new Float32Array(n);
    for (let y = 0; y < hh; y++) {
      const o = (y + y0) * n;
      for (let x = 0; x < n; x++) row[x] = lin[pic.grey[o + x] | 0];
      for (let x = 0; x < w; x++) {
        let v = 0;
        for (let j = -r; j <= r; j++) v += k[j < 0 ? -j : j] * row[Math.min(n - 1, Math.max(0, x + x0 + j))];
        a[y * w + x] = v;
      }
    }
    for (let y = 0; y < hh; y++)
      for (let j = -r; j <= r; j++) {
        const o = Math.min(hh - 1, Math.max(0, y + j)) * w,
          q = k[j < 0 ? -j : j],
          to = y * w;
        for (let x = 0; x < w; x++) b[to + x] += q * a[o + x];
      }
    pic.soft = b;
    pic.sx0 = x0;
    pic.sy0 = y0;
    pic.sw = w;
    pic.sh = hh;
    pic.blur = LO.blur;
    pic.gam = LO.gam;
  }
  /** One view: where each vertex lands, whether it can be used, its log brightness and the slope of that, and its normal in the camera. */
  look1(view, base) {
    const { C, V, M, R: fit } = this,
      { R, t, f, pic } = view,
      m = V.length,
      nz = M.nv,
      fk = f * pic.k,
      px = fk / t[2],
      { nex, ex, exScale, exSpan } = M,
      ne = fit.ne,
      Em = fit.habits.Em;
    // this view's face: the shared one, and its expression as the refiner has it (the detector's scores and its own twelve numbers)
    const P = (this.P ||= new Float32Array(nz * 3));
    P.set(base);
    for (let k = 0; k < nex; k++) {
      let s = view.w[k];
      for (let j = 0; j < ne; j++) s += Em[k * ne + j] * view.e[j];
      s *= exScale[k];
      if (Math.abs(s) < 1e-4) continue;
      const [lo, hi] = exSpan[k],
        o = k * nz * 3;
      for (let i = lo; i < hi; i++) P[i] += s * ex[o + i];
    }
    const N = C.normals(P),
      L = (view.lk ||= {
        ok: new Uint8Array(m),
        y: new Float64Array(m),
        a0: new Float64Array(m),
        a1: new Float64Array(m),
        n: new Float64Array(m * 3),
        U: new Float64Array(m),
        Z: new Float64Array(m),
        d: new Float64Array(m),
        w: new Float64Array(m).fill(1),
        r: new Float64Array(m),
        s: new Float64Array(m),
        q: new Float64Array(m),
        lock: null,
      });
    if (L.ok.length !== m) {
      view.lk = null;
      return this.look1(view, base);
    }
    // depth, to leave out what the nose hides
    const cz = (this.cz ||= new Float32Array(GW * GW)),
      sx = (this.sx ||= new Float32Array(nz)),
      sy = (this.sy ||= new Float32Array(nz)),
      dd = (this.dd ||= new Float32Array(nz));
    cz.fill(1e9);
    for (let v = 0, i = 0; v < nz; v++, i += 3) {
      const d = t[2] - (R[6] * P[i] + R[7] * P[i + 1] + R[8] * P[i + 2]);
      dd[v] = d;
      sx[v] = (R[0] * P[i] + R[1] * P[i + 1] + R[2] * P[i + 2] + t[0]) / d;
      sy[v] = (R[3] * P[i] + R[4] * P[i + 1] + R[5] * P[i + 2] + t[1]) / d;
    }
    const u0 = t[0] / t[2],
      v0 = t[1] / t[2],
      gs = t[2] * 0.8,
      T = C.T;
    for (let e = 0; e < T.length; e += 3) {
      const a = T[e],
        b = T[e + 1],
        c = T[e + 2],
        x0 = (sx[a] - u0) * gs + 100,
        y0 = (sy[a] - v0) * gs + 100,
        x1 = (sx[b] - u0) * gs + 100,
        y1 = (sy[b] - v0) * gs + 100,
        x2 = (sx[c] - u0) * gs + 100,
        y2 = (sy[c] - v0) * gs + 100,
        ar = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
      if (Math.abs(ar) < 1e-9) continue;
      const yl = Math.max(0, Math.ceil(Math.min(y0, y1, y2))),
        yh = Math.min(GW - 1, Math.max(y0, y1, y2)),
        xl = Math.max(0, Math.ceil(Math.min(x0, x1, x2))),
        xh = Math.min(GW - 1, Math.max(x0, x1, x2));
      for (let y = yl; y <= yh; y++)
        for (let x = xl; x <= xh; x++) {
          const p = ((x1 - x) * (y2 - y) - (x2 - x) * (y1 - y)) / ar,
            r = ((x2 - x) * (y0 - y) - (x0 - x) * (y2 - y)) / ar;
          if (p < 0 || r < 0 || p + r > 1) continue;
          const d = p * dd[a] + r * dd[b] + (1 - p - r) * dd[c];
          if (d < cz[y * GW + x]) cz[y * GW + x] = d;
        }
    }
    if (!pic.soft || pic.blur !== LO.blur || pic.gam !== LO.gam) {
      let a = 1e9,
        b = -1e9,
        c = 1e9,
        e = -1e9;
      for (const v of V) {
        const x = sx[v] * fk + pic.cx,
          y = pic.cy - sy[v] * fk;
        if (x < a) a = x;
        if (x > b) b = x;
        if (y < c) c = y;
        if (y > e) e = y;
      }
      this.ready(pic, px, [a, b, c, e]);
    }
    const { soft, sx0, sy0, sw, sh } = pic,
      halo = LO.edge * LO.blur * 0.8,
      ring8 = [
        [1, 0],
        [-1, 0],
        [0, 1],
        [0, -1],
        [0.7, 0.7],
        [-0.7, 0.7],
        [0.7, -0.7],
        [-0.7, -0.7],
      ];
    let seen = 0;
    const lock = this.lock ? (L.lock ||= L.ok.slice()) : (L.lock = null); // lock: keep the same vertices as last time, for checking derivatives
    for (let i = 0; i < m; i++) {
      L.ok[i] = 0;
      if (lock && !lock[i]) continue;
      const v = V[i],
        o = v * 3,
        d = dd[v],
        U = sx[v],
        Z = sy[v];
      const nx = R[0] * N[o] + R[1] * N[o + 1] + R[2] * N[o + 2],
        ny = R[3] * N[o] + R[4] * N[o + 1] + R[5] * N[o + 2],
        nzc = R[6] * N[o] + R[7] * N[o + 1] + R[8] * N[o + 2],
        cs = (-nx * U - ny * Z + nzc) / Math.hypot(U, Z, 1);
      if (cs < LO.lmin && !lock) continue;
      // hidden? A slope has nearer parts within one cell of the depth picture, so allow for that
      const gx = (U - u0) * gs + 100,
        gy = (Z - v0) * gs + 100,
        X = Math.round(gx),
        Y = Math.round(gy);
      if (X < 1 || Y < 1 || X >= GW - 1 || Y >= GW - 1) continue;
      const tol = 2 + (1.3 * Math.sqrt(1 - cs * cs)) / cs;
      if (cz[Y * GW + X] < d - tol && !lock) continue;
      if (halo > 0 && !lock) {
        let bad = false;
        for (const [a, b] of ring8) {
          const X2 = Math.round(gx + a * halo),
            Y2 = Math.round(gy + b * halo);
          if (X2 < 0 || Y2 < 0 || X2 >= GW || Y2 >= GW) {
            bad = true;
            break;
          }
          const z = cz[Y2 * GW + X2];
          if (Math.abs(z - d) > 3 + (((1.5 * halo) / 0.8) * Math.sqrt(1 - cs * cs)) / cs) {
            bad = true;
            break;
          }
        }
        if (bad) continue;
      }
      const x = U * fk + pic.cx - sx0,
        y = pic.cy - Z * fk - sy0;
      if (x < 1 || y < 1 || x > sw - 3 || y > sh - 3 || (pic.mask && !pic.mask(x + sx0, y + sy0))) continue;
      const ix = x | 0,
        iy = y | 0,
        a = x - ix,
        b = y - iy,
        q = iy * sw + ix,
        B = (k) =>
          (soft[k] * (1 - a) + soft[k + 1] * a) * (1 - b) +
          (soft[k + sw] * (1 - a) + soft[k + sw + 1] * a) * b,
        I = B(q) + 2e-3,
        ix1 = (B(q + 1) - B(q - 1)) / 2 / I,
        iy1 = -(B(q + sw) - B(q - sw)) / 2 / I;
      L.ok[i] = 1;
      if (!lock) L.q[i] = Math.min(1, (cs - LO.lmin) / 0.15 + 0.05);
      L.y[i] = Math.log(I);
      L.a0[i] = (ix1 * fk) / d;
      L.a1[i] = (iy1 * fk) / d;
      L.n[i * 3] = nx;
      L.n[i * 3 + 1] = ny;
      L.n[i * 3 + 2] = nzc;
      L.U[i] = U;
      L.Z[i] = Z;
      L.d[i] = d;
      seen++;
    }
    L.seen = seen;
    return L;
  }
  /** What the model expects less skin(i), for every vertex in every view, with the light as it stands. Fills L.s (the light's factor) and L.r = log picture - that. */
  expect(views) {
    const { th, lay } = this,
      m = this.V.length,
      Y = new Float64Array(8);
    views.forEach((view, v) => {
      const L = view.lk,
        kO = lay.k(v),
        g = th[lay.g(v)],
        { maps } = this;
      for (let i = 0; i < m; i++) {
        if (!L.ok[i]) continue;
        SH(L.n[i * 3], L.n[i * 3 + 1], L.n[i * 3 + 2], Y, 0);
        let s = 1;
        for (let p = 0; p < 8; p++) s += th[kO + p] * Y[p];
        if (s < 0.12) {
          L.s[i] = 0;
          continue;
        }
        let u = g + Math.log(s);
        for (let p = 0; p < 6; p++) u += th[lay.b + p] * maps[i * 6 + p];
        L.s[i] = s;
        L.r[i] = L.y[i] - u;
      }
    });
  }
  /** Each vertex's own skin colour and the robust weights, from L.r. wide: how much wider than LO.cut to be. Returns the cost. */
  weigh(views, wide, hold) {
    const m = this.V.length,
      nv = views.length,
      lam = LO.alb,
      cut = LO.cut * wide,
      a = (this.a ||= new Float64Array(m));
    if (a.length !== m) {
      this.a = null;
      return this.weigh(views, wide, hold);
    }
    let cost = 0,
      used = 0,
      sw = 0;
    for (let i = 0; i < m; i++) {
      let W = 0,
        S = 0;
      if (!hold) {
        // a robust middle to start from: the median of what the views say
        const q = [];
        for (let v = 0; v < nv; v++) {
          const L = views[v].lk;
          if (L.ok[i] && L.s[i]) q.push(L.r[i]);
        }
        if (!q.length) {
          a[i] = 0;
          continue;
        }
        q.sort((x, y) => x - y);
        let mid = (q[q.length >> 1] * q.length) / (q.length + lam);
        for (let pass = 0; pass < 2; pass++) {
          W = 0;
          S = 0;
          for (let v = 0; v < nv; v++) {
            const L = views[v].lk;
            if (!L.ok[i] || !L.s[i]) continue;
            const z = (L.r[i] - mid) / cut,
              w = Math.abs(z) < 1 ? L.q[i] * (1 - z * z) ** 2 : 0;
            L.w[i] = w;
            W += w;
            S += w * L.r[i];
          }
          mid = S / (W + lam);
        }
        a[i] = mid;
      } else {
        for (let v = 0; v < nv; v++) {
          const L = views[v].lk;
          if (!L.ok[i] || !L.s[i]) continue;
          W += L.w[i];
          S += L.w[i] * L.r[i];
        }
        a[i] = S / (W + lam);
      }
      for (let v = 0; v < nv; v++) {
        const L = views[v].lk;
        if (!L.ok[i] || !L.s[i]) continue;
        const e = L.r[i] - a[i];
        if (hold) cost += L.w[i] * e * e;
        else {
          const z = e / cut;
          cost += L.q[i] * (Math.abs(z) < 1 ? ((cut * cut) / 3) * (1 - (1 - z * z) ** 3) : (cut * cut) / 3);
        }
        if (L.w[i] > 0) used++;
        sw += L.w[i];
      }
      cost += lam * a[i] * a[i];
    }
    this.used = used;
    this.sw = sw;
    return cost;
  }
  /** Adds everything to the equations. rows: also the shape and pose columns; without them only light, gains and maps (for the light's own rounds). Returns { S, b, n } over [shape | poses | light]. */
  build(views, full) {
    const { V, maps, lay, th, rows, face, Nx } = this,
      K = this.R.habits.K,
      ne = this.R.ne,
      m = V.length,
      nv = views.length,
      PB = lay.PB,
      n0 = full ? K + PB * nv : 0,
      n = n0 + lay.n,
      S = new Float64Array(n * n),
      b = new Float64Array(n),
      u = new Float64Array(n),
      lam = LO.alb;
    const J = new Float64Array(K + PB + 15),
      idx = new Int32Array(K + PB + 15),
      Y = new Float64Array(8),
      nzi = new Int32Array(K + nv * (PB + 15));
    for (let k = 0; k < K; k++) idx[k] = k;
    for (let i = 0; i < m; i++) {
      let W = 0,
        Rs = 0,
        nn = 0,
        first = true;
      for (let v = 0; v < nv; v++) {
        const L = views[v].lk;
        if (!L.ok[i] || !L.s[i] || !(L.w[i] > 0)) continue;
        const w = L.w[i],
          r = L.r[i],
          s = L.s[i],
          x = L.n[i * 3],
          y = L.n[i * 3 + 1],
          z = L.n[i * 3 + 2],
          kO = lay.k(v);
        let c = 0;
        if (full) {
          const { R, t } = views[v],
            D = [
              (th[kO] + y * th[kO + 3] + z * th[kO + 4] + 2 * x * th[kO + 6]) / s,
              (th[kO + 1] + x * th[kO + 3] + z * th[kO + 5] - 2 * y * th[kO + 6]) / s,
              (th[kO + 2] + x * th[kO + 4] + y * th[kO + 5] + 6 * z * th[kO + 7]) / s,
            ];
          const O0 = R[0] * D[0] + R[3] * D[1] + R[6] * D[2],
            O1 = R[1] * D[0] + R[4] * D[1] + R[7] * D[2],
            O2 = R[2] * D[0] + R[5] * D[1] + R[8] * D[2],
            a0 = L.a0[i],
            a1 = L.a1[i],
            U = L.U[i],
            Z = L.Z[i],
            d = L.d[i];
          const m0 = a0 * (R[0] + U * R[6]) + a1 * (R[3] + Z * R[6]),
            m1 = a0 * (R[1] + U * R[7]) + a1 * (R[4] + Z * R[7]),
            m2 = a0 * (R[2] + U * R[8]) + a1 * (R[5] + Z * R[8]),
            o = i * 3 * K;
          for (let k = 0; k < K; k++)
            J[k] =
              O0 * Nx[o + k] +
              O1 * Nx[o + K + k] +
              O2 * Nx[o + 2 * K + k] -
              m0 * rows[o + k] -
              m1 * rows[o + K + k] -
              m2 * rows[o + 2 * K + k];
          const c0 = U * d - t[0],
            c1 = Z * d - t[1],
            c2 = t[2] - d,
            at = K + PB * v;
          c = K;
          J[c] = -(a0 * U * c1 + a1 * (-c2 + Z * c1)) + y * D[2] - z * D[1];
          J[c + 1] = -(a0 * (c2 - U * c0) + a1 * -Z * c0) + z * D[0] - x * D[2];
          J[c + 2] = -(a0 * -c1 + a1 * c0) + x * D[1] - y * D[0];
          J[c + 3] = -a0;
          J[c + 4] = -a1;
          J[c + 5] = a0 * U + a1 * Z;
          for (let p = 0; p < 6; p++) idx[c + p] = at + p;
          c += 6;
          if (PB > 6) {
            const fo = i * 3 * ne;
            for (let j = 0; j < ne; j++) {
              J[c] = -(m0 * face[fo + j] + m1 * face[fo + ne + j] + m2 * face[fo + 2 * ne + j]);
              idx[c++] = at + 6 + j;
            }
          }
        }
        J[c] = 1;
        idx[c++] = n0 + lay.g(v);
        SH(x, y, z, Y, 0);
        for (let p = 0; p < 8; p++) {
          J[c] = Y[p] / s;
          idx[c++] = n0 + kO + p;
        }
        for (let p = 0; p < 6; p++) {
          J[c] = maps[i * 6 + p];
          idx[c++] = n0 + lay.b + p;
        }
        // this row: idx rises, so the lower half is idx[p] >= idx[q] for p >= q
        for (let p = 0; p < c; p++) {
          const h = w * J[p];
          if (!h) continue;
          const ro = idx[p] * n;
          b[idx[p]] += h * r;
          u[idx[p]] += h;
          for (let q = 0; q <= p; q++) S[ro + idx[q]] += h * J[q];
        }
        if (first) {
          for (let k = 0; k < (full ? K : 0); k++) nzi[nn++] = k;
          first = false;
        }
        for (let p = full ? K : 0; p < c; p++) nzi[nn++] = idx[p];
        W += w;
        Rs += w * r;
      }
      if (!nn) continue;
      // take this vertex's own colour out: its rows lose what they have in common. The light's columns were listed once for each view, so sort and drop repeats
      const list = Array.from(new Set(nzi.subarray(0, nn))).sort((p, q) => p - q),
        den = 1 / (W + lam);
      for (let p = 0; p < list.length; p++) {
        const ip = list[p],
          h = u[ip] * den;
        if (h) {
          b[ip] -= h * Rs;
          const ro = ip * n;
          for (let q = 0; q <= p; q++) S[ro + list[q]] -= h * u[list[q]];
        }
      }
      for (const ip of list) u[ip] = 0;
    }
    return { S, b, n, n0 };
  }
  /** The light, gains and maps for the face and poses as they stand: a few robust rounds. */
  light(views, rounds, hold) {
    const { lay } = this,
      n = lay.n;
    let cost = 0;
    for (let it = 0; it <= rounds; it++) {
      this.expect(views);
      cost = this.weigh(views, hold ? 1 : Math.max(1, (this.calls ? 1 : 3) * 0.7 ** it), hold);
      if (it === rounds) break;
      const { S, b } = this.build(views, false),
        rd = LO.ridge * this.sw + 1e-9;
      for (let p = lay.nG; p < n; p++) {
        S[p * n + p] += rd;
        b[p] -= rd * this.th[p];
      }
      for (let p = 0; p < lay.nG; p++) S[p * n + p] += 1e-6 * this.sw + 1e-12;
      const d = solve(S, b, n);
      let big = 0;
      for (let p = lay.nG; p < lay.b; p++) big = Math.max(big, Math.abs(d[p]));
      const k = big > 0.4 ? 0.4 / big : 1;
      for (let p = 0; p < n; p++) this.th[p] += k * d[p];
    }
    return cost;
  }
  /** Called by Refiner.step. Adds this term's share to A d = g, whose unknowns are the face (first) and each view's pose and expression. */
  all(fit, A, g, T) {
    const { C, V } = this,
      K = fit.habits.K,
      Q = fit.Q,
      B = fit.B,
      views = fit.views.filter((v) => v.pic && v.on),
      nv = views.length;
    if (!nv) return;
    if (this.every !== LO.every) this.pick(LO.every);
    const m = V.length;
    const PB = B,
      nG = LO.gain || !LO.share ? nv : 1,
      nK = LO.share ? 8 : 8 * nv,
      lay = {
        PB,
        nG,
        b: nG + nK,
        n: nG + nK + 6,
        g: (v) => (nG > 1 ? v : 0),
        k: (v) => nG + (LO.share ? 0 : 8 * v),
        key: [nv, nG, nK].join(),
      };
    if (!this.th || !this.lay || this.lay.key !== lay.key) {
      this.th = new Float64Array(lay.n);
      this.calls = 0;
      this.fresh = true;
    }
    this.lay = lay;
    const zero = (this.zero ||= new Float32Array(this.M.nex)),
      base = Float32Array.from(C.mesh(fit.x, zero));
    let seen = 0;
    for (const v of views) seen += this.look1(v, base).seen;
    this.seen = seen;
    if (seen < LO.min) return;
    if (this.fresh) {
      views.forEach((view, v) => {
        const q = [];
        for (let i = 0; i < m; i++) if (view.lk.ok[i]) q.push(view.lk.y[i]);
        q.sort((a, b) => a - b);
        this.th[lay.g(v)] = (nG > 1 ? 0 : this.th[0]) + (q[q.length >> 1] || 0) / (nG > 1 ? 1 : nv);
      });
      this.fresh = false;
    }
    this.light(views, this.calls ? LO.its : 8);
    this.calls++;
    // how each vertex's normal turns with the face, on the face without expression (the expressions here are slight)
    const N = C.normals(base),
      Nx = this.Nx,
      rows = this.rows,
      dn = new Float64Array(3 * K),
      rr = (v) => C.rowsOf(v);
    for (let i = 0; i < m; i++) {
      const v = V[i],
        ring = this.ring[i];
      let used = false;
      for (const view of views)
        if (view.lk.ok[i]) {
          used = true;
          break;
        }
      if (!used) continue;
      dn.fill(0);
      let n0 = 0,
        n1 = 0,
        n2 = 0;
      for (let q = 0; q < ring.length; q += 3) {
        const a = ring[q],
          bb = ring[q + 1],
          c = ring[q + 2],
          e0 = base[bb * 3] - base[a * 3],
          e1 = base[bb * 3 + 1] - base[a * 3 + 1],
          e2 = base[bb * 3 + 2] - base[a * 3 + 2],
          d0 = base[c * 3] - base[a * 3],
          d1 = base[c * 3 + 1] - base[a * 3 + 1],
          d2 = base[c * 3 + 2] - base[a * 3 + 2],
          ra = rr(a),
          rb = rr(bb),
          rc = rr(c);
        n0 += e1 * d2 - e2 * d1;
        n1 += e2 * d0 - e0 * d2;
        n2 += e0 * d1 - e1 * d0;
        for (let k = 0; k < K; k++) {
          const p0 = rb[k] - ra[k],
            p1 = rb[K + k] - ra[K + k],
            p2 = rb[2 * K + k] - ra[2 * K + k],
            q0 = rc[k] - ra[k],
            q1 = rc[K + k] - ra[K + k],
            q2 = rc[2 * K + k] - ra[2 * K + k];
          dn[k] += p1 * d2 - p2 * d1 + e1 * q2 - e2 * q1;
          dn[K + k] += p2 * d0 - p0 * d2 + e2 * q0 - e0 * q2;
          dn[2 * K + k] += p0 * d1 - p1 * d0 + e0 * q1 - e1 * q0;
        }
      }
      const l = Math.hypot(n0, n1, n2) || 1,
        a0 = N[v * 3],
        a1 = N[v * 3 + 1],
        a2 = N[v * 3 + 2],
        o = i * 3 * K;
      for (let k = 0; k < K; k++) {
        const on = a0 * dn[k] + a1 * dn[K + k] + a2 * dn[2 * K + k];
        Nx[o + k] = (dn[k] - on * a0) / l;
        Nx[o + K + k] = (dn[K + k] - on * a1) / l;
        Nx[o + 2 * K + k] = (dn[2 * K + k] - on * a2) / l;
      }
    }
    const { S, b, n, n0 } = this.build(views, true),
      rd = LO.ridge * this.sw + 1e-9;
    for (let p = lay.nG; p < lay.n; p++) {
      S[(n0 + p) * (n + 1)] += rd;
      b[n0 + p] -= rd * this.th[p];
    }
    for (let p = 0; p < lay.nG; p++) S[(n0 + p) * (n + 1)] += 1e-6 * this.sw + 1e-12;
    // take the light out
    for (let p = n - 1; p >= n0; p--) {
      const o = p * n,
        d = S[o + p];
      for (let a = 0; a < p; a++) {
        const h = S[o + a] / d;
        if (!h) continue;
        b[a] -= h * b[p];
        const ra = a * n;
        for (let z = 0; z <= a; z++) S[ra + z] -= h * S[o + z];
      }
    }
    const wt = Math.min(LO.most, LO.say / nv),
      at = (i) => {
        if (i < K) return i;
        const v = Math.floor((i - K) / PB);
        return Q + B * fit.views.indexOf(views[v]) + (i - K - v * PB);
      };
    for (let i = 0; i < n0; i++) {
      const a = at(i);
      g[a] += wt * b[i];
      for (let j = 0; j <= i; j++) A[a * T + at(j)] += wt * S[i * n + j];
    }
  }
}
/** Solve a symmetric positive system given by its lower half (Cholesky). */
function solve(A, b, n) {
  for (let i = 0; i < n; i++)
    for (let j = 0; j <= i; j++) {
      let s = A[i * n + j];
      for (let z = 0; z < j; z++) s -= A[i * n + z] * A[j * n + z];
      A[i * n + j] = i === j ? Math.sqrt(Math.max(1e-12, s)) : s / A[j * n + j];
    }
  for (let i = 0; i < n; i++) {
    let s = b[i];
    for (let z = 0; z < i; z++) s -= A[i * n + z] * b[z];
    b[i] = s / A[i * n + i];
  }
  for (let i = n - 1; i >= 0; i--) {
    let s = b[i];
    for (let z = i + 1; z < n; z++) s -= A[z * n + i] * b[z];
    b[i] = s / A[i * n + i];
  }
  return b;
}
