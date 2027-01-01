// The second, finer fit. It takes up to 24 kept views and solves for the face, every head pose and every
// expression together, from two kinds of evidence:
//   - Landmarks, after taking out the detector's habits. habits.bin.gz holds what was learnt from rendered
//     people: how far off each landmark is for a given head pose and face shape, and how that varies
//     from person to person and from picture to picture.
//   - The skin itself. 300 small patches are followed from view to view, and where they land pins
//     down the shape between the landmarks. How a patch moves doesn't depend on the detector at all.
// The face is the model's 50 numbers plus 90 smooth bumps for what the model can't make, each with a
// standard deviation of 1. Like the totals in fit.js, each view adds to one set of normal equations.
// It runs in a worker (refine-worker.js) because it takes longer than one frame of video.

const HALF = 6,
  STEP = 0.75,
  WIDE = 2, // the spacing in the first rounds, which reaches further. It narrows to STEP by the sixth
  SIDE = 2 * HALF + 1,
  PX = SIDE * SIDE; // a patch: 13 by 13 samples, 0.75 mm apart
const GAIN = 1; // how much of the detector's expression scores to believe
const LAND = 0.05; // the landmarks' say against the skin's, for a square mm of error
const PLAIN = 4,
  CALM = 4; // how hard to hold the face near the average one, and an expression near none. These and the line above were set on photos of ten scanned people
const LOOSE = 0.6,
  SLIDE = 3,
  NOISE = 0.3,
  LIKE = 6,
  HUBER = 2.5; // mm a patch may sit off the surface or along it, mm of matching error, samples per independent one, and where to stop trusting
const FACING = 0.45;
export const MOST = 24,
  ROUNDS = 8; // views at most, and rounds of work once they're all in

/** In place Cholesky of the lower half, then solve for b. Returns false if A isn't positive. */
function factor(A, n) {
  for (let i = 0; i < n; i++) {
    const ri = i * n;
    for (let j = 0; j <= i; j++) {
      const rj = j * n;
      let s = A[ri + j];
      for (let k = 0; k < j; k++) s -= A[ri + k] * A[rj + k];
      if (i === j) {
        if (!(s > 0)) return false;
        A[ri + i] = Math.sqrt(s);
      } else A[ri + j] = s / A[rj + j];
    }
  }
  return true;
}
function back(L, n, b) {
  for (let i = 0; i < n; i++) {
    let s = b[i];
    for (let k = 0; k < i; k++) s -= L[i * n + k] * b[k];
    b[i] = s / L[i * n + i];
  }
  for (let i = n - 1; i >= 0; i--) {
    const v = (b[i] /= L[i * n + i]);
    for (let k = 0; k < i; k++) b[k] -= L[i * n + k] * v;
  }
  return b;
}
const sym3 = (m) => {
  const [a, b, c, d, e, f] = m,
    A = d * f - e * e,
    B = c * e - b * f,
    C = b * e - c * d,
    D = a * A + b * B + c * C;
  return [A / D, B / D, C / D, (a * f - c * c) / D, (b * c - a * e) / D, (a * d - b * b) / D];
}; // xx xy xz yy yz zz
function turn(R, w) {
  const t = Math.hypot(...w);
  if (t < 1e-9) return R;
  const [x, y, z] = w.map((v) => v / t),
    c = Math.cos(t),
    s = Math.sin(t),
    d = 1 - c,
    E = [
      c + x * x * d,
      x * y * d - z * s,
      x * z * d + y * s,
      y * x * d + z * s,
      c + y * y * d,
      y * z * d - x * s,
      z * x * d - y * s,
      z * y * d + x * s,
      c + z * z * d,
    ],
    r = new Float64Array(9);
  for (let i = 0; i < 3; i++)
    for (let j = 0; j < 3; j++) for (let k = 0; k < 3; k++) r[i * 3 + j] += E[i * 3 + k] * R[k * 3 + j];
  return r;
}
const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);

/** What is known about the detector, unpacked from habits.bin.gz. */
export class Habits {
  constructor(buf) {
    const size = new DataView(buf).getUint32(0, true),
      head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, size)));
    Object.assign(this, head.set);
    let at = 4 + size;
    for (const [k, rows, cols] of head.tables) {
      const scale = new Float32Array(buf.slice(at, (at += rows * 4))),
        q = new Int8Array(buf, at, rows * cols),
        out = (this[k] = new Float32Array(rows * cols));
      at += rows * cols;
      for (let i = 0; i < rows; i++)
        for (let j = 0; j < cols; j++) out[i * cols + j] = q[i * cols + j] * scale[i];
    }
  }
  powers(R) {
    const y = Math.atan2(R[2], R[8]) / 0.8,
      p = Math.asin(clamp(-R[5], -1, 1)) / 0.4;
    return this.pairs.map(([i, j]) => y ** i * p ** j);
  }
  /** How far off the detector will put each landmark at this pose, in mm, for a face x. */
  bias(R, x, out = new Float64Array(this.m)) {
    const { m, C0, Cx, K, qi } = this,
      P = this.powers(R);
    out.fill(0);
    for (let a = 0; a < P.length; a++) for (let r = 0; r < m; r++) out[r] += P[a] * C0[a * m + r];
    for (let a = 0; a < qi.length; a++)
      for (let k = 0; k < K; k++) {
        const g = P[qi[a]] * x[k],
          o = (a * K + k) * m;
        if (Math.abs(g) > 1e-4) for (let r = 0; r < m; r++) out[r] += g * Cx[o + r];
      }
    return out;
  }
}

/** The smooth bumps: a Gaussian process along the outward direction, by way of 90 centres. */
export class Bumps {
  constructor(model, { centres, reach, size }) {
    const { mean } = model,
      n = (this.n = centres.length),
      L = new Float64Array(n * n);
    this.centres = centres.map((v) => [mean[v * 3], mean[v * 3 + 1], mean[v * 3 + 2]]);
    this.reach = reach;
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++)
        L[i * n + j] = this.near(this.centres[i], this.centres[j]) + (i === j ? 1e-3 : 0);
    factor(L, n);
    this.L = L;
    this.size = size;
  }
  near(a, b) {
    return Math.exp(
      -((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2) / (2 * this.reach * this.reach),
    );
  }
  way(p) {
    const a = [p[0], (p[1] + 20) * 0.4, p[2] + 20],
      l = Math.hypot(...a);
    return a.map((v) => v / l);
  }
  /** What each of the numbers does at a point of the average head, as a distance outwards. */
  row(p) {
    const { n, L } = this,
      b = this.centres.map((c) => this.near(c, p));
    for (let i = 0; i < n; i++) {
      let s = b[i];
      for (let k = 0; k < i; k++) s -= L[i * n + k] * b[k];
      b[i] = s / L[i * n + i];
    }
    return b.map((v) => v * this.size);
  }
  /** The bumps at every vertex. at: where to read each one, so that an eyeball moves in one piece. */
  spread(z, at, out) {
    const { n, L, centres, size } = this,
      w = Float64Array.from(z);
    for (let i = n - 1; i >= 0; i--) {
      const v = (w[i] /= L[i * n + i]);
      for (let k = 0; k < i; k++) w[k] -= L[i * n + k] * v;
    }
    const p = [0, 0, 0];
    for (let v = 0; v < at.length; v += 3) {
      p[0] = at[v];
      p[1] = at[v + 1];
      p[2] = at[v + 2];
      let s = 0;
      for (let i = 0; i < n; i++) {
        const c = centres[i],
          d = (c[0] - p[0]) ** 2 + (c[1] - p[1]) ** 2 + (c[2] - p[2]) ** 2;
        if (d < 9 * this.reach ** 2) s += w[i] * Math.exp(-d / (2 * this.reach ** 2));
      }
      s *= size;
      const q = this.way(p);
      out[v] = q[0] * s;
      out[v + 1] = q[1] * s;
      out[v + 2] = q[2] * s;
    }
    return out;
  }
}

/** A picture of skin with the slow changes from lighting taken out, cropped to the head. */
export function flatten(grey, w, h, sigma) {
  const a = new Float32Array(w * h);
  for (let i = 0; i < a.length; i++) a[i] = Math.log(Math.max(0, grey[i]) + 12) * 60;
  const r = Math.ceil(sigma * 3.5),
    k = Array.from({ length: r + 1 }, (_, i) => Math.exp((-i * i) / (2 * sigma * sigma))),
    sum = k.reduce((x, y, i) => x + (i ? 2 : 1) * y, 0),
    t = new Float32Array(a.length),
    b = new Float32Array(a.length);
  for (let i = 0; i <= r; i++) k[i] /= sum;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      let s = a[y * w + x] * k[0];
      for (let i = 1; i <= r; i++)
        s += k[i] * (a[y * w + (x < i ? 0 : x - i)] + a[y * w + (x + i >= w ? w - 1 : x + i)]);
      t[y * w + x] = s;
    }
  b.set(t);
  for (let i = 0; i < b.length; i++) b[i] *= k[0];
  for (let i = 1; i <= r; i++)
    for (let y = 0; y < h; y++) {
      const u = (y < i ? 0 : y - i) * w,
        d = (y + i >= h ? h - 1 : y + i) * w,
        o = y * w;
      for (let x = 0; x < w; x++) b[o + x] += k[i] * (t[u + x] + t[d + x]);
    }
  for (let i = 0; i < a.length; i++) a[i] -= b[i];
  return a;
}

export class Refiner {
  constructor(model, marks, habits) {
    Object.assign(this, { model, habits });
    const { K, points, m } = habits,
      { nv, mean, nid, id, idScale, nex, ex, exScale } = model,
      n = (this.n = marks.length),
      ne = (this.ne = habits.ne);
    this.bumps = new Bumps(model, habits);
    this.Q = K;
    this.B = 6 + ne;
    const rows = (v) => {
      const out = new Float32Array(3 * K),
        p = [mean[v * 3], mean[v * 3 + 1], mean[v * 3 + 2]],
        g = this.bumps.row(p),
        q = this.bumps.way(p);
      for (let a = 0; a < 3; a++) {
        for (let k = 0; k < nid; k++) out[a * K + k] = id[(k * nv + v) * 3 + a] * idScale[k];
        for (let k = 0; k < g.length; k++) out[a * K + nid + k] = q[a] * g[k];
      }
      return out;
    };
    this.rows = rows;
    const face = (v) => {
      const out = new Float32Array(3 * ne);
      for (let a = 0; a < 3; a++)
        for (let k = 0; k < nex; k++) {
          const e = ex[(k * nv + v) * 3 + a] * exScale[k];
          if (e) for (let j = 0; j < ne; j++) out[a * ne + j] += e * habits.Em[k * ne + j];
        }
      return out;
    };
    // Landmarks: where they are on the average face, and how the face, the bumps and the expressions move them.
    this.X0 = new Float64Array(n * 3);
    this.S = new Float32Array(n * 3 * K);
    this.E = new Float32Array(n * 3 * ne);
    this.EL = new Float32Array(n * 3 * nex);
    marks.forEach(([, v, b], i) => {
      for (let c = 0; c < 3; c++) {
        const r = rows(v[c]),
          e = face(v[c]);
        for (let a = 0; a < 3; a++) this.X0[i * 3 + a] += b[c] * mean[v[c] * 3 + a];
        for (let k = 0; k < 3 * K; k++) this.S[i * 3 * K + k] += b[c] * r[k];
        for (let k = 0; k < 3 * ne; k++) this.E[i * 3 * ne + k] += b[c] * e[k];
        for (let a = 0; a < 3; a++)
          for (let k = 0; k < nex; k++)
            this.EL[(i * 3 + a) * nex + k] += b[c] * ex[(k * nv + v[c]) * 3 + a] * exScale[k];
      }
    });
    // Patches: the vertices round each one, for its normal.
    this.np = points.length;
    const want = new Map(points.map((v, i) => [v, i])),
      ring = points.map(() => []),
      slot = new Map(),
      all = (this.all = []);
    const put = (v) => {
      if (!slot.has(v)) {
        slot.set(v, all.length);
        all.push(v);
      }
      return slot.get(v);
    };
    points.forEach(put);
    for (let t = 0; t < model.tri.length; t += 3) {
      if (model.mat[model.tri[t]] > 1) continue;
      const v = [0, 1, 2].map((k) => model.rv[model.tri[t + k]]);
      for (const c of v) if (want.has(c)) ring[want.get(c)].push(v.map(put));
    }
    this.ring = ring;
    this.F = new Float32Array(all.length * 3 * K);
    all.forEach((v, i) => this.F.set(rows(v), i * 3 * K));
    this.base = Float64Array.from(all.flatMap((v) => [mean[v * 3], mean[v * 3 + 1], mean[v * 3 + 2]]));
    this.P = new Float64Array(all.length * 3);
    this.Ep = new Float32Array(this.np * 3 * ne);
    points.forEach((v, i) => this.Ep.set(face(v), i * 3 * ne));
    this.EP = new Float32Array(this.np * 3 * nex);
    points.forEach((v, i) => {
      for (let a = 0; a < 3; a++)
        for (let k = 0; k < nex; k++) this.EP[(i * 3 + a) * nex + k] = ex[(k * nv + v) * 3 + a] * exScale[k];
    });
    this.weight = new Float32Array(PX);
    let s = 0;
    for (let y = 0, o = 0; y < SIDE; y++)
      for (let x = 0; x < SIDE; x++, o++)
        s += this.weight[o] = Math.exp(-((x - HALF) ** 2 + (y - HALF) ** 2) / (2 * (HALF * 0.6) ** 2));
    for (let o = 0; o < PX; o++) this.weight[o] /= s;
    this.reset();
  }
  reset() {
    this.prior = 1;
    this.guess = this.contours = this.look = null;
    this.x = new Float64Array(this.Q);
    this.views = [];
    this.turnsLeft = 0;
    this.A = null;
    this.followed = 0;
  }

  /**
   * Add a view. p: landmarks in pixels from the picture's centre, y up. w: expression weights. f: focal length.
   * keep: how much to believe each landmark. skin: { data, w, h, x, y, k } is the flattened picture: pixel (i, j) of it is at (x + i / k, y - j / k).
   * mask: (x, y) => is it bare skin there? box, probe: for the contours, see contour.js.
   */
  add({ p, w, f, keep, skin, mask, box, probe }) {
    const {
        n,
        model: { nex },
      } = this,
      v = {
        p,
        f,
        w,
        box,
        probe,
        skin,
        mask,
        keep: keep || new Float32Array(n).fill(1),
        e: new Float64Array(this.ne),
        L: new Float64Array(n * 3),
        M: new Float64Array(this.np * 3),
        on: true,
        H: null,
        settled: 0,
      };
    for (let i = 0; i < n * 3; i++) {
      let s = this.X0[i];
      for (let k = 0; k < nex; k++) if (w[k]) s += GAIN * w[k] * this.EL[i * nex + k];
      v.L[i] = s;
    }
    for (let i = 0; i < this.np * 3; i++) {
      let s = 0;
      for (let k = 0; k < nex; k++) if (w[k]) s += GAIN * w[k] * this.EP[i * nex + k];
      v.M[i] = s;
    }
    // First guess at the pose: a flat camera, as in fit.js.
    const A = new Float64Array(16),
      b = [new Float64Array(4), new Float64Array(4)],
      X = this.land(v);
    for (let i = 0; i < n; i++) {
      const r = [X[i * 3], X[i * 3 + 1], X[i * 3 + 2], 1],
        g = v.keep[i];
      for (let a = 0; a < 4; a++) {
        for (let c = 0; c < 4; c++) A[a * 4 + c] += g * r[a] * r[c];
        b[0][a] += g * r[a] * p[i * 2];
        b[1][a] += g * r[a] * p[i * 2 + 1];
      }
    }
    factor(A, 4);
    b.forEach((q) => back(A, 4, q));
    const len = (q) => Math.hypot(q[0], q[1], q[2]),
      s = (len(b[0]) + len(b[1])) / 2,
      u = b.map((q) => [q[0], q[1], q[2]].map((c) => c / len(q))),
      add = u[0].map((c, i) => c + u[1][i]),
      sub = u[0].map((c, i) => c - u[1][i]),
      la = Math.hypot(...add),
      ls = Math.hypot(...sub),
      a1 = add.map((c, i) => (c / la + sub[i] / ls) * Math.SQRT1_2),
      a2 = add.map((c, i) => (c / la - sub[i] / ls) * Math.SQRT1_2);
    v.R = Float64Array.from([
      ...a1,
      ...a2,
      a1[1] * a2[2] - a1[2] * a2[1],
      a1[2] * a2[0] - a1[0] * a2[2],
      a1[0] * a2[1] - a1[1] * a2[0],
    ]);
    v.t = [b[0][3] / s, b[1][3] / s, f / s];
    for (let k = 0; k < 3; k++) {
      const { N, g } = this.see(v, true),
        q = this.B,
        D = new Float64Array(q * q),
        h = new Float64Array(q);
      for (let i = 0; i < q; i++) {
        h[i] = g[this.Q + i] - (i > 5 ? CALM * v.e[i - 6] : 0);
        for (let j = 0; j < q; j++)
          D[i * q + j] = N[(this.Q + i) * (this.Q + q) + this.Q + j] + (i === j && i > 5 ? CALM : 0);
      }
      if (factor(D, q)) this.move(v, back(D, q, h));
      v.H = null;
    }
    this.views.push(v);
    this.turnsLeft = ROUNDS + (this.views.length > 5 ? 1 : 3);
    return v;
  }
  /** Landmark positions for the current face in one view. */
  land(v) {
    const {
        n,
        S,
        E,
        x,
        ne,
        habits: { K },
      } = this,
      X = new Float64Array(n * 3);
    for (let i = 0; i < n * 3; i++) {
      let s = v.L[i];
      for (let k = 0; k < K; k++) s += S[i * K + k] * x[k];
      for (let k = 0; k < ne; k++) s += E[i * ne + k] * v.e[k];
      X[i] = s;
    }
    return X;
  }
  move(v, d, o = 0) {
    let w = [d[o], d[o + 1], d[o + 2]].map((a) => clamp(a, -0.4, 0.4));
    v.R = turn(v.R, w);
    for (let a = 0; a < 3; a++) v.t[a] += d[o + 3 + a];
    for (let k = 0; k < this.ne; k++) v.e[k] += d[o + 6 + k];
    v.settled = Math.hypot(...w);
  }

  /** What one view's landmarks say: normal equations in the face, and this view's pose and expression. */
  see(v, fresh) {
    const { n, S, E, x, ne, Q, B, habits } = this,
      { K, m, C0, Cx, qi } = habits,
      { R, t, f, p, keep } = v,
      X = this.land(v),
      T = Q + B,
      e = new Float64Array(m);
    const redo = fresh || !v.H || v.settled > 0.004;
    const H = redo ? (v.H ||= new Float32Array(m * T)).fill(0) : v.H;
    if (redo) {
      const P = (v.pow = habits.powers(R));
      for (let a = 0; a < qi.length; a++) {
        const g = P[qi[a]];
        for (let k = 0; k < K; k++) {
          const o = (a * K + k) * m;
          for (let r = 0; r < m; r++) H[r * T + k] += g * Cx[o + r];
        }
      }
      v.c = new Float64Array(m);
      for (let a = 0; a < P.length; a++) for (let r = 0; r < m; r++) v.c[r] += P[a] * C0[a * m + r];
      v.own = new Float32Array(m * Q);
      for (let r = 0; r < m; r++) for (let k = 0; k < Q; k++) v.own[r * Q + k] = H[r * T + k];
    }
    for (let i = 0; i < n; i++) {
      const a = X[i * 3],
        b = X[i * 3 + 1],
        c = X[i * 3 + 2],
        cx = R[0] * a + R[1] * b + R[2] * c,
        cy = R[3] * a + R[4] * b + R[5] * c,
        cz = R[6] * a + R[7] * b + R[8] * c,
        dz = t[2] - cz,
        u = (cx + t[0]) / dz,
        w = (cy + t[1]) / dz,
        r = i * 2;
      e[r] = (p[r] / f - u) * dz - v.c[r];
      e[r + 1] = (p[r + 1] / f - w) * dz - v.c[r + 1];
      for (let k = 0; k < Q; k++) {
        e[r] -= v.own[r * Q + k] * x[k];
        e[r + 1] -= v.own[(r + 1) * Q + k] * x[k];
      }
      if (!redo) continue;
      const r0 = [R[0] + u * R[6], R[1] + u * R[7], R[2] + u * R[8]],
        r1 = [R[3] + w * R[6], R[4] + w * R[7], R[5] + w * R[8]],
        o = r * T,
        q = o + T,
        s = i * 3 * K,
        g = i * 3 * ne;
      for (let k = 0; k < K; k++) {
        const a = S[s + k],
          b = S[s + K + k],
          c = S[s + 2 * K + k];
        H[o + k] += r0[0] * a + r0[1] * b + r0[2] * c;
        H[q + k] += r1[0] * a + r1[1] * b + r1[2] * c;
      }
      for (let k = 0; k < ne; k++) {
        const a = E[g + k],
          b = E[g + ne + k],
          c = E[g + 2 * ne + k];
        H[o + Q + 6 + k] = r0[0] * a + r0[1] * b + r0[2] * c;
        H[q + Q + 6 + k] = r1[0] * a + r1[1] * b + r1[2] * c;
      }
      H.set([u * cy, cz - u * cx, -cy, 1, 0, -u], o + Q);
      H.set([-cz + w * cy, -w * cx, cx, 0, 1, -w], q + Q);
    }
    const W = (r) => LAND * keep[r >> 1],
      g = new Float64Array(T);
    let rr = 0;
    for (let r = 0; r < m; r++) {
      rr += e[r] * e[r] * keep[r >> 1];
      const h = W(r) * e[r],
        o = r * T;
      for (let k = 0; k < T; k++) g[k] += h * H[o + k];
    }
    v.rms = Math.sqrt(rr / m);
    if (redo) {
      const N = (v.N = new Float64Array(T * T));
      for (let r = 0; r < m; r++) {
        const o = r * T,
          w = W(r);
        for (let i = 0; i < T; i++) {
          const h = w * H[o + i],
            q = i * T;
          if (h) for (let j = 0; j <= i; j++) N[q + j] += h * H[o + j];
        }
      }
      for (let i = 0; i < T; i++) for (let j = 0; j < i; j++) N[j * T + i] = N[i * T + j];
    }
    return { N: v.N, g };
  }

  /** The patches for the current face: where each is, which way it faces, and two directions along it. */
  surface() {
    const {
      all,
      F,
      base,
      P,
      x,
      ring,
      np,
      habits: { K },
    } = this;
    for (let i = 0; i < all.length * 3; i++) {
      let s = base[i];
      for (let k = 0; k < K; k++) s += F[i * K + k] * x[k];
      P[i] = s;
    }
    const nor = new Float64Array(np * 3),
      a = new Float64Array(np * 3),
      b = new Float64Array(np * 3);
    for (let i = 0; i < np; i++) {
      let x = 0,
        y = 0,
        z = 0;
      for (const [p, q, r] of ring[i]) {
        const A = p * 3,
          B = q * 3,
          C = r * 3,
          e0 = P[B] - P[A],
          e1 = P[B + 1] - P[A + 1],
          e2 = P[B + 2] - P[A + 2],
          d0 = P[C] - P[A],
          d1 = P[C + 1] - P[A + 1],
          d2 = P[C + 2] - P[A + 2];
        x += e1 * d2 - e2 * d1;
        y += e2 * d0 - e0 * d2;
        z += e0 * d1 - e1 * d0;
      }
      let l = Math.hypot(x, y, z) || 1;
      x /= l;
      y /= l;
      z /= l;
      nor.set([x, y, z], i * 3);
      l = Math.hypot(x, z) || 1;
      const u = [-z / l, 0, x / l];
      a.set(u, i * 3);
      b.set([y * u[2], z * u[0] - x * u[2], -y * u[0]], i * 3);
    }
    return { nor, a, b };
  }
  /** How the skin curves at each patch, from the vertices round it: height = (k0 l l + 2 k1 l n + k2 n n) / 2 above the flat patch, l and n mm along it. */
  bend(nor, a, b) {
    const { P, ring, np } = this,
      out = new Float64Array(np * 3);
    for (let i = 0; i < np; i++) {
      const near = new Set(),
        N = [1e-3, 0, 0, 1e-3, 0, 1e-3],
        g = [0, 0, 0];
      for (const t of ring[i]) for (const j of t) if (j !== i) near.add(j);
      for (const j of near) {
        const d = [0, 1, 2].map((r) => P[j * 3 + r] - P[i * 3 + r]),
          on = (q) => d[0] * q[i * 3] + d[1] * q[i * 3 + 1] + d[2] * q[i * 3 + 2],
          l = on(a),
          n = on(b),
          up = on(nor),
          h = [(l * l) / 2, l * n, (n * n) / 2];
        for (let p = 0, z = 0; p < 3; p++) {
          g[p] += h[p] * up;
          for (let q = p; q < 3; q++) N[z++] += h[p] * h[q];
        }
      }
      const Y = sym3(N);
      out.set(
        [
          Y[0] * g[0] + Y[1] * g[1] + Y[2] * g[2],
          Y[1] * g[0] + Y[3] * g[1] + Y[4] * g[2],
          Y[2] * g[0] + Y[4] * g[1] + Y[5] * g[2],
        ].map((v) => clamp(v, -0.15, 0.15)),
        i * 3,
      );
    }
    return out;
  }
  /** How many views must show a patch before it counts: 2 when there are few, 4 when there are plenty. */
  get enough() {
    return clamp(Math.ceil(this.views.length / 6), 2, 4);
  }
  /** Follow each patch from view to view. */
  follow(gap = STEP) {
    const { views, np, P, Ep, ne, weight } = this,
      { nor, a, b } = (this.surf = this.surface()),
      nv = views.length,
      V = nv * np,
      d = new Float64Array(V * 2),
      seen = new Uint8Array(V),
      I = (this.patch ||= new Float32Array(MOST * np * PX)),
      at = (this.at = new Float64Array(V * 3)),
      last = new Float64Array(V),
      rv = new Float64Array(V),
      h = new Float64Array(np * 3);
    for (let v = 0; v < nv; v++) {
      const { R, t, M, e } = views[v];
      for (let i = 0; i < np; i++) {
        const o = (v * np + i) * 3;
        for (let q = 0; q < 3; q++) {
          let s = P[i * 3 + q] + M[i * 3 + q];
          for (let k = 0; k < ne; k++) s += Ep[(i * 3 + q) * ne + k] * e[k];
          at[o + q] = s;
        }
        const [x, y, z] = at.subarray(o, o + 3),
          c = [0, 1, 2].map((r) => R[r * 3] * x + R[r * 3 + 1] * y + R[r * 3 + 2] * z),
          w = [-t[0] - c[0], -t[1] - c[1], t[2] - c[2]],
          l = Math.hypot(...w),
          m = [0, 1, 2].map(
            (r) => R[r * 3] * nor[i * 3] + R[r * 3 + 1] * nor[i * 3 + 1] + R[r * 3 + 2] * nor[i * 3 + 2],
          );
        const k = views[v].f / (t[2] - c[2]);
        seen[v * np + i] =
          views[v].skin &&
          views[v].on &&
          (w[0] * m[0] + w[1] * m[1] + w[2] * m[2]) / l > FACING &&
          (!views[v].mask || views[v].mask((c[0] + t[0]) * k, (c[1] + t[1]) * k))
            ? 1
            : 0;
      }
    }
    const mean = new Float32Array(PX),
      gx = new Float32Array(PX),
      gy = new Float32Array(PX),
      curve = this.bend(nor, a, b),
      enough = this.enough;
    for (let turn = 0; turn < 3; turn++)
      for (let i = 0; i < np; i++) {
        let many = 0;
        mean.fill(0);
        for (let v = 0; v < nv; v++) {
          const g = v * np + i;
          if (!seen[g]) continue;
          const {
              R,
              t,
              f,
              skin: { data, w: sw, h: sh, x: sx, y: sy, k: sk },
            } = views[v],
            o = g * 3,
            A = [0, 1, 2].map(
              (r) => R[r * 3] * a[i * 3] + R[r * 3 + 1] * a[i * 3 + 1] + R[r * 3 + 2] * a[i * 3 + 2],
            ),
            Bq = [0, 1, 2].map(
              (r) => R[r * 3] * b[i * 3] + R[r * 3 + 1] * b[i * 3 + 1] + R[r * 3 + 2] * b[i * 3 + 2],
            ),
            C = [0, 1, 2].map((r) => R[r * 3] * at[o] + R[r * 3 + 1] * at[o + 1] + R[r * 3 + 2] * at[o + 2]),
            Nc = [0, 1, 2].map(
              (r) => R[r * 3] * nor[i * 3] + R[r * 3 + 1] * nor[i * 3 + 1] + R[r * 3 + 2] * nor[i * 3 + 2],
            ),
            k0 = curve[i * 3] / 2,
            k1 = curve[i * 3 + 1],
            k2 = curve[i * 3 + 2] / 2;
          let m = 0;
          const to = g * PX;
          for (let y = 0, q = 0; y < SIDE; y++) {
            const n = (y - HALF) * gap + d[g * 2 + 1];
            for (let x = 0; x < SIDE; x++, q++) {
              const l = (x - HALF) * gap + d[g * 2],
                up = k0 * l * l + k1 * l * n + k2 * n * n,
                dz = (f * sk) / (t[2] - C[2] - A[2] * l - Bq[2] * n - Nc[2] * up);
              let px = (C[0] + t[0] + A[0] * l + Bq[0] * n + Nc[0] * up) * dz - sx * sk,
                py = sy * sk - (C[1] + t[1] + A[1] * l + Bq[1] * n + Nc[1] * up) * dz;
              px = clamp(px, 0, sw - 1.001);
              py = clamp(py, 0, sh - 1.001);
              const X = px | 0,
                Y = py | 0,
                fx = px - X,
                fy = py - Y,
                k = Y * sw + X,
                z =
                  (data[k] * (1 - fx) + data[k + 1] * fx) * (1 - fy) +
                  (data[k + sw] * (1 - fx) + data[k + sw + 1] * fx) * fy;
              I[to + q] = z;
              m += weight[q] * z;
            }
          }
          let s = 0;
          for (let q = 0; q < PX; q++) s += weight[q] * (I[to + q] - m) ** 2;
          s = 1 / (Math.sqrt(s) + 2);
          for (let q = 0; q < PX; q++) mean[q] += I[to + q] = (I[to + q] - m) * s;
          many++;
        }
        if (many < enough) {
          for (let v = 0; v < nv; v++) seen[v * np + i] = 0;
          continue;
        }
        for (let q = 0; q < PX; q++) mean[q] /= many;
        let xx = 0,
          xy = 0,
          yy = 0;
        for (let y = 0, q = 0; y < SIDE; y++)
          for (let x = 0; x < SIDE; x++, q++) {
            const l = x ? q - 1 : q,
              r = x < SIDE - 1 ? q + 1 : q,
              u = y ? q - SIDE : q,
              c = y < SIDE - 1 ? q + SIDE : q;
            gx[q] = (mean[r] - mean[l]) / (r - l) / gap;
            gy[q] = (mean[c] - mean[u]) / ((c - u) / SIDE) / gap;
            xx += weight[q] * gx[q] * gx[q];
            xy += weight[q] * gx[q] * gy[q];
            yy += weight[q] * gy[q] * gy[q];
          }
        const det = xx * yy - xy * xy + 1e-6;
        h.set([xx, xy, yy], i * 3);
        for (let v = 0; v < nv; v++) {
          const g = v * np + i;
          if (!seen[g]) continue;
          let bx = 0,
            by = 0,
            s = 0;
          for (let q = 0, o = g * PX; q < PX; q++) {
            const r = I[o + q] - mean[q];
            s += weight[q] * r * r;
            bx -= weight[q] * gx[q] * r;
            by -= weight[q] * gy[q] * r;
          }
          const mx = clamp((yy * bx - xy * by) / det, -2, 2),
            my = clamp((xx * by - xy * bx) / det, -2, 2);
          d[g * 2] = clamp(d[g * 2] + mx, -6, 6);
          d[g * 2 + 1] = clamp(d[g * 2 + 1] + my, -6, 6);
          last[g] = Math.max(Math.abs(mx), Math.abs(my));
          rv[g] = s;
        }
      }
    // Where each patch was found, in the picture, and how sure that is along the two directions.
    const spot = (this.spot = new Float64Array(V * 2)),
      info = (this.info = new Float64Array(V * 3)),
      count = new Uint8Array(np),
      sum = 1 / weight.reduce((m, v) => Math.max(m, v), 0);
    let used = 0;
    for (let g = 0; g < V; g++)
      if (seen[g]) {
        if (rv[g] > 0.5 || last[g] > 0.6) seen[g] = 0;
        else count[g % np]++;
      }
    for (let v = 0; v < nv; v++) {
      const { R, t, f } = views[v];
      for (let i = 0; i < np; i++) {
        const g = v * np + i;
        if (!seen[g]) continue;
        if (count[i] < enough) {
          seen[g] = 0;
          continue;
        }
        used++;
        const l = d[g * 2],
          n = d[g * 2 + 1],
          up = (curve[i * 3] / 2) * l * l + curve[i * 3 + 1] * l * n + (curve[i * 3 + 2] / 2) * n * n,
          q = [0, 1, 2].map((r) => at[g * 3 + r] + a[i * 3 + r] * l + b[i * 3 + r] * n + nor[i * 3 + r] * up),
          dz = t[2] - (R[6] * q[0] + R[7] * q[1] + R[8] * q[2]);
        spot[g * 2] = (R[0] * q[0] + R[1] * q[1] + R[2] * q[2] + t[0]) / dz;
        spot[g * 2 + 1] = (R[3] * q[0] + R[4] * q[1] + R[5] * q[2] + t[1]) / dz;
        const k = sum / Math.max(rv[g], 0.02) / LIKE,
          A = h[i * 3] * k + 1e-3,
          B = h[i * 3 + 1] * k,
          C = h[i * 3 + 2] * k + 1e-3,
          D = A * C - B * B,
          a2 = C / D + NOISE ** 2,
          b2 = -B / D,
          c2 = A / D + NOISE ** 2,
          D2 = a2 * c2 - b2 * b2;
        info.set([c2 / D2, -b2 / D2, a2 / D2], g * 3);
      }
    }
    this.seen = seen;
    this.used = count.filter((c) => c >= enough).length;
    this.followed = used / V;
  }

  /** One step for everything at once. photo: use the patches too. */
  step(photo) {
    const {
        views,
        Q,
        B,
        np,
        ne,
        P,
        F,
        Ep,
        habits: { K },
      } = this,
      nv = views.length,
      T = Q + B * nv,
      A = new Float64Array(T * T),
      g = new Float64Array(T);
    for (let i = 0; i < Q; i++) {
      const q = PLAIN * this.prior;
      A[i * T + i] = q;
      g[i] = -q * this.x[i];
    }
    if (this.guess) {
      const { mu, P } = this.guess,
        N = mu.length,
        q = PLAIN * this.prior;
      for (let i = 0; i < N; i++) {
        let z = 0;
        A[i * T + i] = 0;
        for (let j = 0; j < N; j++) {
          const h = q * P[i * N + j];
          A[i * T + j] += h;
          z += h * (this.x[j] - mu[j]);
        }
        g[i] = -z;
      }
    } // hold the face near the guess, not the average, as tightly as the guess is usually right
    for (let v = 0; v < nv; v++) {
      const { N, g: h } = this.see(views[v]),
        o = Q + B * v,
        J = Q + B;
      for (let i = 0; i < B; i++) {
        const r = (o + i) * T;
        for (let j = 0; j <= i; j++) A[r + o + j] += N[(Q + i) * J + Q + j];
        g[o + i] += h[Q + i];
        if (i > 5) {
          A[r + o + i] += CALM;
          g[o + i] -= CALM * views[v].e[i - 6];
        }
      }
      if (this.contours && views[v].probe && views[v].on) this.contours.add(views[v], A, g, T, o);
      if (!views[v].on) continue;
      for (let i = 0; i < Q; i++) {
        const r = i * T;
        for (let j = 0; j <= i; j++) A[r + j] += N[i * J + j];
        g[i] += h[i];
      }
      for (let i = 0; i < B; i++) {
        const r = (o + i) * T;
        for (let j = 0; j < Q; j++) A[r + j] += N[(Q + i) * J + j];
      }
    }
    if (photo) {
      const { nor, a, b } = this.surface(),
        { seen, spot, info } = this,
        SP = new Float64Array(3 * K),
        res = new Float64Array(nv * 2),
        Wv = new Float64Array(nv * 3),
        Dv = new Float64Array(nv * 6),
        Jv = new Float64Array(nv * 2 * B),
        on = [],
        enough = this.enough;
      for (let i = 0; i < np; i++) {
        on.length = 0;
        for (let v = 0; v < nv; v++) if (seen[v * np + i]) on.push(v);
        if (on.length < enough) continue;
        const ni = nor.subarray(i * 3, i * 3 + 3),
          ai = a.subarray(i * 3, i * 3 + 3),
          bi = b.subarray(i * 3, i * 3 + 3);
        for (const v of on) {
          const { R, t, M, e } = views[v],
            q = [0, 1, 2].map((r) => {
              let s = P[i * 3 + r] + M[i * 3 + r];
              for (let k = 0; k < ne; k++) s += Ep[(i * 3 + r) * ne + k] * e[k];
              return s;
            }),
            c = [0, 1, 2].map((r) => R[r * 3] * q[0] + R[r * 3 + 1] * q[1] + R[r * 3 + 2] * q[2]),
            dz = t[2] - c[2],
            u = (c[0] + t[0]) / dz,
            w = (c[1] + t[1]) / dz,
            o = (v * np + i) * 2;
          res[v * 2] = (spot[o] - u) * dz;
          res[v * 2 + 1] = (spot[o + 1] - w) * dz;
          const D = Dv.subarray(v * 6, v * 6 + 6);
          for (let r = 0; r < 3; r++) {
            D[r] = R[r] + u * R[6 + r];
            D[3 + r] = R[3 + r] + w * R[6 + r];
          }
          const J = Jv.subarray(v * 2 * B, (v + 1) * 2 * B);
          J.set([u * c[1], c[2] - u * c[0], -c[1], 1, 0, -u]);
          J.set([-c[2] + w * c[1], -w * c[0], c[0], 0, 1, -w], B);
          for (let k = 0; k < ne; k++) {
            const x = Ep[i * 3 * ne + k],
              y = Ep[(i * 3 + 1) * ne + k],
              z = Ep[(i * 3 + 2) * ne + k];
            J[6 + k] = D[0] * x + D[1] * y + D[2] * z;
            J[B + 6 + k] = D[3] * x + D[4] * y + D[5] * z;
          }
          // Carry the sureness from the patch's own directions to the picture's.
          const p = D[0] * ai[0] + D[1] * ai[1] + D[2] * ai[2],
            q2 = D[0] * bi[0] + D[1] * bi[1] + D[2] * bi[2],
            r = D[3] * ai[0] + D[4] * ai[1] + D[5] * ai[2],
            s = D[3] * bi[0] + D[4] * bi[1] + D[5] * bi[2],
            dd = p * s - q2 * r || 1e-9,
            i0 = s / dd,
            i1 = -q2 / dd,
            i2 = -r / dd,
            i3 = p / dd,
            [I0, I1, I2] = info.subarray((v * np + i) * 3, (v * np + i) * 3 + 3);
          Wv[v * 3] = i0 * i0 * I0 + 2 * i0 * i2 * I1 + i2 * i2 * I2;
          Wv[v * 3 + 1] = i0 * i1 * I0 + (i0 * i3 + i1 * i2) * I1 + i2 * i3 * I2;
          Wv[v * 3 + 2] = i1 * i1 * I0 + 2 * i1 * i3 * I1 + i3 * i3 * I2;
        }
        // The patch may really sit a little off the surface, and further along it. Solve for that, then take it out.
        const l = 1 / LOOSE ** 2,
          s2 = 1 / SLIDE ** 2,
          S0 = [
            l * ni[0] * ni[0] + s2 * (1 - ni[0] * ni[0]),
            (l - s2) * ni[0] * ni[1],
            (l - s2) * ni[0] * ni[2],
            l * ni[1] * ni[1] + s2 * (1 - ni[1] * ni[1]),
            (l - s2) * ni[1] * ni[2],
            l * ni[2] * ni[2] + s2 * (1 - ni[2] * ni[2]),
          ];
        let Y, G, DD;
        for (let pass = 0; pass < 2; pass++) {
          DD = [0, 0, 0, 0, 0, 0];
          G = [0, 0, 0];
          for (const v of on) {
            const D = Dv.subarray(v * 6, v * 6 + 6),
              A0 = Wv[v * 3],
              A1 = Wv[v * 3 + 1],
              A2 = Wv[v * 3 + 2],
              x = res[v * 2],
              y = res[v * 2 + 1];
            let z = 0;
            for (let r = 0; r < 3; r++) {
              const p = D[r] * A0 + D[3 + r] * A1,
                q = D[r] * A1 + D[3 + r] * A2;
              G[r] += p * x + q * y;
              for (let c = r; c < 3; c++) DD[z++] += p * D[c] + q * D[3 + c];
            }
          }
          Y = sym3(DD.map((v, k) => v + S0[k]));
          if (pass) break;
          const de = [
            Y[0] * G[0] + Y[1] * G[1] + Y[2] * G[2],
            Y[1] * G[0] + Y[3] * G[1] + Y[4] * G[2],
            Y[2] * G[0] + Y[4] * G[1] + Y[5] * G[2],
          ];
          for (const v of on) {
            const D = Dv.subarray(v * 6, v * 6 + 6),
              x = res[v * 2] - D[0] * de[0] - D[1] * de[1] - D[2] * de[2],
              y = res[v * 2 + 1] - D[3] * de[0] - D[4] * de[1] - D[5] * de[2],
              chi = Math.sqrt(x * x * Wv[v * 3] + 2 * x * y * Wv[v * 3 + 1] + y * y * Wv[v * 3 + 2]);
            if (chi > HUBER) for (let k = 0; k < 3; k++) Wv[v * 3 + k] *= HUBER / chi;
          }
        }
        for (let k = 0; k < 3 * K; k++) SP[k] = F[i * 3 * K + k];
        // C = Y, so the change to the equations is J'(W - W D Y D' W)J. Work with the 3-vectors K = D'W J of each block.
        const full = [
            [DD[0], DD[1], DD[2]],
            [DD[1], DD[3], DD[4]],
            [DD[2], DD[4], DD[5]],
          ],
          y3 = [
            [Y[0], Y[1], Y[2]],
            [Y[1], Y[3], Y[4]],
            [Y[2], Y[4], Y[5]],
          ],
          mid = full.map((r, p) =>
            r.map((v, q) => {
              let s = v;
              for (let m = 0; m < 3; m++) for (let n = 0; n < 3; n++) s -= full[p][m] * y3[m][n] * full[n][q];
              return s;
            }),
          ),
          keep = full.map((r, p) =>
            r.map((_, q) => {
              let s = p === q ? 1 : 0;
              for (let m = 0; m < 3; m++) s -= full[p][m] * y3[m][q];
              return s;
            }),
          ),
          Gk = keep.map((r) => r[0] * G[0] + r[1] * G[1] + r[2] * G[2]); // (I - DD Y)
        for (let p = 0; p < K; p++) {
          const a = SP[p],
            b = SP[K + p],
            c = SP[2 * K + p],
            m0 = a * mid[0][0] + b * mid[1][0] + c * mid[2][0],
            m1 = a * mid[0][1] + b * mid[1][1] + c * mid[2][1],
            m2 = a * mid[0][2] + b * mid[1][2] + c * mid[2][2],
            r = p * T;
          for (let q = 0; q <= p; q++) A[r + q] += m0 * SP[q] + m1 * SP[K + q] + m2 * SP[2 * K + q];
          g[p] += a * Gk[0] + b * Gk[1] + c * Gk[2];
        }
        const KJ = on.map((v) => {
            const D = Dv.subarray(v * 6, v * 6 + 6),
              J = Jv.subarray(v * 2 * B, (v + 1) * 2 * B),
              out = new Float64Array(3 * B),
              [A0, A1, A2] = Wv.subarray(v * 3, v * 3 + 3);
            for (let r = 0; r < 3; r++) {
              const p = D[r] * A0 + D[3 + r] * A1,
                q = D[r] * A1 + D[3 + r] * A2;
              for (let k = 0; k < B; k++) out[r * B + k] = p * J[k] + q * J[B + k];
            }
            return out;
          }),
          yg = y3.map((r) => r[0] * G[0] + r[1] * G[1] + r[2] * G[2]);
        on.forEach((v, n) => {
          const o = Q + B * v,
            k1 = KJ[n],
            J = Jv.subarray(v * 2 * B, (v + 1) * 2 * B),
            A0 = Wv[v * 3],
            A1 = Wv[v * 3 + 1],
            A2 = Wv[v * 3 + 2],
            x = res[v * 2],
            y = res[v * 2 + 1],
            yk = new Float64Array(3 * B);
          for (let r = 0; r < 3; r++)
            for (let k = 0; k < B; k++)
              yk[r * B + k] = y3[r][0] * k1[k] + y3[r][1] * k1[B + k] + y3[r][2] * k1[2 * B + k];
          for (let k = 0; k < B; k++) {
            const r = (o + k) * T,
              p = J[k] * A0 + J[B + k] * A1,
              q = J[k] * A1 + J[B + k] * A2;
            g[o + k] += p * x + q * y - k1[k] * yg[0] - k1[B + k] * yg[1] - k1[2 * B + k] * yg[2];
            for (let j = 0; j <= k; j++) A[r + o + j] += p * J[j] + q * J[B + j];
            const c = [0, 1, 2].map(
              (m) => keep[m][0] * k1[k] + keep[m][1] * k1[B + k] + keep[m][2] * k1[2 * B + k],
            );
            for (let j = 0; j < K; j++) A[r + j] += c[0] * SP[j] + c[1] * SP[K + j] + c[2] * SP[2 * K + j];
            for (let u = 0; u <= n; u++) {
              const k2 = KJ[u],
                oo = Q + B * on[u],
                top = u === n ? k : B - 1,
                a0 = yk[k],
                a1 = yk[B + k],
                a2 = yk[2 * B + k];
              for (let j = 0; j <= top; j++)
                A[r + oo + j] -= a0 * k2[j] + a1 * k2[B + j] + a2 * k2[2 * B + j];
            }
          }
        });
      }
    }
    if (this.look) this.look.all(this, A, g, T); // render and compare, see look.js
    if (!factor(A, T)) return false;
    back(A, T, g);
    this.A = A;
    this.T = T;
    for (let i = 0; i < Q; i++) this.x[i] += g[i];
    for (let v = 0; v < nv; v++) this.move(views[v], g, Q + B * v);
    const r = views.map((v) => v.rms).sort((a, b) => a - b),
      most = 2.2 * r[r.length >> 1];
    for (const v of views) v.on = views.length < 4 || v.rms < most;
    return true;
  }
  /** Start the joint fit, once all the views are in. from: the face stage one found. It looks at the contours too, and holds the face near a guess at it, if there is one. */
  finish(contours, guess, from, look = null) {
    this.contours = contours;
    this.look = look;
    if (look) {
      look.th = null;
      for (const v of this.views) v.lk = null;
    }
    this.guess = guess;
    if (from) {
      this.x.fill(0);
      this.x.set(from);
    }
    for (const v of this.views) v.H = null;
    this.turnsLeft = ROUNDS;
  }
  /** What to multiply the face by, to put it back to the usual size. The pictures don't say how big a head is, and the fit drifts. */
  get scale() {
    const {
        F,
        base,
        np,
        x,
        habits: { K },
      } = this,
      n = np * 3,
      across = (x) => {
        const c = [0, 0, 0],
          p = new Float64Array(n);
        let s = 0;
        for (let i = 0; i < n; i++) {
          p[i] = base[i];
          if (x) for (let k = 0; k < K; k++) p[i] += F[i * K + k] * x[k];
          c[i % 3] += p[i] / np;
        }
        for (let i = 0; i < n; i++) s += (p[i] - c[i % 3]) ** 2;
        return Math.sqrt(s);
      };
    return (this.usual ||= across()) / across(x);
  }
  /** Do the next piece of work. Returns false when there is nothing left to do. */
  work() {
    if (!this.turnsLeft) return false;
    const photo = this.views.filter((v) => v.skin).length >= 3;
    if (!photo && this.turnsLeft > ROUNDS) {
      this.step(false);
      if (--this.turnsLeft === ROUNDS) this.turnsLeft = 0;
      return true;
    }
    if (this.turnsLeft > ROUNDS) this.step(false);
    else if (photo) {
      this.tell?.('skin');
      this.follow(STEP + (WIDE - STEP) * clamp((this.turnsLeft - 3) / (ROUNDS - 4), 0, 1));
      this.tell?.('solve');
      this.step(true);
      this.step(true);
    }
    this.turnsLeft--;
    return true;
  }
  /** Expected error in mm at some vertices, from the same equations. */
  expect(list) {
    const {
        A,
        T,
        Q,
        habits: { K },
      } = this,
      n = T,
      out = new Float32Array(list.length);
    this.kept ||= new Map();
    // Solve L'L z = row for the first K unknowns. They come first, so use the whole factor once per column.
    const inv = new Float64Array(K * K);
    for (let c = 0; c < K; c++) {
      const b = new Float64Array(n);
      b[c] = 1;
      back(A, n, b);
      for (let r = 0; r < K; r++) inv[r * K + c] = b[r];
    }
    list.forEach((v, i) => {
      let f = this.kept.get(v);
      if (!f) this.kept.set(v, (f = this.rows(v)));
      let e = 0;
      for (let a = 0; a < 3; a++)
        for (let p = 0; p < K; p++) {
          const h = f[a * K + p];
          if (!h) continue;
          let s = 0;
          for (let q = 0; q < K; q++) s += inv[p * K + q] * f[a * K + q];
          e += s * h;
        }
      out[i] = Math.sqrt(Math.max(0, e)) * this.habits.hope;
    });
    return out;
  }
}
