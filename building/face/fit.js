// Fits the morphable model to 2D landmarks, one video frame at a time.
//
// Shape: the Shape-Update algorithm of Faggian, Paplinski and Sherrah, "3D Morphable Model
// fitting from multiple views" (2008). Each view i adds Q'Q to A and Q'y to B, and
//     alpha = (A + n * eta * I)^-1 B
// minimises (1/n) sum |Q_i alpha - y_i|^2 + eta |alpha|^2. The cost of a solve never grows.
//
// Pose: an extended Kalman filter under a scaled orthographic camera with a linear first
// guess, after the same authors' "Using the EKF for 3D Morphable Model Parameter Estimation".
//
// Added for a webcam: the detector's expression scores are taken out before the shape is
// solved, points are corrected for perspective, and the part of each residual that a small
// change of pose could explain is projected out.
//
// Each view also has its own weight per point (0 to 1), a soft version of the paper's V_i, which
// picks the points a view uses. Points behind glasses, hair or a beard, or round the far side
// of the head, count for less in that view.
//
// On top of the 50 numbers, each landmark has a small offset of its own, solved from the same kind
// of running total, for what the model can't express. The prior keeps it near zero until several
// views agree. spread() gives the expected error that is left at any point of the face.
//
// Image points are in pixels from the image centre, x right and y up.

const SENSOR = 1.5; // mm, detector noise on top of each landmark's own spread
const LOOSE = 1; // mm, how far a landmark may sit from the model's surface before seeing any evidence
const COARSE = 4; // mm, how far to trust one view's measurement of that offset

export function solve(A, b, n, cols = 1) {
  // Cholesky, A symmetric positive definite
  const L = new Float64Array(n * n),
    x = Float64Array.from(b);
  for (let i = 0; i < n; i++)
    for (let j = 0; j <= i; j++) {
      let s = A[i * n + j];
      for (let k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
      L[i * n + j] = i === j ? Math.sqrt(Math.max(s, 1e-12)) : s / L[j * n + j];
    }
  for (let c = 0; c < cols; c++) {
    for (let i = 0; i < n; i++) {
      let s = x[i * cols + c];
      for (let k = 0; k < i; k++) s -= L[i * n + k] * x[k * cols + c];
      x[i * cols + c] = s / L[i * n + i];
    }
    for (let i = n - 1; i >= 0; i--) {
      let s = x[i * cols + c];
      for (let k = i + 1; k < n; k++) s -= L[k * n + i] * x[k * cols + c];
      x[i * cols + c] = s / L[i * n + i];
    }
  }
  return x;
}

const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a) => {
  const n = Math.hypot(...a) || 1;
  return a.map((v) => v / n);
};

function rotate(R, w) {
  // exp(w) * R
  const t = Math.hypot(...w);
  if (t < 1e-9) return R;
  const [x, y, z] = w.map((v) => v / t),
    c = Math.cos(t),
    s = Math.sin(t),
    d = 1 - c;
  const E = [
    c + x * x * d,
    x * y * d - z * s,
    x * z * d + y * s,
    y * x * d + z * s,
    c + y * y * d,
    y * z * d - x * s,
    z * x * d - y * s,
    z * y * d + x * s,
    c + z * z * d,
  ];
  const r = new Array(9);
  for (let i = 0; i < 3; i++)
    for (let j = 0; j < 3; j++)
      r[i * 3 + j] = E[i * 3] * R[j] + E[i * 3 + 1] * R[3 + j] + E[i * 3 + 2] * R[6 + j];
  const a = unit(r.slice(0, 3)),
    b2 = r.slice(3, 6),
    k = a[0] * b2[0] + a[1] * b2[1] + a[2] * b2[2];
  const b = unit(b2.map((v, i) => v - k * a[i]));
  return [...a, ...b, ...cross(a, b)];
}

/** Yaw and pitch in degrees. Yaw is positive when the subject turns to their own left. */
export const angles = (R) => [
  Math.atan2(R[2], R[8]) * 57.2958,
  Math.asin(Math.max(-1, Math.min(1, -R[5]))) * 57.2958,
];

export class Fitter {
  constructor(model, landmarks, { eta = 1 } = {}) {
    this.model = model;
    this.eta = eta;
    const n = (this.n = landmarks.length),
      K = (this.K = model.nid);
    this.index = landmarks.map((l) => l[0]);
    const mix = (src, off, [, v, b], a) =>
      src[off + v[0] * 3 + a] * b[0] + src[off + v[1] * 3 + a] * b[1] + src[off + v[2] * 3 + a] * b[2];
    this.X0 = new Float64Array(n * 3);
    this.S = new Float64Array(n * 3 * K);
    this.E = new Float64Array(n * 3 * model.nex);
    landmarks.forEach((l, i) => {
      for (let a = 0; a < 3; a++) {
        this.X0[i * 3 + a] = mix(model.mean, 0, l, a);
        for (let k = 0; k < K; k++)
          this.S[(i * 3 + a) * K + k] = mix(model.id, k * model.nv * 3, l, a) * model.idScale[k];
        for (let k = 0; k < model.nex; k++)
          this.E[(i * 3 + a) * model.nex + k] = mix(model.ex, k * model.nv * 3, l, a) * model.exScale[k];
      }
    });
    this.sd = landmarks.map((l) => Math.hypot(l[3], SENSOR));
    this.w = this.sd.map((s) => 1 / (s * s));
    const m = this.w.reduce((a, b) => a + b) / 120;
    this.w = this.w.map((v) => v / m); // as if there were 120 points, so eta keeps its meaning
    this.v = new Float64Array(n).fill(1);
    this.local = true;
    this.base = new Float64Array(n * 3);
    this.X = new Float64Array(n * 3);
    this.reset();
  }

  reset() {
    const K = this.K;
    this.A = new Float64Array(K * K);
    this.B = new Float64Array(K);
    this.alpha = new Float64Array(K);
    this.d = new Float64Array(this.n * 3);
    this.I = new Float64Array(this.n * 9);
    this.b = new Float64Array(this.n * 3);
    this.v.fill(1);
    this.views = [];
    this.pose = null;
    this.rms = 0;
    this.held = false;
  }

  /** Landmark positions for the current identity plus expression weights w. */
  shape(w) {
    const {
      n,
      K,
      X0,
      S,
      E,
      base,
      X,
      alpha,
      d,
      model: { nex },
    } = this;
    for (let i = 0; i < n * 3; i++) {
      let b = X0[i],
        s = 0;
      for (let k = 0; k < nex; k++) if (w[k] > 0.01) b += w[k] * E[i * nex + k];
      for (let k = 0; k < K; k++) s += alpha[k] * S[i * K + k];
      base[i] = b;
      X[i] = b + s + d[i];
    }
  }

  /** Undo perspective: what each point would measure under the scaled orthographic camera. */
  flatten(p, f) {
    const { n, X, pose } = this,
      q = Float64Array.from(p);
    if (pose)
      for (let i = 0; i < n; i++) {
        const z = pose.R[6] * X[i * 3] + pose.R[7] * X[i * 3 + 1] + pose.R[8] * X[i * 3 + 2],
          k = 1 - (z * pose.s) / f;
        q[i * 2] *= k;
        q[i * 2 + 1] *= k;
      }
    return q;
  }

  linearPose(q) {
    const { n, X, v } = this,
      M = new Float64Array(16),
      b = new Float64Array(8);
    for (let i = 0; i < n; i++) {
      const g = this.w[i] * v[i];
      const r = [X[i * 3], X[i * 3 + 1], X[i * 3 + 2], 1];
      for (let a = 0; a < 4; a++) {
        for (let c = 0; c < 4; c++) M[a * 4 + c] += g * r[a] * r[c];
        b[a * 2] += g * r[a] * q[i * 2];
        b[a * 2 + 1] += g * r[a] * q[i * 2 + 1];
      }
    }
    const x = solve(M, b, 4, 2),
      r1 = [x[0], x[2], x[4]],
      r2 = [x[1], x[3], x[5]];
    const s = (Math.hypot(...r1) + Math.hypot(...r2)) / 2,
      u1 = unit(r1),
      u2 = unit(r2);
    const p = unit(u1.map((v, i) => v + u2[i])),
      m = unit(u1.map((v, i) => v - u2[i])); // closest orthogonal pair
    const a = p.map((v, i) => (v + m[i]) * Math.SQRT1_2),
      c = p.map((v, i) => (v - m[i]) * Math.SQRT1_2);
    const P = new Float64Array(36);
    [0.01, 0.01, 0.01, 0.01, s * s * 25, s * s * 25].forEach((v, i) => {
      P[i * 7] = v;
    });
    this.pose = { R: [...a, ...c, ...cross(a, c)], s, t: [x[6], x[7]], P };
  }

  jacobian(i, out) {
    // d(x, y) / d(wx, wy, wz, log s, tx, ty), in mm
    const {
        X,
        pose: { R },
      } = this,
      x = X[i * 3],
      y = X[i * 3 + 1],
      z = X[i * 3 + 2];
    const u = R[0] * x + R[1] * y + R[2] * z,
      v = R[3] * x + R[4] * y + R[5] * z,
      d = R[6] * x + R[7] * y + R[8] * z;
    out[0] = 0;
    out[1] = d;
    out[2] = -v;
    out[3] = u;
    out[4] = 1;
    out[5] = 0;
    out[6] = -d;
    out[7] = 0;
    out[8] = u;
    out[9] = v;
    out[10] = 0;
    out[11] = 1;
    return [u, v];
  }

  ekf(q, dt) {
    const { pose, n, sd } = this,
      { s, t } = pose,
      J = new Float64Array(12);
    // Predict: the pose stays where it was, and its uncertainty grows with time.
    const P = pose.P,
      drift = [3, 3, 3, 0.6, 250 * s, 250 * s];
    for (let a = 0; a < 6; a++) P[a * 7] += (drift[a] * dt) ** 2;
    // Correct, in information form because there are far more measurements than states.
    const eye = new Float64Array(36);
    for (let a = 0; a < 6; a++) eye[a * 7] = 1;
    const I = solve(P, eye, 6, 6),
      g = new Float64Array(6);
    for (let i = 0; i < n; i++) {
      const uv = this.jacobian(i, J),
        r = (this.v[i] * 120) / n / (s * sd[i]) ** 2;
      for (let k = 0; k < 2; k++) {
        const e = q[i * 2 + k] - (s * uv[k] + t[k]),
          h = J.subarray(k * 6, k * 6 + 6);
        const H = [h[0] * s, h[1] * s, h[2] * s, h[3] * s, h[4], h[5]];
        for (let a = 0; a < 6; a++) {
          g[a] += r * H[a] * e;
          for (let b = 0; b < 6; b++) I[a * 6 + b] += r * H[a] * H[b];
        }
      }
    }
    const d = solve(I, g, 6);
    pose.P = solve(I, eye, 6, 6);
    pose.R = rotate(pose.R, d.subarray(0, 3));
    pose.s *= Math.exp(d[3]);
    pose.t = [t[0] + d[4], t[1] + d[5]];
  }

  error(q) {
    // weighted rms distance in mm
    const {
        n,
        w,
        pose: { s, t },
      } = this,
      J = new Float64Array(12);
    let e = 0,
      sum = 1e-9;
    for (let i = 0; i < n; i++) {
      const uv = this.jacobian(i, J);
      const g = w[i] * this.v[i];
      sum += g;
      e += g * (((q[i * 2] - t[0]) / s - uv[0]) ** 2 + ((q[i * 2 + 1] - t[1]) / s - uv[1]) ** 2);
    }
    return Math.sqrt(e / sum);
  }

  /** Track the pose in one frame. p: points, f: focal length in pixels, w: expression weights. */
  track(p, f, w, dt = 1 / 30) {
    this.shape(w);
    if (!this.pose) for (let k = 0; k < 3; k++) this.linearPose(this.flatten(p, f));
    this.ekf(this.flatten(p, f), dt);
    let q = this.flatten(p, f);
    this.rms = this.error(q);
    if (this.rms > 8) {
      this.linearPose(q);
      this.linearPose(this.flatten(p, f));
      this.ekf((q = this.flatten(p, f)), dt);
      this.rms = this.error(q);
    }
    this.q = q;
    return this.pose;
  }

  /** Is this pose far enough from the views already used to teach us something? */
  isNew(gap = 6, repeat = 2) {
    const [y, x] = angles(this.pose.R);
    return this.views.filter((v) => Math.hypot(v[0] - y, v[1] - x) < gap).length < repeat;
  }

  /** Shape-Update: fold the current frame into A and B, then solve for the identity. */
  addView() {
    const {
        n,
        K,
        S,
        v: seen,
        base,
        q,
        pose: { R, s, t },
      } = this,
      w = this.w.map((a, i) => a * seen[i]),
      W = K + 1,
      J = new Float64Array(12);
    const D = new Float64Array(n * 2 * W),
      H = new Float64Array(n * 2 * 6),
      G = new Float64Array(36),
      g = new Float64Array(6 * W);
    for (let i = 0; i < n; i++) {
      this.jacobian(i, J);
      H.set(J, i * 12);
      for (let c = 0; c < 2; c++) {
        const r0 = R[c * 3],
          r1 = R[c * 3 + 1],
          r2 = R[c * 3 + 2],
          o = (i * 2 + c) * W,
          a = i * 3 * K;
        for (let k = 0; k < K; k++) D[o + k] = r0 * S[a + k] + r1 * S[a + K + k] + r2 * S[a + 2 * K + k];
        D[o + K] =
          (q[i * 2 + c] - t[c]) / s - (r0 * base[i * 3] + r1 * base[i * 3 + 1] + r2 * base[i * 3 + 2]);
        if (this.local) {
          // the same view, as evidence about this landmark alone
          const g = seen[i] / COARSE ** 2,
            l = [r0, r1, r2];
          for (let a = 0; a < 3; a++) {
            this.b[i * 3 + a] += g * l[a] * D[o + K];
            for (let b = 0; b < 3; b++) this.I[i * 9 + a * 3 + b] += g * l[a] * l[b];
          }
        }
        for (let u = 0; u < 6; u++) {
          const h = w[i] * J[c * 6 + u];
          if (!h) continue;
          for (let v = 0; v < 6; v++) G[u * 6 + v] += h * J[c * 6 + v];
          for (let k = 0; k < W; k++) g[u * W + k] += h * D[o + k];
        }
      }
    }
    const C = solve(G, g, 6, W); // the pose change that best explains each column
    for (let r = 0; r < n * 2; r++) {
      const o = r * W;
      for (let u = 0; u < 6; u++) {
        const h = H[r * 6 + u];
        if (h) for (let k = 0; k < W; k++) D[o + k] -= h * C[u * W + k];
      }
      const wr = w[r >> 1],
        y = D[o + K];
      for (let a = 0; a < K; a++) {
        const da = wr * D[o + a];
        this.B[a] += da * y;
        for (let b = 0; b <= a; b++) this.A[a * K + b] += da * D[o + b];
      }
    }
    this.views.push(angles(R));
    return this.solve();
  }

  /** alpha = (A + n * eta * I)^-1 B. Cheap, so eta can change at any time. */
  solve() {
    const { K } = this;
    if (this.held) return this.alpha; // refine.js has taken over
    const M = Float64Array.from(this.A),
      N = this.views.length;
    for (let a = 0; a < K; a++) {
      for (let b = 0; b < a; b++) M[b * K + a] = M[a * K + b];
      M[a * K + a] += N * this.eta;
    }
    this.alpha = solve(M, this.B, K);
    this.M = M;
    if (this.local) this.offsets();
    return this.alpha;
  }

  /** What each landmark still disagrees about once the model has done its best. */
  offsets() {
    const { n, K, S, alpha, I, b, d } = this;
    for (let i = 0; i < n; i++) {
      const o = i * 9,
        x = [0, 0, 0],
        A = I.slice(o, o + 9),
        y = b.slice(i * 3, i * 3 + 3);
      for (let a = 0; a < 3; a++) for (let k = 0; k < K; k++) x[a] += S[(i * 3 + a) * K + k] * alpha[k];
      for (let a = 0; a < 3; a++) {
        for (let c = 0; c < 3; c++) y[a] -= A[a * 3 + c] * x[c];
        A[a * 4] += 1 / LOOSE ** 2;
      }
      d.set(solve(A, y, 3), i * 3);
    }
  }

  /**
   * Expected distance in mm between the fit and the real face at some points, before seeing anything
   * and now. rows: how each coordinate of each point moves with alpha, like S.
   * The fit is the peak of a Gaussian whose covariance is n * eta * (A + n * eta * I)^-1.
   */
  spread(rows) {
    const { K } = this,
      N = this.views.length,
      m = rows.length / K / 3,
      now = new Float32Array(m);
    let P;
    if (N) {
      const eye = new Float64Array(K * K);
      for (let a = 0; a < K; a++) eye[a * K + a] = N * this.eta;
      P = solve(this.M, eye, K, K);
    }
    for (let i = 0; i < m; i++) {
      let e = 0;
      for (let a = 0; a < 3; a++) {
        const o = (i * 3 + a) * K;
        for (let k = 0; k < K; k++) {
          let s = 0;
          if (P) for (let l = 0; l < K; l++) s += P[k * K + l] * rows[o + l];
          else s = rows[o + k];
          e += s * rows[o + k];
        }
      }
      now[i] = Math.sqrt(e);
    }
    return now;
  }
}
