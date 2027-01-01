// Gives the head hair, which the face model doesn't have.
//
// Hair is a second surface outside the scalp, described by its distance from a line up the middle of
// the head, in every direction. What is learnt, and how:
//   - Where hair shows, and where skin does: running totals, as in the face fit.
//   - How far it stands out: from outlines. Up to 24 views are kept, each as the distance to the edge of
//     the hair along 168 lines drawn out from the head. The surface is drawn into every kept view, and the
//     parts of it that make the outline there are moved to where the edge really was. Nothing may
//     stick out past the edge in any view.
//   - Which way the strands run: from the direction of fine lines in the picture, as running totals.
// Outlines only fix some places, so the rest comes from the smoothest surface that agrees with them, with a
// small pull towards the same place on the other side of the head, and towards the usual thickness.
import { BOX } from './segment.js';

export const TH = 128,
  RW = 88; // directions round the head, and rows from the chest to the crown
export const LOW = 48,
  H = 215;
const C = [0, 45, 8],
  FINE = 320; // rows below the centre, how far down they go (mm), the centre, pixels across the picture read
const ARC = 60,
  LEVELS = 54,
  RAYS = ARC + 2 * LEVELS,
  KEEP = 24; // lines to the outline: fanned out above the centre, and level on each side below it
const N = TH * RW,
  STRANDS = 13000,
  STEPS = 9;
const clamp = (v, a, b) => (v < a ? a : v > b ? b : v),
  smooth = (a, b, x) => {
    const t = clamp((x - a) / (b - a), 0, 1);
    return t * t * (3 - 2 * t);
  };
const at = (i, j) => j * TH + (((i % TH) + TH) % TH);
function random(seed) {
  let s = seed;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Row and column of a point, and its distance out. Column 0 is the back of the head. */
function place(x, y, z, out) {
  const a = x - C[0],
    b = y - C[1],
    c = z - C[2],
    flat = Math.hypot(a, c);
  out[0] = ((Math.atan2(a, -c) / (2 * Math.PI) + 1) % 1) * TH;
  if (b >= 0) {
    out[1] = LOW + (Math.atan2(b, flat) / (Math.PI / 2)) * (RW - 1 - LOW);
    out[2] = Math.hypot(flat, b);
  } else {
    out[1] = Math.max(0, (1 + b / H) * LOW);
    out[2] = flat;
  }
  return out;
}

export class Hair {
  constructor(model) {
    this.model = model;
    this.dir = new Float32Array(N * 3);
    this.from = new Float32Array(RW);
    for (let j = 0; j < RW; j++)
      for (let i = 0; i < TH; i++) {
        const t = (i / TH) * 2 * Math.PI,
          p = (Math.max(0, (j - LOW) / (RW - 1 - LOW)) * Math.PI) / 2,
          o = at(i, j) * 3;
        this.from[j] = j < LOW ? C[1] - H * (1 - j / LOW) : C[1];
        this.dir[o] = Math.sin(t) * Math.cos(p);
        this.dir[o + 1] = Math.sin(p);
        this.dir[o + 2] = -Math.cos(t) * Math.cos(p);
      }
    for (const k of [
      'deep',
      'scalp',
      'cap',
      'cov',
      'covW',
      'r',
      'show',
      'sure',
      'tmp',
      'line',
      'y',
      'want',
      'hold',
      'flat',
    ])
      this[k] = new Float32Array(N);
    for (const [k, d] of [
      ['pos', 3],
      ['under', 3],
      ['nor', 3],
      ['flow', 3],
      ['lines', 6],
      ['run', 6],
    ])
      this[k] = new Float32Array(N * d);
    this.way = new Uint8Array(N * 4);
    this.long = 20;
    this.keys = [];
    this.reach = new Float32Array(RAYS);
    this.ext = new Float32Array(N);
    this.ray = new Int16Array(N);
    this.fine = Object.assign(document.createElement('canvas'), { width: FINE, height: FINE }).getContext(
      '2d',
      { willReadFrequently: true },
    );
    this.grey = new Float32Array(FINE * FINE);
    // Each strand keeps its own start, length, height and shade.
    const r = random(7);
    this.seed = Array.from({ length: STRANDS }, () => {
      const y = 2 * r() - 0.55;
      return {
        i: r() * TH,
        j:
          y > 0 && r() < 0.62
            ? LOW + (Math.asin(Math.min(1, r())) / (Math.PI / 2)) * (RW - 1 - LOW)
            : r() * LOW,
        back: r() * 0.5,
        long: 26 + 44 * r(),
        lift: r(),
        wide: 0.2 + 0.3 * r(),
        tint: r(),
        phase: r() * 6.28,
        stray: r() < 0.07 ? 2 + 7 * r() * r() : 0,
      };
    });
    this.strand = new Float32Array(STRANDS * (STEPS + 1) * 3);
    this.width = new Float32Array(STRANDS * (STEPS + 1));
    this.reset();
  }
  place(x, y, z, out) {
    return place(x, y, z, out);
  }
  reset() {
    for (const k of ['cov', 'covW', 'show', 'sure', 'lines', 'width', 'y']) this[k].fill(0);
    this.keys.length = 0;
    this.usual = 9;
    this.miss = 0;
    this.amount = 0;
    this.next = 0;
    this.views = 0;
    this.ready = false;
    this.shaped = false;
    this.curl = 0;
    this.combed = 0;
    this.tone = [0.05, 0.035, 0.025];
  }

  /** Find the scalp: the outermost part of the head in each direction. */
  measureHead(verts) {
    const { scalp, model } = this,
      { rv, tri, mat } = model,
      uv = (this.uv ||= new Float32Array(rv.length * 3)),
      q = [0, 0, 0];
    scalp.fill(0);
    for (let i = 0; i < rv.length; i++) {
      const v = rv[i] * 3;
      place(verts[v], verts[v + 1], verts[v + 2], q);
      uv[i * 3] = q[0];
      uv[i * 3 + 1] = q[1];
      uv[i * 3 + 2] = q[2];
    }
    for (let t = 0; t < tri.length; t += 3) {
      const a = tri[t] * 3,
        b = tri[t + 1] * 3,
        c = tri[t + 2] * 3;
      if (mat[tri[t]] > 1) continue;
      let ax = uv[a],
        bx = uv[b],
        cx = uv[c];
      if (Math.max(ax, bx, cx) - Math.min(ax, bx, cx) > TH / 2) {
        if (ax < TH / 2) ax += TH;
        if (bx < TH / 2) bx += TH;
        if (cx < TH / 2) cx += TH;
      }
      const ay = uv[a + 1],
        by = uv[b + 1],
        cy = uv[c + 1],
        area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
      if (Math.abs(area) < 1e-9) continue;
      for (let y = Math.ceil(Math.min(ay, by, cy)); y <= Math.max(ay, by, cy); y++)
        for (let x = Math.ceil(Math.min(ax, bx, cx)); x <= Math.max(ax, bx, cx); x++) {
          const v = ((x - ax) * (cy - ay) - (cx - ax) * (y - ay)) / area,
            w = ((bx - ax) * (y - ay) - (x - ax) * (by - ay)) / area,
            u = 1 - v - w;
          if (u < -0.01 || v < -0.01 || w < -0.01) continue;
          const o = at(x, y),
            r = u * uv[a + 2] + v * uv[b + 2] + w * uv[c + 2];
          if (r > scalp[o]) scalp[o] = r;
        }
    }
    // Close the few gaps at the crown, then let long hair hang from the widest part of the head and not follow the neck in.
    for (let j = 0; j < RW; j++)
      for (let i = 0; i < TH; i++) {
        const o = at(i, j);
        if (!scalp[o]) {
          let s = 0,
            n = 0;
          for (let d = 1; d < 9; d++)
            for (const p of [
              at(i + d, j),
              at(i - d, j),
              at(i, Math.max(0, j - d)),
              at(i, Math.min(RW - 1, j + d)),
            ])
              if (scalp[p]) {
                s += scalp[p];
                n++;
              }
          scalp[o] = n ? s / n : 90;
        }
      }
    this.cap.set(scalp);
    this.blur(this.cap, 3);
    const hang = this.hangs || 0;
    for (let j = LOW - 10; j >= 0; j--)
      for (let i = 0; i < TH; i++) {
        const o = at(i, j);
        this.cap[o] = Math.max(
          this.cap[o],
          hang * Math.max(Math.min(scalp[o], 70), this.cap[at(i, j + 1)] - 0.35),
        );
      }
    this.shaped = true;
  }
  /** A bare patch above the ears that hair surrounds is a hole in what the camera saw, not a bald spot: bare skin up there joins up with the face. */
  fill(v) {
    const seen = (this.mark ||= new Uint8Array(N)),
      todo = (this.todo ||= new Int32Array(N));
    let n = 0;
    seen.fill(0);
    for (let o = 0; o <= LOW * TH + TH - 1; o++)
      if (v[o] < 0.5) {
        seen[o] = 1;
        todo[n++] = o;
      }
    while (n) {
      const o = todo[--n],
        j = (o / TH) | 0,
        i = o % TH;
      for (const p of [at(i - 1, j), at(i + 1, j), j > 0 ? o - TH : o, j < RW - 1 ? o + TH : o])
        if (!seen[p] && v[p] < 0.5) {
          seen[p] = 1;
          todo[n++] = p;
        }
    }
    for (let o = LOW * TH; o < N; o++) if (v[o] < 0.5 && !seen[o]) v[o] = 1;
  }
  /** Fill small holes. */
  close(a) {
    const b = this.tmp;
    for (const most of [1, 1, 0, 0]) {
      for (let j = 0; j < RW; j++)
        for (let i = 0; i < TH; i++) {
          const l = a[at(i - 1, j)],
            r = a[at(i + 1, j)],
            d = a[at(i, Math.max(0, j - 1))],
            u = a[at(i, Math.min(RW - 1, j + 1))],
            m = a[at(i, j)];
          b[at(i, j)] = most ? Math.max(l, r, d, u, m) : Math.min(l, r, d, u, m);
        }
      a.set(b);
    }
  }
  blur(a, turns) {
    const b = this.tmp;
    for (let t = 0; t < turns; t++) {
      for (let j = 0; j < RW; j++)
        for (let i = 0; i < TH; i++)
          b[at(i, j)] =
            (2 * a[at(i, j)] +
              a[at(i - 1, j)] +
              a[at(i + 1, j)] +
              a[at(i, Math.max(0, j - 1))] +
              a[at(i, Math.min(RW - 1, j + 1))]) /
            6;
      a.set(b);
    }
    const top = (RW - 1) * TH;
    let m = 0;
    for (let i = 0; i < TH; i++) m += a[top + i] / TH;
    for (let i = 0; i < TH; i++) a[top + i] = m;
  }

  /** Learn from one frame. still: the picture. parts: the sorted picture, from segment.js. */
  look(still, pose, f, { data, crop }, verts, light) {
    if (!this.shaped || this.views % 20 === 0) this.measureHead(verts);
    this.views++;
    const { R, s, t } = pose,
      W = still.width,
      Ht = still.height,
      { dir, from, cov, covW, cap, r } = this,
      q = [0, 0];
    const see = (x, y, z) => {
      const d = 1 - ((R[6] * x + R[7] * y + R[8] * z) * s) / f;
      q[0] = ((R[0] * x + R[1] * y + R[2] * z) * s) / d + t[0] / d;
      q[1] = ((R[3] * x + R[4] * y + R[5] * z) * s) / d + t[1] / d;
    };
    // What the camera shows at a point: 1 for hair, 0 for anything else, or -1 outside the picture.
    const part = (k) => {
      const x = q[0] / W + 0.5,
        y = q[1] / Ht + 0.5;
      if (x < 0.005 || y < 0.005 || x > 0.995 || y > 0.995) return -1;
      const u = (((x - crop[0]) / crop[2]) * BOX) | 0,
        v = (((y - crop[1]) / crop[3]) * BOX) | 0;
      if (u < 0 || v < 0 || u >= BOX || v >= BOX) return -1;
      return data[(v * BOX + u) * 4 + k] / 255;
    };
    for (let j = 1; j < RW - 1; j++) {
      const y0 = from[j];
      for (let i = 0; i < TH; i++) {
        const o = j * TH + i,
          dx = dir[o * 3],
          dy = dir[o * 3 + 1],
          dz = dir[o * 3 + 2],
          face = R[6] * dx + R[7] * dy + R[8] * dz;
        if (face > 0.12) {
          // seen from the front
          const d = this.ready ? r[o] : cap[o] + 4;
          see(C[0] + dx * d, y0 + dy * d, C[2] + dz * d);
          const h = part(1);
          if (h >= 0) {
            const w = face * face;
            covW[o] = Math.min(6, covW[o] + w);
            cov[o] += ((h - cov[o]) * w) / covW[o];
          }
        }
      }
    }
    this.keep({ R: [...R], s, t: [...t], f }, see, q, part);
    // Where the surface is side-on, the outline says whether hair is there, even on parts that never face the camera.
    const { rim, o: mid, up } = this.keys[this.latest];
    for (let o = TH; o < N - TH; o++) {
      const dx = dir[o * 3],
        dy = dir[o * 3 + 1],
        dz = dir[o * 3 + 2],
        face = R[6] * dx + R[7] * dy + R[8] * dz,
        w = (Math.sqrt(1 - face * face) - 0.96) / 0.04;
      if (w <= 0) continue;
      const d = cap[o];
      see(C[0] + dx * d, from[(o / TH) | 0] + dy * d, C[2] + dz * d);
      const u = (q[0] - mid[0]) / s,
        v = (q[1] - mid[1]) / s,
        h = u * up[0] + v * up[1],
        a = u * up[1] - v * up[0],
        g = ((-h / H) * LEVELS) | 0;
      if (h < 0 && g >= LEVELS) continue;
      let m =
        rim[
          h >= 0
            ? Math.min(ARC - 1, ((Math.atan2(h, a) / Math.PI) * ARC) | 0)
            : ARC + g + (a > 0 ? 0 : LEVELS)
        ];
      const far = h >= 0 ? Math.hypot(h, a) : Math.abs(a);
      if (m === -1) continue;
      if (m < -1) m = -m - 2;
      const k = 0.5 * w * w;
      covW[o] = Math.min(6, covW[o] + k);
      cov[o] += (((m > far - 1 ? 1 : 0) - cov[o]) * k) / covW[o];
    }
    this.solve();
    if (this.amount > 0.02) this.comb(still, pose, f, see, q, part, light);
  }

  /** Keep this view's outline: how far out the hair's edge is along each line, in mm. -1: can't tell, -2 - d: skin is further out than the hair, which ends at d. 0: nothing there. */
  keep(view, see, q, part) {
    see(...C);
    const o = [...q];
    see(C[0], C[1] - 100, C[2]);
    const ax = o[0] - q[0],
      ay = o[1] - q[1],
      l = Math.hypot(ax, ay) || 1,
      { s } = view;
    const up = [ax / l, ay / l],
      rim = (view.rim = new Float32Array(RAYS).fill(-1));
    view.o = o;
    view.up = up;
    for (let n = 0; n < RAYS; n++) {
      // Above the centre, lines fan out from it. Below, they run level from the axis of the head.
      const a = ((n + 0.5) / ARC) * Math.PI,
        side = n < ARC + LEVELS ? 1 : -1,
        [x, y, w] =
          n < ARC ? [Math.cos(a), Math.sin(a), 0] : [side, 0, (-(((n - ARC) % LEVELS) + 0.5) * H) / LEVELS];
      const dx = (x * up[1] + y * up[0]) * s,
        dy = (-x * up[0] + y * up[1]) * s,
        bx = o[0] + w * up[0] * s,
        by = o[1] + w * up[1] * s;
      let last = -1,
        bare = -1,
        gap = 0,
        was = 0,
        edge = false;
      for (let d = n < ARC ? 30 : 0; d < 240; d += 1.5) {
        q[0] = bx + dx * d;
        q[1] = by + dy * d;
        const hair = part(1);
        if (hair < 0) {
          edge = gap < 6;
          break;
        }
        if (hair > 0.5) {
          last = d;
          gap = 0;
        } else {
          if (last >= 0 && gap === 0) last += (1.5 * (was - 0.5)) / Math.max(0.01, was - hair);
          if (part(2) > 0.5) {
            bare = d;
            gap = Math.min(gap, 1);
          } else if (++gap > (n < ARC || last >= 0 ? 7 : 60)) break;
        }
        was = hair;
      }
      rim[n] = edge ? -1 : bare > last + 5 ? -2 - Math.max(0, last) : Math.max(0, last);
    }
    const { keys } = this,
      yaw = Math.atan2(view.R[2], view.R[8]),
      tip = Math.asin(clamp(-view.R[5], -1, 1));
    view.at = [yaw, tip];
    let near = 0,
      least = 1e9;
    keys.forEach((k, i) => {
      const d = Math.hypot(k.at[0] - yaw, k.at[1] - tip);
      if (d < least) {
        least = d;
        near = i;
      }
    }); // A view almost the same as one already kept is averaged with it, so that one bad picture can't undo a good one.
    if (least < 0.06) {
      const old = keys[near];
      view.seen = old.seen + 1;
      for (let n = 0; n < RAYS; n++) {
        const a = old.rim[n],
          b = rim[n];
        if (b === -1) rim[n] = a;
        else if (a > 0 && b > 0)
          rim[n] = a + (b - a) / (Math.abs(b - a) > 8 ? Math.max(2, view.seen) : Math.min(4, view.seen));
      }
    } else view.seen = 1;
    if (least < 0.06 || keys.length >= KEEP) keys[(this.latest = near)] = view;
    else this.latest = keys.push(view) - 1;
  }
  /** Draw the surface into a kept view. Fills ext, how far out each place is along its line, and reach, the outline. */
  outline({ R, s, t, f, o, up }) {
    const { pos, edge, ext, ray, reach } = this;
    reach.fill(-1);
    for (let k = TH; k < N; k++) {
      ray[k] = -1;
      if (edge[k] < 0.45) continue;
      const x = pos[k * 3],
        y = pos[k * 3 + 1],
        z = pos[k * 3 + 2],
        d = (1 - ((R[6] * x + R[7] * y + R[8] * z) * s) / f) * s,
        u = ((R[0] * x + R[1] * y + R[2] * z) * s) / d + ((t[0] * s) / d - o[0]) / s,
        v = ((R[3] * x + R[4] * y + R[5] * z) * s) / d + ((t[1] * s) / d - o[1]) / s;
      const h = u * up[0] + v * up[1],
        a = u * up[1] - v * up[0];
      let n, e;
      if (h >= 0) {
        n = Math.min(ARC - 1, ((Math.atan2(h, a) / Math.PI) * ARC) | 0);
        e = Math.hypot(h, a);
      } else {
        const g = ((-h / H) * LEVELS) | 0;
        if (g >= LEVELS) continue;
        n = ARC + g + (a > 0 ? 0 : LEVELS);
        e = Math.abs(a);
      }
      ray[k] = n;
      ext[k] = e;
      if (e > reach[n]) reach[n] = e;
    }
  }
  /** Move the surface to agree with every outline kept, and keep it smooth in between. */
  carve(first) {
    const { want, hold, flat, y, r, cap, sure, keys, ext, ray, reach, dir } = this;
    want.fill(0);
    hold.fill(0);
    let miss = 0,
      all = 0;
    for (const key of keys) {
      this.outline(key);
      const { rim, R, up } = key;
      if (key === keys[first])
        for (let n = 0; n < RAYS; n++)
          if (rim[n] > 0 && reach[n] > 0) {
            miss += Math.abs(rim[n] - reach[n]);
            all++;
          }
      for (let k = TH; k < N; k++) {
        const n = ray[k];
        if (n < 0 || rim[n] <= 0) continue;
        const e = ext[k],
          over = e - rim[n],
          w = over > 0 ? 1 : Math.exp(-(((reach[n] - e) / 2.5) ** 2));
        if (w < 0.05) continue;
        // How much moving this place out moves it along the line.
        const x = dir[k * 3],
          yy = dir[k * 3 + 1],
          z = dir[k * 3 + 2],
          u = R[0] * x + R[1] * yy + R[2] * z,
          v = R[3] * x + R[4] * yy + R[5] * z,
          h = u * up[0] + v * up[1],
          a = u * up[1] - v * up[0],
          along = n < ARC ? Math.hypot(h, a) : Math.abs(a);
        if (along < 0.5) continue;
        if (w > 0.5) sure[k] = Math.max(sure[k], 0.9); // seen edge-on counts as seen
        const g = w * along * along * flat[k] * flat[k];
        hold[k] += g;
        want[k] += (g * (r[k] - clamp(over / along, -25, 25) - cap[k])) / flat[k];
      }
    }
    if (all) this.miss = miss / all;
    let a = 0,
      b = 0;
    for (let k = LOW * TH; k < N; k++) {
      a += want[k];
      b += hold[k];
    }
    if (b > 5) this.usual = clamp(a / b, 2, 60);
    this.relax(
      y,
      want,
      hold,
      1.2,
      0.02,
      (j) => (this.from[j] > C[1] - 90 && j < LOW ? this.usual * 0.85 : this.usual),
      0.06,
    );
    for (let k = 0; k < N; k++) y[k] = clamp(y[k], 0, 130);
  }
  /** The smoothest field that agrees with what was measured. want and hold: sums of weight times value, and of weight. */
  relax(a, want, hold, stiff, pull, usual, mirror) {
    for (let turn = 0; turn < 24; turn++)
      for (let j = 0; j < RW; j++) {
        const c = j > LOW ? Math.cos((((j - LOW) / (RW - 1 - LOW)) * Math.PI) / 2) : 1,
          across = stiff * Math.min(20, 1 / (c * c + 1e-3)),
          home = usual(j),
          d = Math.max(0, j - 1) * TH,
          u = Math.min(RW - 1, j + 1) * TH;
        for (let i = 0; i < TH; i++) {
          const o = j * TH + i,
            other = j * TH + ((TH - i) % TH),
            v =
              (want[o] +
                across * (a[at(i - 1, j)] + a[at(i + 1, j)]) +
                stiff * (a[d + i] + a[u + i]) +
                mirror * a[other] +
                pull * home) /
              (hold[o] + 2 * across + 2 * stiff + mirror + pull);
          a[o] += 1.5 * (v - a[o]);
        }
      }
  }
  /** Fill in between what has been measured, and build the surface. */
  solve() {
    const { cov, covW, show, sure, cap, r, y, want, hold } = this;
    let all = 0;
    for (let o = 0; o < N; o++) all += covW[o] > 0.3 && cov[o] > 0.5 ? 1 : 0;
    this.amount = all / N;
    if (!this.ready) {
      y.fill(this.usual);
      show.set(cov);
    }
    // Where hair is. Short hair still covers the back of the head down to the nape, if the top and sides have it.
    let top = 0,
      seen = 0;
    for (let j = LOW; j < RW - 2; j++)
      for (let i = 0; i < TH; i++) {
        const o = at(i, j);
        if (covW[o] > 0.3 && (i < 44 || i > TH - 44)) {
          top += cov[o];
          seen++;
        }
      }
    const full = seen > 30 ? smooth(0.35, 0.75, top / seen) : 0;
    const row = (this.row ||= new Float32Array(RW));
    for (let j = 0; j < LOW; j++) {
      let a = 0,
        b = 0;
      for (let i = -24; i <= 24; i++) {
        const o = at(i, j);
        a += cov[o] * covW[o];
        b += covW[o];
      }
      const usual = full * smooth(C[1] - 95, C[1] - 75, this.from[j]);
      row[j] = (a + 2 * usual) / (b + 2);
    }
    for (let o = 0; o < N; o++) {
      hold[o] = covW[o];
      want[o] = covW[o] * cov[o];
    }
    // The camera never sees behind the ears. If the top and sides have hair, so does the back of the head there, down to the nape.
    for (let j = 0; j < RW - 2; j++) {
      const low = j >= LOW ? 1 : smooth(C[1] - 70, C[1] - 50, this.from[j]);
      for (let i = -30; i <= 30; i++) {
        const o = at(i, j),
          k = 0.25 * low * smooth(36, 27, Math.abs(i));
        hold[o] += k;
        want[o] += k * full;
      }
    }
    this.relax(show, want, hold, 0.12, 0.03, (j) => (j >= LOW ? full : row[j]), 0.01);
    for (let o = 0; o < N; o++) {
      show[o] = clamp(show[o], 0, 1);
      const k = (o / TH) | 0,
        i = o % TH,
        near =
          0.97 *
          Math.max(
            sure[at(i - 1, k)],
            sure[at(i + 1, k)],
            k > LOW ? sure[at(i, k - 1)] : 0,
            k > LOW && k < RW - 1 ? sure[at(i, k + 1)] : 0,
          );
      sure[o] = Math.max(Math.min(1, covW[o] * 1.5), near);
    }
    const edge = (this.edge ||= new Float32Array(N));
    edge.set(show);
    this.close(edge);
    this.fill(edge);
    this.blur(edge, 1);
    this.line.set(edge);
    this.blur(edge, 1);
    const taper = (this.taper ||= new Float32Array(N));
    taper.set(edge);
    this.blur(taper, 5); // thin towards its edges, over a couple of centimetres
    const rounds = this.ready ? 2 : 4;
    this.surface();
    for (let n = 0; n < rounds; n++) {
      this.carve(n ? -1 : this.latest);
      this.surface();
    }
    const { pos, nor, dir } = this;
    for (let j = 0; j < RW; j++)
      for (let i = 0; i < TH; i++) {
        const o = at(i, j) * 3,
          l = at(i - 1, j) * 3,
          m = at(i + 1, j) * 3,
          d = at(i, Math.max(0, j - 1)) * 3,
          u = at(i, Math.min(RW - 1, j + 1)) * 3,
          ax = pos[m] - pos[l],
          ay = pos[m + 1] - pos[l + 1],
          az = pos[m + 2] - pos[l + 2],
          bx = pos[u] - pos[d],
          by = pos[u + 1] - pos[d + 1],
          bz = pos[u + 2] - pos[d + 2];
        let x = ay * bz - az * by,
          y = az * bx - ax * bz,
          z = ax * by - ay * bx,
          k = Math.hypot(x, y, z);
        if (j === RW - 1 || k < 1e-6) {
          x = 0;
          y = 1;
          z = 0;
          k = 1;
        }
        if (x * dir[o] + y * dir[o + 1] + z * dir[o + 2] < 0) k = -k;
        nor[o] = x / k;
        nor[o + 1] = y / k;
        nor[o + 2] = z / k;
      }
    this.top = 0;
    for (let o = LOW * TH; o < N; o += 3)
      if (show[o] > 0.5 && pos[o * 3 + 1] > this.top) this.top = pos[o * 3 + 1];
    this.ready = true;
    if (!this.combed) this.lay();
  }

  /** From thickness to a surface that lies flat at the hairline, and always clears the head. */
  surface() {
    const { r, cap, scalp, y, edge, flat, pos, dir, from, usual } = this;
    for (let o = 0; o < N; o++) {
      const seen = smooth(0.3, 0.8, this.sure[o]),
        hair =
          smooth(0.3, 0.75, edge[o]) * smooth(0.3 + 0.2 * (1 - seen), 0.7 + 0.3 * (1 - seen), this.taper[o]);
      flat[o] = 0.12 + 0.88 * hair;
      r[o] = Math.max(
        cap[o] + y[o] * flat[o],
        Math.min(scalp[o], cap[o] + 25) + 1.5 + Math.min(4, usual * 0.3) * hair,
      );
    }
    for (let j = 0; j < RW; j++)
      for (let i = 0; i < TH; i++) {
        const o = at(i, j);
        pos[o * 3] = C[0] + dir[o * 3] * r[o];
        pos[o * 3 + 1] = from[j] + dir[o * 3 + 1] * r[o];
        pos[o * 3 + 2] = C[2] + dir[o * 3 + 2] * r[o];
      }
    // The layers of strands run from a little way in to the outside.
    const { under, deep, scalp: sc } = this,
      most = 7 + 13 * (this.hangs || 0);
    for (let o = 0; o < N; o++) {
      const j = (o / TH) | 0,
        g = smooth(0.55, 1, this.taper[o]),
        d = (deep[o] = Math.max(
          1.5,
          (1 - g) * (r[o] - Math.min(sc[o], cap[o]) + 1) + g * Math.min(0.7 * (r[o] - cap[o]), most),
        )),
        q = r[o] - d;
      under[o * 3] = C[0] + dir[o * 3] * q;
      under[o * 3 + 1] = from[j] + dir[o * 3 + 1] * q;
      under[o * 3 + 2] = C[2] + dir[o * 3 + 2] * q;
    }
  }

  /** Read which way the strands run, from the picture. */
  comb(still, pose, f, see, q, part, light) {
    const { R, s, t } = pose,
      W = still.width,
      Ht = still.height,
      half = 190 * s,
      x0 = W / 2 + t[0] - half,
      y0 = Ht / 2 - t[1] - half,
      c = this.fine,
      { grey, pos, nor, lines } = this;
    c.fillRect(0, 0, FINE, FINE);
    c.drawImage(still, x0, y0, 2 * half, 2 * half, 0, 0, FINE, FINE);
    const d = c.getImageData(0, 0, FINE, FINE).data;
    for (let i = 0; i < grey.length; i++)
      grey[i] = Math.log(8 + d[i * 4] * 0.3 + d[i * 4 + 1] * 0.6 + d[i * 4 + 2] * 0.1);
    let curl = 0,
      n = 0;
    const sum3 = [0, 0, 0];
    for (let j = 1; j < RW - 1; j += 2)
      for (let i = (j >> 1) & 1; i < TH; i += 2) {
        const o = at(i, j),
          k = o * 3;
        if (this.cov[o] < 0.6) continue;
        const nx = R[0] * nor[k] + R[1] * nor[k + 1] + R[2] * nor[k + 2],
          ny = R[3] * nor[k] + R[4] * nor[k + 1] + R[5] * nor[k + 2],
          nz = R[6] * nor[k] + R[7] * nor[k + 1] + R[8] * nor[k + 2];
        if (nz < 0.35) continue;
        see(pos[k], pos[k + 1], pos[k + 2]);
        if (part(1) < 0.8) continue;
        const X = Math.round(((q[0] + W / 2 - x0) / (2 * half)) * FINE),
          Y = Math.round(((Ht / 2 - q[1] - y0) / (2 * half)) * FINE);
        if (X < 6 || Y < 6 || X > FINE - 7 || Y > FINE - 7) continue;
        for (let h = 0; h < 3; h++) sum3[h] += (d[(Y * FINE + X) * 4 + h] / 255) ** 2.2;
        let a = 0,
          b = 0,
          e = 0;
        for (let y = Y - 4; y <= Y + 4; y++)
          for (let x = X - 4; x <= X + 4; x++) {
            const p = y * FINE + x,
              gx = grey[p + 1] - grey[p - 1],
              gy = grey[p - FINE] - grey[p + FINE];
            a += gx * gx;
            b += gy * gy;
            e += gx * gy;
          }
        const sum = a + b,
          apart = Math.hypot(a - b, 2 * e),
          clear = apart / (sum + 0.02);
        curl += clear;
        n++;
        const turn = 0.5 * Math.atan2(2 * e, a - b) + Math.PI / 2,
          ax = Math.cos(turn),
          ay = Math.sin(turn),
          az = -(nx * ax + ny * ay) / nz,
          l = Math.hypot(1, az);
        const u = (R[0] * ax + R[3] * ay + R[6] * az) / l,
          v = (R[1] * ax + R[4] * ay + R[7] * az) / l,
          w = (R[2] * ax + R[5] * ay + R[8] * az) / l,
          g = clear * clear * nz;
        const m = o * 6;
        if (lines[m] + lines[m + 3] + lines[m + 5] > 6) for (let h = 0; h < 6; h++) lines[m + h] *= 0.85;
        lines[m] += g * u * u;
        lines[m + 1] += g * u * v;
        lines[m + 2] += g * u * w;
        lines[m + 3] += g * v * v;
        lines[m + 4] += g * v * w;
        lines[m + 5] += g * w * w;
      }
    // The usual colour of the hair, for places with no picture of their own.
    if (n > 20 && light.rows) {
      const k = this.combed++ ? 0.2 : 1;
      this.tone = this.tone.map(
        (v, h) =>
          v +
          k *
            (((sum3[h] / n) * light.skin[h]) /
              Math.max(light.rows[h][0] + 0.75 * light.rows[h][3], light.skin[h] * 0.22) -
              v),
      );
    }
    if (n > 20) this.curl += 0.2 * (clamp((0.5 - curl / n) / 0.3, 0, 1) - this.curl);
    this.lay();
  }

  /** Which way the hair runs everywhere: it falls from the crown unless the picture says otherwise. Also how long it is, and the same directions on the map the strands are drawn on. */
  lay() {
    const { run, flow, lines, pos, nor, show, way, under, dir, deep } = this;
    run.set(lines);
    for (let turn = 0; turn < 3; turn++)
      for (let j = 0; j < RW; j++)
        for (let i = 0; i < TH; i++) {
          const o = at(i, j) * 6,
            n = [at(i - 1, j), at(i + 1, j), at(i, Math.max(0, j - 1)), at(i, Math.min(RW - 1, j + 1))];
          for (let h = 0; h < 6; h++) {
            let v = 0;
            for (const p of n) v += run[p * 6 + h];
            run[o + h] = lines[o + h] * 0.5 + 0.235 * v * 0.9;
          }
        }
    for (let o = 0; o < N; o++) {
      const k = o * 3,
        m = o * 6;
      let x = pos[k],
        y = pos[k + 1] - 150,
        z = pos[k + 2] + 45,
        l;
      if (pos[k + 1] < C[1]) {
        const g = smooth(C[1], C[1] - 50, pos[k + 1]);
        x *= 1 - g;
        z *= 1 - g;
        y = -Math.hypot(y * (1 - g), 40);
      }
      const side = () => {
        const g = x * nor[k] + y * nor[k + 1] + z * nor[k + 2];
        x -= g * nor[k];
        y -= g * nor[k + 1];
        z -= g * nor[k + 2];
        l = Math.hypot(x, y, z) || 1;
        x /= l;
        y /= l;
        z /= l;
      };
      side();
      const a = run[m],
        b = run[m + 1],
        c2 = run[m + 2],
        d2 = run[m + 3],
        e = run[m + 4],
        g = run[m + 5],
        own = 0.12;
      for (let turn = 0; turn < 4; turn++) {
        const u = a * x + b * y + c2 * z + own * x,
          v = b * x + d2 * y + e * z + own * y,
          w = c2 * x + e * y + g * z + own * z;
        x = u;
        y = v;
        z = w;
        side();
      }
      flow[k] = x;
      flow[k + 1] = y;
      flow[k + 2] = z;
    }
    // Long hair hangs below the ears. Short hair is about as long as it is thick.
    let hangs = 0,
      all = 0;
    for (let j = 2; j < RW - 1; j++)
      for (let i = 0; i < TH; i++) {
        const o = j * TH + i;
        if (show[o] < 0.5) continue;
        all++;
        if (pos[o * 3 + 1] < C[1] - 45) hangs++;
      }
    const long = all ? smooth(0.04, 0.22, hangs / all) : 0;
    this.hangs = long;
    this.long = Math.round(
      (clamp(this.usual * 2.2 - 8, 8, 55) * (1 - long) + 80 * long) * (1 - 0.45 * this.curl),
    );
    // The direction on the map: how far across and up it a mm along the strand goes.
    for (let j = 0; j < RW; j++)
      for (let i = 0; i < TH; i++) {
        const o = at(i, j),
          k = o * 3,
          l = at(i - 1, j) * 3,
          r = at(i + 1, j) * 3,
          d = at(i, Math.max(0, j - 1)) * 3,
          u = at(i, Math.min(RW - 1, j + 1)) * 3,
          n = j === 0 || j === RW - 1 ? 1 : 2;
        const ax = (pos[r] - pos[l]) / 2,
          ay = (pos[r + 1] - pos[l + 1]) / 2,
          az = (pos[r + 2] - pos[l + 2]) / 2,
          bx = (pos[u] - pos[d]) / n,
          by = (pos[u + 1] - pos[d + 1]) / n,
          bz = (pos[u + 2] - pos[d + 2]) / n;
        const aa = ax * ax + ay * ay + az * az + 1e-4,
          bb = bx * bx + by * by + bz * bz + 1e-4,
          ab = ax * bx + ay * by + az * bz,
          fa = flow[k] * ax + flow[k + 1] * ay + flow[k + 2] * az,
          fb = flow[k] * bx + flow[k + 1] * by + flow[k + 2] * bz,
          det = aa * bb - ab * ab + 1e-6;
        const p = (fa * bb - fb * ab) / det / TH,
          q = (fb * aa - fa * ab) / det / RW,
          m = Math.hypot(p, q) || 1;
        way[o * 4] = 127.5 + (127.5 * p) / m;
        way[o * 4 + 1] = 127.5 + (127.5 * q) / m;
        way[o * 4 + 2] = 255 * Math.sqrt(Math.min(1, m / 0.05));
        way[o * 4 + 3] = 255;
      }
  }

  /** Lay out some of the strands again. Returns the range that changed. */
  grow(count) {
    const { strand, width, seed, r, show, sure, flow, from, dir } = this,
      q = [0, 0, 0],
      a = this.next,
      b = Math.min(STRANDS, a + count);
    this.next = b === STRANDS ? 0 : b;
    for (let n = a; n < b; n++) {
      const g = seed[n],
        scale = clamp(this.long / 48, 0.3, 1.4),
        step = (g.long * scale) / STEPS,
        base = n * (STEPS + 1),
        k0 = at(Math.round(g.i), Math.round(g.j)),
        p = (i, j, v) => {
          const o = at(Math.floor(i), j | 0),
            h = at(Math.floor(i) + 1, j | 0),
            m = o + (j < RW - 1 ? TH : 0),
            w = h + (j < RW - 1 ? TH : 0),
            x = i - Math.floor(i),
            y = j - (j | 0);
          return (v[o] * (1 - x) + v[h] * x) * (1 - y) + (v[m] * (1 - x) + v[w] * x) * y;
        };
      if (show[k0] < 0.35 || this.taper[k0] < 0.4 + 0.45 * ((n * 0.754877) % 1)) {
        for (let i = 0; i <= STEPS; i++) width[base + i] = 0;
        continue;
      } // fewer strands towards the hair's edge
      const t = (g.i / TH) * 2 * Math.PI,
        e = (Math.max(0, (g.j - LOW) / (RW - 1 - LOW)) * Math.PI) / 2,
        d = p(g.i, g.j, r),
        home = [
          C[0] + Math.sin(t) * Math.cos(e) * d,
          (g.j < LOW ? C[1] - H * (1 - g.j / LOW) : C[1]) + Math.sin(e) * d,
          C[2] - Math.cos(t) * Math.cos(e) * d,
        ],
        first = Math.round(g.back * STEPS);
      for (const way of [-1, 1]) {
        let [x, y, z] = home,
          fx = 0,
          fy = 0,
          fz = 0;
        for (let i = first; way > 0 ? i <= STEPS : i >= 0; i += way) {
          place(x, y, z, q);
          const o = at(Math.round(q[0]), Math.min(RW - 1, Math.round(q[1]))),
            rr = p(q[0], Math.min(RW - 1, q[1]), r),
            u = i / STEPS,
            wave =
              (1.2 + 5 * this.curl) * Math.min(1, 0.25 + scale) * Math.sin(g.phase + u * (4 + 7 * this.curl)),
            up =
              rr -
              0.5 -
              g.lift * Math.min(5, 0.6 * p(q[0], Math.min(RW - 1, q[1]), this.deep)) +
              0.35 * g.stray * scale * u * u +
              0.2 * wave;
          // Put it back on the surface, at its own height.
          const c = at(Math.round(q[0]), Math.min(RW - 1, Math.round(q[1]))) * 3,
            ty = y < C[1] ? y : C[1],
            m = up / (q[2] || 1);
          x = C[0] + (x - C[0]) * m;
          z = C[2] + (z - C[2]) * m;
          y = ty + (y - ty) * m;
          let ax = flow[c],
            ay = flow[c + 1],
            az = flow[c + 2];
          if (i !== first) {
            const l =
              Math.hypot(
                (ax = ax * 0.6 + fx * 0.4),
                (ay = ay * 0.6 + fy * 0.4),
                (az = az * 0.6 + fz * 0.4),
              ) || 1;
            ax /= l;
            ay /= l;
            az /= l;
          }
          fx = ax;
          fy = ay;
          fz = az;
          const nx = dir[c],
            ny = dir[c + 1],
            nz = dir[c + 2],
            sx = ay * nz - az * ny,
            sy = az * nx - ax * nz,
            sz = ax * ny - ay * nx,
            h = (base + i) * 3;
          strand[h] = x + sx * wave;
          strand[h + 1] = y + sy * wave;
          strand[h + 2] = z + sz * wave;
          width[base + i] =
            g.wide *
            smooth(0.45, 0.75, this.line[o]) *
            smooth(0.55, 0.85, sure[o]) *
            Math.min(1, 5 * u * (1 - u) + 0.15);
          x += way * ax * step;
          y += way * ay * step;
          z += way * az * step;
        }
      }
    }
    return [a, b];
  }
}
export { STRANDS, STEPS };
