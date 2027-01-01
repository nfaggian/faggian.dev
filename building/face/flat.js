// Draws the head without WebGL, for browsers that won't give the page 3D graphics.
//
// It does the same two jobs as view.js, a pixel at a time on a plain canvas: adds the camera's picture
// to a texture of the face, and draws the head with it. It's coarser, and leaves glasses out.
import { View, layout, truthColours, SIDES, ROW, HEAT, HEAD, MAPS, MOST, COLOURS, turned } from './view.js';
import { TH, RW } from './hair.js';

const AW = 768,
  AH = 512,
  CAP = 9,
  CROP = 448,
  TALL = 620; // texture size, most weight a texel holds, pixels of the face read, height drawn
const step = (a, b, x) => {
  const t = Math.max(0, Math.min(1, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};
const GAMMA = Uint8ClampedArray.from({ length: 1025 }, (_, i) => 255 * (i / 1024) ** (1 / 2.2)),
  LINEAR = Float32Array.from({ length: 256 }, (_, i) => (i / 255) ** 2.2);
const shade = (v) => GAMMA[v <= 0 ? 0 : v >= 1 ? 1024 : (v * 1024) | 0];

/** Visit each pixel a triangle covers, with its weights for the three corners. xy has two numbers per corner. */
function cover(tri, xy, W, H, z, visit) {
  for (let t = 0; t < tri.length; t += 3) {
    const a = tri[t],
      b = tri[t + 1],
      c = tri[t + 2],
      ax = xy[a * 2],
      ay = xy[a * 2 + 1],
      bx = xy[b * 2],
      by = xy[b * 2 + 1],
      cx = xy[c * 2],
      cy = xy[c * 2 + 1],
      area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
    if (!(Math.abs(area) > 1e-9)) continue;
    const x0 = Math.max(0, Math.ceil(Math.min(ax, bx, cx) - 0.5)),
      x1 = Math.min(W - 1, Math.floor(Math.max(ax, bx, cx) - 0.5)),
      y0 = Math.max(0, Math.ceil(Math.min(ay, by, cy) - 0.5)),
      y1 = Math.min(H - 1, Math.floor(Math.max(ay, by, cy) - 0.5));
    for (let y = y0; y <= y1; y++)
      for (let x = x0; x <= x1; x++) {
        const px = x + 0.5,
          py = y + 0.5,
          v = ((px - ax) * (cy - ay) - (cx - ax) * (py - ay)) / area,
          w = ((bx - ax) * (py - ay) - (px - ax) * (by - ay)) / area,
          u = 1 - v - w;
        if (u < -1e-4 || v < -1e-4 || w < -1e-4) continue;
        const o = y * W + x;
        if (z) {
          const d = u * z.at[a] + v * z.at[b] + w * z.at[c];
          if (d <= z.buffer[o] || (z.test && !z.test(a, b, c, u, v, w))) continue;
          z.buffer[o] = d;
        }
        visit(o, t, v, w);
      }
  }
}

export class FlatView {
  constructor(canvas, model, ao, eyes) {
    Object.assign(this, {
      canvas,
      model,
      eyes,
      flat: true,
      offset: [0, 0],
      style: 'photo',
      shared: { video: { value: null } },
    });
    this.ctx = canvas.getContext('2d');
    const L = (this.L = layout(model, ao, eyes)),
      n = (this.n = model.rv.length);
    this.normals = new Float32Array(model.nv * 3);
    for (const [k, d] of [
      ['pos', 3],
      ['nor', 3],
      ['tpos', 3],
      ['tnor', 3],
      ['err', 1],
      ['shift', 2],
      ['xy', 2],
      ['z', 1],
      ['img', 2],
      ['face', 1],
      ['lit', 3],
      ['gloss', 1],
      ['rim', 1],
    ])
      this[k] = new Float32Array(n * d);
    this.locks = new Float32Array(TH * RW * 4);
    this.hairXY = new Float32Array(TH * RW * 2);
    this.hairZ = new Float32Array(TH * RW);
    this.hairLit = new Float32Array(TH * RW * 3);
    const ht = [];
    for (let j = 0; j < RW - 1; j++)
      for (let i = 0; i < TH - 1; i++) {
        const o = j * TH + i;
        ht.push(o, o + 1, o + TH, o + 1, o + TH + 1, o + TH);
      }
    this.hairTri = Uint16Array.from(ht);
    this.colour = truthColours(model, ao, eyes);
    // Where each texel sits on the face never changes, so work it out once.
    const of = new Int32Array(AW * AH).fill(-1),
      v = new Float32Array(AW * AH),
      w = new Float32Array(AW * AH),
      at = Float32Array.from(L.atlas, (a, i) => a * (i % 2 ? AH : AW));
    cover(L.tri, at, AW, AH, null, (o, t, b, c) => {
      of[o] = t;
      v[o] = b;
      w[o] = c;
    });
    const list = [];
    for (let o = 0; o < of.length; o++)
      if (of[o] >= 0 && Math.abs(L.part[L.tri[of[o]]] - 2) > 0.5) list.push(o);
    this.texel = Int32Array.from(list);
    this.texTri = Int32Array.from(list, (o) => of[o]);
    this.texV = Float32Array.from(list, (o) => v[o]);
    this.texW = Float32Array.from(list, (o) => w[o]);
    this.paint = new Float32Array(AW * AH * 4);
    this.done = new Float32Array(AW * AH * 4);
    this.crop = Object.assign(document.createElement('canvas'), { width: CROP, height: CROP }).getContext(
      '2d',
      { willReadFrequently: true },
    );
    this.near = { at: new Float32Array(n), buffer: new Float32Array(128 * 128) };
    this.clear();
    this.resize();
  }
  fill(verts, pos, nor) {
    View.prototype.fill.call(this, verts, pos, nor, { attributes: { position: {}, normal: {} } });
  }
  setShape(verts) {
    this.fill(verts, this.pos, this.nor);
  }
  setTruth(verts) {
    this.fill(verts, this.tpos, this.tnor);
  }
  spreadTo(values, dims, name) {
    const { rv } = this.model,
      a = this[name];
    for (let i = 0; i < rv.length; i++)
      for (let k = 0; k < dims; k++) a[i * dims + k] = values[rv[i] * dims + k];
  }
  useVideo(source) {
    this.shared.video.value = source && { image: source };
  }
  useMask(data, crop) {
    this.mask = data && { data, crop: [...crop] };
  }
  setStyle(style, ink, dark) {
    this.style = style;
    this.ink = ink;
    this.dark = dark;
    const c = this.crop;
    c.fillStyle = ink;
    c.fillRect(0, 0, 1, 1);
    this.line = [...c.getImageData(0, 0, 1, 1).data];
  }
  setGlasses() {}
  setHeat(apart, error) {
    this.heat = [apart, error];
  }
  showHair(amount) {
    this.hairy = amount > 0.5;
  }
  setHair(hair) {
    this.hair = hair;
    this.top = Math.max(this.top || 0, hair.top);
  }
  /** Colour the hair at each corner of its surface, from the best view of it so far. */
  bakeHair({ R, s, t }, W, H, f, light, skin, x0, y0, k, px) {
    const { pos, nor } = this.hair,
      { mask, locks } = this,
      { crop, data } = mask,
      n = TH * RW;
    for (let o = 0; o < n; o++) {
      const i = o * 3,
        z = R[6] * pos[i] + R[7] * pos[i + 1] + R[8] * pos[i + 2],
        d = 1 - (z * s) / f,
        u = ((R[0] * pos[i] + R[1] * pos[i + 1] + R[2] * pos[i + 2]) * s + t[0]) / d,
        v = ((R[3] * pos[i] + R[4] * pos[i + 1] + R[5] * pos[i + 2]) * s + t[1]) / d,
        turn = R[6] * nor[i] + R[7] * nor[i + 1] + R[8] * nor[i + 2];
      if (turn < 0.15) continue;
      const mu = (((u / W + 0.5 - crop[0]) / crop[2]) * 256) | 0,
        mv = (((v / H + 0.5 - crop[1]) / crop[3]) * 256) | 0,
        X = ((W / 2 + u - x0) * k) | 0,
        Y = ((H / 2 - v - y0) * k) | 0;
      if (mu < 0 || mv < 0 || mu > 255 || mv > 255 || X < 0 || Y < 0 || X >= CROP || Y >= CROP) continue;
      const w = step(0.6, 0.96, data[(mv * 256 + mu) * 4 + 1] / 255) * turn ** 3;
      if (w < 0.01 || w < locks[o * 4 + 3] * 0.9) continue;
      const p = (Y * CROP + X) * 4;
      for (let h = 0; h < 3; h++)
        locks[o * 4 + h] =
          (LINEAR[px[p + h]] * skin[h]) / Math.max(light[h][0] + 0.75 * light[h][3], skin[h] * 0.22);
      locks[o * 4 + 3] = w;
    }
    const sum = [0, 0, 0, 0];
    for (let o = 0; o < n; o++)
      if (locks[o * 4 + 3]) {
        for (let h = 0; h < 3; h++) sum[h] += locks[o * 4 + h];
        sum[3]++;
      }
    this.tone = sum.slice(0, 3).map((v) => v / (sum[3] || 1));
  }
  drawHair(Q, w, h, focal, mid, put) {
    const { pos, nor, line } = this.hair,
      n = TH * RW,
      { hairXY: xy, hairZ: z, hairLit: lit, locks, tone } = this,
      clay = [0.25, 0.27, 0.28],
      photo = this.style === 'photo';
    if (!tone) return;
    for (let o = 0; o < n; o++) {
      const i = o * 3,
        x = pos[i],
        y = pos[i + 1] + 14,
        c = pos[i + 2] - 20,
        Z = Q[6] * x + Q[7] * y + Q[8] * c,
        d = focal / (780 - Z);
      xy[o * 2] = w / 2 + (Q[0] * x + Q[1] * y + Q[2] * c) * d;
      xy[o * 2 + 1] = h / 2 - (Q[3] * x + Q[4] * y + Q[5] * c - mid) * d;
      z[o] = Z;
      const nl =
          -0.428 * (Q[0] * nor[i] + Q[1] * nor[i + 1] + Q[2] * nor[i + 2]) +
          0.471 * (Q[3] * nor[i] + Q[4] * nor[i + 1] + Q[5] * nor[i + 2]) +
          0.771 * (Q[6] * nor[i] + Q[7] * nor[i + 1] + Q[8] * nor[i + 2]),
        l = 0.6 + 0.6 * Math.max(0, nl * 0.7 + 0.3),
        seen = Math.min(1, locks[o * 4 + 3] * 8);
      for (let k = 0; k < 3; k++)
        lit[i + k] = l * (photo ? tone[k] + (locks[o * 4 + k] - tone[k]) * seen : clay[k]);
    }
    cover(
      this.hairTri,
      xy,
      w,
      h,
      {
        at: z,
        buffer: this.depth,
        test: (a, b, c, u, v, q) => u * line[a] + v * line[b] + q * line[c] > 0.55,
      },
      (o, t, v, q) => {
        const a = this.hairTri[t],
          b = this.hairTri[t + 1],
          c = this.hairTri[t + 2],
          u = 1 - v - q,
          wide = (u * (a % TH) + v * (b % TH) + q * (c % TH)) * 6,
          g = Math.sin((wide | 0) * 127.1) * 43758.5,
          streak = 0.82 + 0.36 * (g - Math.floor(g));
        put(
          o,
          [0, 1, 2].map((k) =>
            shade((u * lit[a * 3 + k] + v * lit[b * 3 + k] + q * lit[c * 3 + k]) * streak),
          ),
        );
      },
    );
  }
  clear() {
    this.locks.fill(0);
    this.tone = null;
    this.top = 0;
    this.fresh = 0;
    this.paint.fill(0);
    this.done.fill(0);
    this.begun = 0;
  }
  dispose() {}

  /** Add the current frame to the texture. The same rules as the painter in view.js. */
  bake(pose, [W, H], f, { rate, hold, light, skin, lids, lips, hair }) {
    const { L, n, pos, nor, shift, img, face, near, paint, mask } = this,
      { R, s, t } = pose,
      r = 150 * s,
      x0 = W / 2 + t[0] - r,
      y0 = H / 2 - t[1] - r,
      k = CROP / (2 * r);
    this.skin = skin;
    this.begun = Math.min(1, this.begun + 0.3);
    this.crop.fillStyle = '#000';
    this.crop.fillRect(0, 0, CROP, CROP);
    this.crop.drawImage(this.shared.video.value.image, x0, y0, 2 * r, 2 * r, 0, 0, CROP, CROP);
    const px = this.crop.getImageData(0, 0, CROP, CROP).data,
      flat = this.xy,
      turned = (this.tn ||= new Float32Array(n * 3));
    for (let i = 0, j = 0; i < n; i++, j += 3) {
      const x = pos[j],
        y = pos[j + 1],
        z = pos[j + 2],
        a = nor[j],
        b = nor[j + 1],
        c = nor[j + 2],
        X = R[0] * x + R[1] * y + R[2] * z,
        Y = R[3] * x + R[4] * y + R[5] * z,
        Z = R[6] * x + R[7] * y + R[8] * z,
        d = 1 - (Z * s) / f,
        u = (X * s + t[0]) / d,
        v = (Y * s + t[1]) / d;
      img[i * 2] = (W / 2 + u + shift[i * 2] - x0) * k;
      img[i * 2 + 1] = (H / 2 - v - shift[i * 2 + 1] - y0) * k;
      flat[i * 2] = ((W / 2 + u - x0) * k) / 3.5;
      flat[i * 2 + 1] = ((H / 2 - v - y0) * k) / 3.5;
      near.at[i] = L.part[i] > 1.5 ? -999 : Z;
      const nx = (turned[j] = R[0] * a + R[1] * b + R[2] * c),
        ny = (turned[j + 1] = R[3] * a + R[4] * b + R[5] * c),
        nz = (turned[j + 2] = R[6] * a + R[7] * b + R[8] * c),
        l = Math.hypot(u, v, f);
      face[i] = (-nx * u - ny * v + nz * f) / l;
    }
    if (hair && mask) this.bakeHair(pose, W, H, f, light, skin, x0, y0, k, px);
    near.buffer.fill(-900);
    cover(L.tri, flat, 128, 128, near, () => {});
    const { texel, texTri, texV, texW } = this,
      tri = L.tri,
      box = 256,
      mx = mask && box / (mask.crop[2] * W),
      my = mask && box / (mask.crop[3] * H);
    for (let q = 0; q < texel.length; q++) {
      const T = texTri[q],
        a = tri[T],
        b = tri[T + 1],
        c = tri[T + 2],
        v = texV[q],
        w = texW[q],
        u = 1 - v - w,
        turn = u * face[a] + v * face[b] + w * face[c];
      if (turn < 0.1) continue;
      const X = u * img[a * 2] + v * img[b * 2] + w * img[c * 2],
        Y = u * img[a * 2 + 1] + v * img[b * 2 + 1] + w * img[c * 2 + 1],
        sx = X / k + x0,
        sy = Y / k + y0;
      if (X < 1 || Y < 1 || X >= CROP - 1 || Y >= CROP - 1 || sx < 2 || sy < 2 || sx > W - 2 || sy > H - 2)
        continue;
      const eye = L.part[a] > 2.5,
        y = u * pos[a * 3 + 1] + v * pos[b * 3 + 1] + w * pos[c * 3 + 1];
      let g = rate * turn ** 3 * (1 - step(-118, -150, y));
      if (!eye) {
        const fx = u * flat[a * 2] + v * flat[b * 2] + w * flat[c * 2],
          fy = u * flat[a * 2 + 1] + v * flat[b * 2 + 1] + w * flat[c * 2 + 1],
          z = u * near.at[a] + v * near.at[b] + w * near.at[c];
        if (z < near.buffer[(fy | 0) * 128 + (fx | 0)] - 5) continue;
      }
      if (mask) {
        const mu = Math.max(0, Math.min(255, ((sx - mask.crop[0] * W) * mx) | 0)),
          mv = Math.max(0, Math.min(255, (((1 - mask.crop[1]) * H - sy) * my) | 0)),
          o = (mv * box + mu) * 4,
          d = mask.data;
        g *= (1 - step(0.08, 0.3, d[o] / 255)) * step(0.55, 0.9, d[o + 2] / 255);
      }
      const x = u * pos[a * 3] + v * pos[b * 3] + w * pos[c * 3];
      for (let e = 0; e < 2; e++) {
        const d = Math.hypot(x - this.eyes[e][0], y - this.eyes[e][1]);
        if (d < 24) g *= 1 + (1 - step(15, 24, d)) * ((eye ? lids[e] : Math.max(lids[e], 0.04)) - 1);
      }
      if (y < -22 && y > -92)
        g *= 1 + (lips - 1) * step(-22, -32, y) * (1 - step(-80, -92, y)) * (1 - step(0.7, 1, L.inner[a]));
      if (g < 1e-4) continue;
      const ix = X | 0,
        iy = Y | 0,
        fx = X - ix,
        fy = Y - iy,
        i = (iy * CROP + ix) * 4,
        o = texel[q] * 4,
        nx = eye ? 0 : u * turned[a * 3] + v * turned[b * 3] + w * turned[c * 3],
        ny = eye ? 0 : u * turned[a * 3 + 1] + v * turned[b * 3 + 1] + w * turned[c * 3 + 1],
        nz = eye ? 1 : u * turned[a * 3 + 2] + v * turned[b * 3 + 2] + w * turned[c * 3 + 2];
      const keep = Math.min(1, (hold * CAP * (eye ? 0.12 : 1)) / (paint[o + 3] + g));
      for (let h = 0; h < 3; h++) {
        const e = light[h],
          l = Math.max(e[0] + e[1] * nx + e[2] * ny + e[3] * nz, skin[h] * 0.22),
          p =
            LINEAR[px[i + h]] * (1 - fx) * (1 - fy) +
            LINEAR[px[i + 4 + h]] * fx * (1 - fy) +
            LINEAR[px[i + CROP * 4 + h]] * (1 - fx) * fy +
            LINEAR[px[i + CROP * 4 + 4 + h]] * fx * fy;
        paint[o + h] = (paint[o + h] + Math.min(1.5, (p * skin[h]) / l) * g) * keep;
      }
      paint[o + 3] = (paint[o + 3] + g) * keep;
    }
    this.finish();
  }
  /** Fill thin patches from what was seen nearby. */
  finish() {
    const { paint, done } = this,
      levels = [
        [16, 48, 32],
        [64, 12, 8],
      ].map(([d, w, h]) => {
        const a = new Float32Array(w * h * 4);
        for (const o of this.texel) {
          const i = (((((o / AW) | 0) / d) | 0) * w + (((o % AW) / d) | 0)) * 4;
          for (let k = 0; k < 4; k++) a[i + k] += paint[o * 4 + k] / (d * d);
        }
        return [d, w, h, a];
      });
    for (const o of this.texel) {
      const i = o * 4,
        own = paint[i + 3];
      let r = paint[i],
        g = paint[i + 1],
        b = paint[i + 2],
        a = own,
        wide = own;
      if (own < 0.125) {
        const x = o % AW,
          y = (o / AW) | 0;
        for (const [d, w, h, m] of levels) {
          const gx = x / d - 0.5,
            gy = y / d - 0.5,
            ix = Math.floor(gx),
            iy = Math.floor(gy);
          let n = 0;
          for (let e = 0; e < 4; e++) {
            const cx = ix + (e & 1),
              cy = iy + (e >> 1);
            if (cx < 0 || cy < 0 || cx >= w || cy >= h) continue;
            const q = (e & 1 ? gx - ix : 1 - gx + ix) * (e >> 1 ? gy - iy : 1 - gy + iy),
              j = (cy * w + cx) * 4,
              s = q * 0.05 * (1 - own * 8);
            r += m[j] * s;
            g += m[j + 1] * s;
            b += m[j + 2] * s;
            a += m[j + 3] * s;
            n += m[j + 3] * q;
          }
          wide = Math.max(wide, n * 0.7);
        }
      }
      a = Math.max(a, 1e-5);
      done[i] = r / a;
      done[i + 1] = g / a;
      done[i + 2] = b / a;
      done[i + 3] = wide;
    }
  }

  resize() {
    const { clientWidth: w, clientHeight: h } = this.canvas;
    if (!w || !h) return;
    const k = Math.min(1.5, TALL / h);
    this.w = Math.round(w * k);
    this.h = Math.round(h * k);
    this.canvas.width = this.w;
    this.canvas.height = this.h;
    this.buffer = null;
    this.fresh = 0;
  }
  blank(w, h) {
    if (this.buffer?.width !== w || this.buffer.height !== h) {
      this.buffer = new ImageData(w, h);
      this.depth = new Float32Array(w * h);
    }
    this.buffer.data.fill(0);
    this.depth.fill(-2000);
    return this.buffer.data;
  }

  draw(R) {
    if (!this.w) return;
    const [oy, ox] = this.offset,
      cy = Math.cos(oy),
      sy = Math.sin(oy),
      cx = Math.cos(ox),
      sx = Math.sin(ox),
      S = [cy, 0, sy, sx * sy, cx, -sx * cy, -cx * sy, sx, cx * cy],
      Q = new Float64Array(9);
    for (let i = 0; i < 9; i++)
      for (let k = 0; k < 3; k++) Q[i] += S[((i / 3) | 0) * 3 + k] * R[k * 3 + (i % 3)];
    const row = Math.round(this.h * ROW),
      heat = Math.round(this.h * HEAT),
      low = row + heat,
      k1 = this.h / this.canvas.clientHeight,
      gap = Math.round(24 * k1),
      head = Math.round(HEAD * k1),
      free = Math.round(this.w * (1 - (this.side || 0))),
      wide = Math.floor(this.w / 4);
    this.ctx.clearRect(0, 0, this.w, this.h - low);
    this.picture(Q, free, this.h - low, 0, 0);
    const own = this.ctx,
      small = (this.small ||= document.createElement('canvas'));
    if (small.width !== this.w || small.height !== low) {
      small.width = this.w;
      small.height = low;
      this.fresh = 0;
    }
    this.ctx = small.getContext('2d'); // the small views are kept apart, because a made-up person is drawn over this canvas first
    for (let k = 0; k < (this.fresh ? 1 : 8); k++) {
      const i = this.fresh ? this.fresh % 8 : k;
      if (i < 4) this.picture(turned(SIDES[i]), wide, row - gap, i * wide, 0, true);
      else
        this.picture(
          turned(MAPS[i - 4][0]),
          wide,
          heat - gap - head,
          (i - 4) * wide,
          row + head,
          true,
          MAPS[i - 4][1],
        );
    }
    this.fresh++;
    this.ctx = own;
    this.ctx.clearRect(0, this.h - low, this.w, low);
    this.ctx.drawImage(small, 0, this.h - low);
  }
  /** Draw the head, turned by Q, into part of the canvas. */
  picture(Q, w, h, left, over, close, map = -1) {
    const top = Math.max(150, this.top || 0),
      base = close ? -115 : -150,
      mid = (top + base) / 2 + 14,
      focal = (h / 2 / Math.max((top - base) / 2 + 12, ((close ? 118 : 112) * h) / w)) * 780;
    const { L, n, pos, nor, xy, z, lit, gloss, rim, done, err, line } = this,
      photo = this.style === 'photo',
      mesh = this.style === 'mesh',
      out = this.blank(w, h),
      clay = [0.36, 0.38, 0.4],
      skin = this.skin || [0.45, 0.28, 0.2],
      wrap = photo ? [0.38, 0.27, 0.23] : [0.12, 0.12, 0.12];
    for (let i = 0, j = 0; i < n; i++, j += 3) {
      const x = pos[j],
        y = pos[j + 1] + 14,
        c = pos[j + 2] - 20,
        X = Q[0] * x + Q[1] * y + Q[2] * c,
        Y = Q[3] * x + Q[4] * y + Q[5] * c,
        Z = Q[6] * x + Q[7] * y + Q[8] * c,
        d = focal / (780 - Z);
      xy[i * 2] = w / 2 + X * d;
      xy[i * 2 + 1] = h / 2 - (Y - mid) * d;
      z[i] = Z;
      const a = nor[j],
        b = nor[j + 1],
        e = nor[j + 2],
        nx = Q[0] * a + Q[1] * b + Q[2] * e,
        ny = Q[3] * a + Q[4] * b + Q[5] * e,
        nz = Q[6] * a + Q[7] * b + Q[8] * e,
        nl = -0.428 * nx + 0.471 * ny + 0.771 * nz,
        fill = Math.max(0, 0.802 * nx + 0.107 * ny + 0.588 * nz),
        eye = L.part[i] > 2.5,
        open = eye ? 0.55 + 0.45 * step(0.1, 0.5, L.ao[i]) : 1 + (L.ao[i] - 1) * (photo ? 0.45 : 0.85),
        up = ny * 0.5 + 0.5;
      for (let k = 0; k < 3; k++) {
        const v = eye ? 0.12 : wrap[k],
          sky = k === 0 ? 0.42 + 0.3 * up : k === 1 ? 0.4 + 0.35 * up : 0.4 + 0.4 * up;
        lit[j + k] =
          sky * open +
          Math.max(0, (nl + v) / (1 + v)) ** 1.25 * 0.88 * (0.5 + 0.5 * open) +
          fill * 0.14 * open;
      }
      const nh = Math.max(0, -0.227 * nx + 0.25 * ny + 0.941 * nz),
        g = eye ? 0.02 : 0.18,
        den = nh * nh * (g * g - 1) + 1;
      gloss[i] = ((g * g) / (3.14 * den * den)) * (eye ? 0.01 : 0.02) * Math.max(nl, 0) * open;
      rim[i] = (1 - Math.abs(nz)) ** 2.5 * 0.16;
    }
    const { tri, part, atlas, ao } = L,
      mist = (this.dark ? 0.75 : 0.35) * 255;
    if (map >= 0) {
      const tone = (this.heatTone ||= new Float32Array(n * 3)),
        from = this.heat?.[map],
        { rv } = this.model,
        C = COLOURS[map];
      if (!from) return;
      for (let i = 0; i < n; i++) {
        const g = from[rv[i]] / MOST[map],
          t = Math.max(0, Math.min(1, map ? g : g * 0.5 + 0.5)) * 2,
          j = i * 3,
          nz = Math.abs(Q[6] * nor[j] + Q[7] * nor[j + 1] + Q[8] * nor[j + 2]),
          l = 255 * (0.62 + 0.42 * nz);
        for (let k = 0; k < 3; k++)
          tone[j + k] =
            l *
            (part[i] > 1.5
              ? 0.45
              : t < 1
                ? C[0][k] + (C[1][k] - C[0][k]) * t
                : C[1][k] + (C[2][k] - C[1][k]) * (t - 1));
      }
      cover(tri, xy, w, h, { at: z, buffer: this.depth }, (o, t, v, q) => {
        const a = tri[t] * 3,
          b = tri[t + 1] * 3,
          c = tri[t + 2] * 3,
          u = 1 - v - q;
        for (let k = 0; k < 3; k++) out[o * 4 + k] = u * tone[a + k] + v * tone[b + k] + q * tone[c + k];
        out[o * 4 + 3] = 255;
      });
      this.ctx.putImageData(this.buffer, left, over);
      return;
    }
    cover(tri, xy, w, h, { at: z, buffer: this.depth }, (o, t, v, q) => {
      const a = tri[t],
        b = tri[t + 1],
        c = tri[t + 2],
        u = 1 - v - q,
        i = o * 4,
        kind = part[a],
        mouth = kind > 1.5 && kind < 2.5,
        eye = kind > 2.5;
      let r = 0.5,
        g = 0.32,
        l = 0.28,
        seen = this.begun,
        own = 1;
      const s = u * atlas[a * 2] + v * atlas[b * 2] + q * atlas[c * 2],
        m = u * atlas[a * 2 + 1] + v * atlas[b * 2 + 1] + q * atlas[c * 2 + 1];
      if (!mouth) {
        const gx = Math.max(0, Math.min(AW - 1.001, s * AW - 0.5)),
          gy = Math.max(0, Math.min(AH - 1.001, m * AH - 0.5)),
          ix = gx | 0,
          iy = gy | 0,
          fx = gx - ix,
          fy = gy - iy,
          p = (iy * AW + ix) * 4,
          A = (1 - fx) * (1 - fy),
          B = fx * (1 - fy),
          C = (1 - fx) * fy,
          D = fx * fy,
          P = p + AW * 4;
        const e0 = done[p + 3] > 0 ? A : 0,
          e1 = done[p + 7] > 0 ? B : 0,
          e2 = done[P + 3] > 0 ? C : 0,
          e3 = done[P + 7] > 0 ? D : 0,
          sum = e0 + e1 + e2 + e3 || 1; // stay off texels outside the face
        r = (done[p] * e0 + done[p + 4] * e1 + done[P] * e2 + done[P + 4] * e3) / sum;
        g = (done[p + 1] * e0 + done[p + 5] * e1 + done[P + 1] * e2 + done[P + 5] * e3) / sum;
        l = (done[p + 2] * e0 + done[p + 6] * e1 + done[P + 2] * e2 + done[P + 6] * e3) / sum;
        own = (done[p + 3] * e0 + done[p + 7] * e1 + done[P + 3] * e2 + done[P + 7] * e3) / sum;
        if (!eye) seen = step(0.003, 0.07, own) * (1 - step(6, 12, u * err[a] + v * err[b] + q * err[c]));
      }
      if (mesh) {
        const e = Math.min(u, v, q) < 0.1 ? 0.05 + 0.5 * seen : 0;
        out[i] = line[0];
        out[i + 1] = line[1];
        out[i + 2] = line[2];
        out[i + 3] = 255 * e;
        return;
      }
      if (photo) {
        const y = r * 0.3 + g * 0.6 + l * 0.1;
        r = y + (r - y) * 0.9;
        g = y + (g - y) * 0.9;
        l = y + (l - y) * 0.9;
      }
      if (eye && photo) {
        const e = Math.hypot(((((s - 2 / 3) * 6) % 1) - 0.5) * 34, (m - 0.75) * 68),
          k1 = step(2.2, 2.8, e),
          k2 = step(5.6, 6.6, e),
          k = step(0.02, 0.2, own),
          mix = (d, br, wh, x) => {
            const y = d + (br - d) * k1,
              p = y + (wh - y) * k2;
            return p + (x - p) * k;
          };
        r = mix(0.02, 0.09, 0.42, r);
        g = mix(0.02, 0.05, 0.38, g);
        l = mix(0.02, 0.03, 0.35, l);
      }
      if (!photo) {
        const k = eye ? 1.25 : mouth ? 0.6 : 1;
        r = clay[0] * k;
        g = clay[1] * k;
        l = clay[2] * k;
      }
      const sh =
        (u * gloss[a] + v * gloss[b] + q * gloss[c]) *
        (photo ? 1 - step(0.5, 0.15, (r * 0.3 + g * 0.6 + l * 0.1) / Math.max(skin[1], 0.02)) * 0.9 : 0.35);
      if (mouth) {
        const k = ao[a] * 0.7;
        r *= k;
        g *= k;
        l *= k;
      } else {
        r = r * (u * lit[a * 3] + v * lit[b * 3] + q * lit[c * 3]) + sh;
        g = g * (u * lit[a * 3 + 1] + v * lit[b * 3 + 1] + q * lit[c * 3 + 1]) + sh;
        l = l * (u * lit[a * 3 + 2] + v * lit[b * 3 + 2] + q * lit[c * 3 + 2]) + sh;
      }
      const ghost = (u * rim[a] + v * rim[b] + q * rim[c]) * (1 - seen),
        al = seen + ghost || 1;
      out[i] = (shade(r) * seen + mist * ghost) / al;
      out[i + 1] = (shade(g) * seen + mist * ghost) / al;
      out[i + 2] = (shade(l) * seen + mist * ghost) / al;
      out[i + 3] = 255 * al;
    });
    if (this.hair && this.hairy && !mesh)
      this.drawHair(Q, w, h, focal, mid, (o, c) => {
        const i = o * 4;
        out[i] = c[0];
        out[i + 1] = c[1];
        out[i + 2] = c[2];
        out[i + 3] = 255;
      });
    this.ctx.putImageData(this.buffer, left, over);
  }

  /** Draw the true head as a given camera would see it, into this view's canvas. Returns the area used. */
  drawTruth(R, W, H, f, distance) {
    if (!this.w) return [0, 0, 1, 1];
    const k = Math.min(this.w / W, this.h / H),
      w = Math.floor(W * k),
      h = Math.floor(H * k),
      { n, tpos, tnor, xy, z, lit, colour, L } = this,
      out = this.blank(this.w, this.h);
    for (let i = 0, j = 0; i < n; i++, j += 3) {
      const x = tpos[j],
        y = tpos[j + 1],
        c = tpos[j + 2],
        X = R[0] * x + R[1] * y + R[2] * c,
        Y = R[3] * x + R[4] * y + R[5] * c,
        Z = R[6] * x + R[7] * y + R[8] * c,
        d = (f * k) / (distance - Z);
      xy[i * 2] = w / 2 + X * d;
      xy[i * 2 + 1] = h / 2 - Y * d;
      z[i] = Z;
      const a = tnor[j],
        b = tnor[j + 1],
        e = tnor[j + 2],
        ny = R[3] * a + R[4] * b + R[5] * e,
        l =
          0.45 +
          0.12 * ny +
          0.75 *
            Math.max(
              0,
              -0.394 * (R[0] * a + R[1] * b + R[2] * e) +
                0.473 * ny +
                0.788 * (R[6] * a + R[7] * b + R[8] * e),
            );
      for (let q = 0; q < 3; q++) lit[j + q] = colour[j + q] * l;
    }
    cover(L.tri, xy, w, this.h, { at: z, buffer: this.depth }, (o, t, v, q) => {
      const y = (o / w) | 0,
        x = o % w,
        i = (y * this.w + x) * 4,
        a = L.tri[t] * 3,
        b = L.tri[t + 1] * 3,
        c = L.tri[t + 2] * 3,
        u = 1 - v - q;
      for (let e = 0; e < 3; e++) out[i + e] = shade(u * lit[a + e] + v * lit[b + e] + q * lit[c + e]);
      out[i + 3] = 255;
    });
    this.ctx.putImageData(this.buffer, 0, 0);
    return [0, 0, w, h];
  }
}
