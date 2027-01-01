// Loads the packed morphable model and turns coefficients into vertices.
// s = mean + S_id * alpha + S_ex * w, in millimetres. x is the subject's left, y up, z out of the face.

const TYPES = { float32: Float32Array, int8: Int8Array, uint8: Uint8Array, uint16: Uint16Array };

export async function gunzip(buffer) {
  const stream = new Blob([buffer]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Response(stream).arrayBuffer();
}

export function parseModel(buf) {
  const n = new DataView(buf).getUint32(0, true);
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n)));
  const a = {};
  for (const [k, [type, off, size]] of Object.entries(head.arrays))
    a[k] = new TYPES[type](buf, 4 + n + off, size);
  return new Model(head, a);
}

export class Model {
  constructor(head, a) {
    Object.assign(this, a);
    this.nv = head.nv;
    this.nid = head.nid;
    this.nex = head.expressions.length;
    this.expressions = head.expressions;
    this.materials = head.materials;
    this.idScale = head.idScale;
    this.exScale = head.exScale;
    this.neutral = Float32Array.from(this.mean);
    // Most expression shapes move a small part of the face, so keep only the part each one moves.
    this.exSpan = [];
    const m = this.nv * 3;
    for (let k = 0; k < this.nex; k++) {
      let lo = 0,
        hi = m;
      const o = k * m;
      while (lo < hi && !this.ex[o + lo]) lo++;
      while (hi > lo && !this.ex[o + hi - 1]) hi--;
      this.exSpan.push([lo, hi]);
    }
  }
  setIdentity(alpha) {
    const { mean, id, idScale, neutral, nid } = this,
      m = this.nv * 3;
    neutral.set(mean);
    for (let k = 0; k < nid; k++) {
      const s = alpha[k] * idScale[k];
      if (Math.abs(s) < 1e-7) continue;
      for (let i = 0, o = k * m; i < m; i++) neutral[i] += s * id[o + i];
    }
  }
  setExpression(w, out) {
    const { ex, exScale, neutral } = this,
      m = this.nv * 3;
    out.set(neutral);
    for (let k = 0; k < this.nex; k++) {
      if (w[k] < 0.01) continue;
      const s = w[k] * exScale[k],
        [lo, hi] = this.exSpan[k],
        o = k * m;
      for (let i = lo; i < hi; i++) out[i] += s * ex[o + i];
    }
  }
}
