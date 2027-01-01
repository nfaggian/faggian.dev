// Builds a texture of the face from the camera, and draws the fitted head.
//
// Every texel keeps a running total of colour and of how well it has been seen. What the camera
// hasn't seen, or the fit isn't sure of, fades out. The room's light is estimated and divided out
// of each frame, so views from both sides match and the head can be lit again when it's drawn.
import * as T from './lib/three.module.min.js';

const SIZE = [1536, 1024], GLASS = [1024, 320], DEPTH = 384;   // texture sizes
const CAP = 9;                                   // most weight a texel can hold, so better views can still change it

// The camera image position of a model point. pose = (pixels per mm, tx, ty).
const CAMERA = `
  uniform mat3 R; uniform vec3 pose; uniform vec2 size; uniform float focal;
  vec3 turned(vec3 p) { return R * p; }
  vec2 project(vec3 c) { return (c.xy * pose.x + pose.yz) / (1.0 - c.z * pose.x / focal); }`;
// What to paint from: the frame, which parts of it are skin, hair or glasses, and the light in the room.
const FRAME = `
  uniform sampler2D video, mask, depth; uniform vec4 crop; uniform mat4 light; uniform vec3 skin; uniform vec2 size;
  vec3 linear(vec3 c) { return pow(c, vec3(2.2)); }
  vec4 kind(vec2 img) { return texture2D(mask, clamp((img - crop.xy) / crop.zw, 0.0, 1.0)); }
  vec3 evenly(vec3 c, vec3 n) { vec3 l = (light * vec4(1.0, n)).rgb; return c * skin / max(l, skin * 0.22); }`;
const ATLAS = 'attribute vec2 atlas; attribute float part, ao, err, inner; attribute vec2 shift;';

const pass = (gl, target, scene, camera) => { gl.setRenderTarget(target); gl.render(scene, camera); gl.setRenderTarget(null); };
const target = (w, h, o = {}) => new T.WebGLRenderTarget(w, h, { depthBuffer: false, type: T.HalfFloatType, ...o });

/** Where each vertex sits in the texture, which part of the head it is, how enclosed it is, and the triangles to draw. */
export function layout(M, aos, eyes) {
  const n = M.rv.length, atlas = new Float32Array(n * 2), part = new Float32Array(n), ao = new Float32Array(n), inner = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const m = M.mat[i], v = M.rv[i], x = M.mean[v * 3], y = M.mean[v * 3 + 1];
    part[i] = m < 2 ? m : m < 4 ? 2 : 3; ao[i] = aos[v] / 255;
    inner[i] = Math.hypot(x / 60, (y + 12) / 76);  // 0 at the middle of the face, 1 at its outline
    // The face gets most of the texture. The eyeballs are laid flat, as seen from the front.
    if (part[i] === 3) { const e = m < 6 ? 0 : 1, c = eyes[e]; atlas[i * 2] = 2 / 3 + (e + 0.5 + (x - c[0]) / 34) / 6; atlas[i * 2 + 1] = 0.75 + (y - c[1]) / 68; }
    else { const u = M.uv[i * 2] / 65535, w = M.uv[i * 2 + 1] / 65535; atlas[i * 2] = m ? 2 / 3 + u / 3 : u * 2 / 3; atlas[i * 2 + 1] = m ? w / 2 : w; }
    if (part[i] === 2) ao[i] = Math.max(0.1, Math.min(0.5, (y * 0 + M.mean[v * 3 + 2] - 60) / 90)) * (m === 3 ? 1 : 0.6);   // darker further back in the mouth
  }
  // The model has a clear shell inside each eye that isn't needed.
  const tri = []; for (let i = 0; i < M.tri.length; i += 3) if (M.mat[M.tri[i]] !== 5 && M.mat[M.tri[i]] !== 7) tri.push(M.tri[i], M.tri[i + 1], M.tri[i + 2]);
  return { atlas, part, ao, inner, tri: Uint16Array.from(tri) };
}
/** Colours for the made-up person: skin, mouth and eyes. */
export function truthColours(M, ao, eyes) {
  const n = M.rv.length, c = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) { const m = M.mat[i], v = M.rv[i], e = m > 3 && eyes[m < 6 ? 0 : 1], d = e && Math.hypot(M.mean[v * 3] - e[0], M.mean[v * 3 + 1] - e[1]); c.set(m < 2 ? [0.42, 0.26, 0.19].map((s) => s * (0.55 + 0.45 * ao[v] / 255)) : m < 4 ? [0.3, 0.1, 0.1] : d < 2.6 ? [0.01, 0.01, 0.01] : d < 6.4 ? [0.07, 0.05, 0.035] : [0.5, 0.47, 0.44], i * 3); }
  return c;
}

/**
 * Ask for 3D graphics. Safari can refuse every new request after the phone's graphics have been reset, sometimes only
 * for one kind of request, so try each kind. Returns null if there is nothing to be had.
 */
export function graphics(canvas) {
  for (const powerPreference of ['default', 'high-performance', 'low-power']) for (const antialias of [true, false]) {
    let gl = null; try { gl = canvas.getContext('webgl2', { alpha: true, depth: true, stencil: false, antialias, premultipliedAlpha: true, powerPreference }); } catch {}
    // It can also hand over one that is already dead.
    if (gl) return !gl.isContextLost() && gl.getShaderPrecisionFormat(gl.FRAGMENT_SHADER, gl.HIGH_FLOAT) ? gl : null;
  }
  return null;
}

export class View {
  constructor(canvas, context, model, ao, eyes) {
    Object.assign(this, { canvas, model, ao, eyes });
    const gl = this.gl = new T.WebGLRenderer({ canvas, context, antialias: true, alpha: true });
    gl.setPixelRatio(Math.min(devicePixelRatio, 2)); gl.autoClear = false; gl.outputColorSpace = T.LinearSRGBColorSpace;
    this.camera = new T.PerspectiveCamera(24, 1, 100, 3000); this.camera.position.set(0, 0, 780);
    const mip = { generateMipmaps: true, minFilter: T.LinearMipmapLinearFilter };
    this.atlas = [target(...SIZE, mip), target(...SIZE, mip)]; this.glass = [target(...GLASS, mip), target(...GLASS, mip)];
    this.depth = target(DEPTH, DEPTH, { depthBuffer: true, minFilter: T.NearestFilter, magFilter: T.NearestFilter });
    this.blank = new T.DataTexture(new Uint8Array([0, 0, 255, 255]), 1, 1); this.blank.needsUpdate = true;
    const mask = this.mask = new T.DataTexture(new Uint8Array(256 * 256 * 4), 256, 256); mask.minFilter = mask.magFilter = T.LinearFilter;
    this.shared = {
      R: { value: new T.Matrix3() }, pose: { value: new T.Vector3() }, size: { value: new T.Vector2(1, 1) }, focal: { value: 1 },
      video: { value: null }, mask: { value: this.blank }, depth: { value: this.depth.texture }, crop: { value: new T.Vector4(0, 0, 1, 1) }, light: { value: new T.Matrix4() }, skin: { value: new T.Vector3(0.45, 0.28, 0.2) },
      old: { value: null }, rate: { value: 1 }, hold: { value: 1 }, lids: { value: new T.Vector2(1, 1) }, lips: { value: 1 }, lenses: { value: 0 },
      eyeL: { value: new T.Vector3(...eyes[0]) }, eyeR: { value: new T.Vector3(...eyes[1]) },
    };
    this.makeHead(); this.makeGlasses(); this.makePainters(); this.makeTruth();
    this.offset = [0, 0]; this.clear(); this.resize();
  }

  dispose() { this.gl.dispose(); this.gl.forceContextLoss(); }

  /* ---------- geometry ---------- */
  makeHead() {
    const M = this.model, n = M.rv.length, g = this.geometry = new T.BufferGeometry(), a = (k, d, dyn) => { const b = new T.BufferAttribute(new Float32Array(n * d), d); if (dyn) b.setUsage(T.DynamicDrawUsage); g.setAttribute(k, b); return b.array; };
    this.pos = a('position', 3, true); this.nor = a('normal', 3, true); this.err = a('err', 1, true); this.shift = a('shift', 2, true);
    const L = layout(M, this.ao, this.eyes); for (const [k, d] of [['atlas', 2], ['part', 1], ['ao', 1], ['inner', 1]]) a(k, d).set(L[k]);
    g.setIndex(new T.BufferAttribute(L.tri, 1));
    this.normals = new Float32Array(M.nv * 3);

    const vertexShader = `${ATLAS} varying vec2 vAtlas; varying float vPart, vAo, vErr, vInner; varying vec3 vN, vP, vEye, vHead;
      void main() { vAtlas = atlas; vPart = part; vAo = ao; vErr = err; vInner = inner; vHead = position; vN = normalize(normalMatrix * normal); vec4 p = modelViewMatrix * vec4(position, 1.0); vP = p.xyz; gl_Position = projectionMatrix * p; }`;
    this.look = { atlasMap: { value: null }, photo: { value: 1 }, skin: this.shared.skin, line: { value: new T.Color() }, wire: { value: 0 }, clay: { value: new T.Vector3(0.36, 0.38, 0.4) }, dark: { value: 1 }, begun: { value: 0 }, texel: { value: new T.Vector2(1 / SIZE[0], 1 / SIZE[1]) } };
    const fragmentShader = `
      varying vec2 vAtlas; varying float vPart, vAo, vErr, vInner; varying vec3 vN, vP, vHead;
      uniform sampler2D atlasMap; uniform float photo, wire, dark, begun; uniform vec3 skin, clay, line; uniform vec2 texel;
      float grain(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f); vec4 h = fract(sin(vec4(dot(i, vec2(127.1, 311.7)), dot(i + vec2(1, 0), vec2(127.1, 311.7)), dot(i + vec2(0, 1), vec2(127.1, 311.7)), dot(i + 1.0, vec2(127.1, 311.7)))) * 43758.5); return mix(mix(h.x, h.y, f.x), mix(h.z, h.w, f.x), f.y); }
      float luma(vec3 c) { return dot(c, vec3(0.3, 0.6, 0.1)); }
      // Texels hold colour times weight, so a blurred level is a fair average of whatever was seen nearby.
      vec4 look(vec2 uv) {
        vec4 t = texture2D(atlasMap, uv);
        for (int i = 2; i < 8; i++) t += textureLod(atlasMap, uv, float(i)) * 0.05 * max(0.0, 1.0 - t.a * 8.0);
        return vec4(t.rgb / max(t.a, 1e-5), t.a); }
      float lobe(float nh, float a) { float d = nh * nh * (a * a - 1.0) + 1.0; return a * a / (3.14 * d * d); }
      void main() {
        bool eye = vPart > 2.5, mouth = vPart > 1.5 && !eye;
        float sure = 1.0 - smoothstep(3.5, 7.5, vErr);
        vec4 t = mouth ? vec4(vec3(0.5, 0.32, 0.28) , 1.0) : look(vAtlas);
        float near = mouth ? 1.0 : max(t.a, max(textureLod(atlasMap, vAtlas, 3.5).a, textureLod(atlasMap, vAtlas, 6.0).a * 0.7));
        float seen = smoothstep(0.01, 0.16, near) * sure; if (eye || mouth) seen = begun;
        if (wire > 0.5) { gl_FragColor = vec4(line, 1.0) * (0.05 + 0.5 * seen); return; }
        vec3 V = normalize(-vP), N = normalize(vN); if (!gl_FrontFacing) N = -N;
        vec3 base = mix(clay, mix(vec3(luma(t.rgb)), t.rgb, 0.86), photo); if (mouth && photo < 0.5) base = clay * 0.6;
        if (eye && photo > 0.5) { // a plain brown eye until the real one has been seen open and looking ahead
          vec2 e = vec2((fract((vAtlas.x - 0.6666667) * 6.0) - 0.5) * 34.0, (vAtlas.y - 0.75) * 68.0); float d = length(e);
          base = mix(mix(vec3(0.02), vec3(0.09, 0.05, 0.03), smoothstep(2.2, 2.8, d)), vec3(0.42, 0.38, 0.35), smoothstep(5.6, 6.6, d));
          base = mix(base, t.rgb, smoothstep(0.02, 0.2, texture2D(atlasMap, vAtlas).a)); } if (eye && photo < 0.5) base = clay * 1.25;
        float dull = smoothstep(0.5, 0.15, luma(base) / max(luma(skin), 0.02)) * photo;    // hair, brows and beards don't shine
        if (!eye && !mouth) { // fine relief from the photo itself, plus pores
          vec2 d = texel * 1.5; float h = luma(t.rgb), k = photo * smoothstep(0.05, 0.4, t.a) * (1.0 - 0.5 * dull);
          float gx = luma(texture2D(atlasMap, vAtlas + vec2(d.x, 0)).rgb) / max(texture2D(atlasMap, vAtlas + vec2(d.x, 0)).a, 1e-4) - h, gy = luma(texture2D(atlasMap, vAtlas + vec2(0, d.y)).rgb) / max(texture2D(atlasMap, vAtlas + vec2(0, d.y)).a, 1e-4) - h;
          vec2 pore = vec2(grain(vAtlas * vec2(1500, 1000)) - 0.5, grain(vAtlas * vec2(1500, 1000) + 37.0) - 0.5);
          vec3 T1 = normalize(cross(vec3(0, 1, 0), N)), T2 = cross(N, T1);
          N = normalize(N - (T1 * clamp(gx, -0.08, 0.08) + T2 * clamp(gy, -0.08, 0.08)) * 1.1 * k / max(luma(skin), 0.05) * 0.35 + (T1 * pore.x + T2 * pore.y) * 0.14 * photo * (1.0 - dull));
        }
        vec3 L = normalize(vec3(-0.5, 0.55, 0.9)), F = normalize(vec3(0.75, 0.1, 0.55)), H = normalize(L + V);
        float nl = dot(N, L), nv = max(dot(N, V), 0.0), open = mix(1.0, vAo, photo > 0.5 ? 0.45 : 0.85); if (eye) open = mix(0.55, 1.0, smoothstep(0.1, 0.5, vAo));
        // Light bleeds through skin, red most of all, so the edge of a shadow is soft and warm.
        vec3 wrap = photo > 0.5 && !eye ? vec3(0.38, 0.27, 0.23) : vec3(0.12), key = pow(max((nl + wrap) / (1.0 + wrap), 0.0), vec3(1.25));
        vec3 sky = mix(vec3(0.42, 0.4, 0.4), vec3(0.72, 0.75, 0.8), N.y * 0.5 + 0.5);
        vec3 lit = base * (sky * open + key * vec3(0.88, 0.88, 0.89) * mix(1.0, open, 0.5) + max(dot(N, F), 0.0) * 0.14 * open);
        float fresnel = 0.03 + 0.97 * pow(1.0 - max(dot(H, V), 0.0), 5.0), nh = max(dot(N, H), 0.0);
        float shine = eye ? lobe(nh, 0.07) * 0.2 : (lobe(nh, 0.4) * 0.5 + lobe(nh, 0.22) * 0.12) * (1.0 - 0.9 * dull) * (photo > 0.5 ? 1.0 : 0.35);
        lit += shine * fresnel * max(nl, 0.0) * 1.5 * open + pow(1.0 - nv, 4.0) * 0.07 * open * (1.0 - dull) * sky * (eye ? 0.0 : 1.0);
        if (mouth) lit = base * vAo * 0.7;
        vec3 c = pow(clamp(lit, 0.0, 1.0), vec3(1.0 / 2.2));
        // What is still only the average face: a faint outline, and nothing else.
        float ghost = pow(1.0 - nv, 2.5) * 0.16; vec3 mist = vec3(mix(0.35, 0.75, dark));
        gl_FragColor = vec4(mix(mist * ghost, c, seen), mix(ghost, 1.0, seen));
      }`;
    const make = (o) => { const m = new T.Mesh(g, new T.ShaderMaterial({ uniforms: this.look, vertexShader, fragmentShader, side: T.DoubleSide, transparent: true, premultipliedAlpha: true, blending: T.CustomBlending, blendSrc: T.OneFactor, blendDst: T.OneMinusSrcAlphaFactor, ...o })); m.frustumCulled = false; return m; };
    const first = make({ colorWrite: false, transparent: false }); first.renderOrder = -1;   // depth only, so just the nearest surface is drawn
    this.skinMesh = make({ depthFunc: T.LessEqualDepth }); this.wireMesh = make({ wireframe: true, depthFunc: T.LessEqualDepth }); this.wireMesh.visible = false;
    this.body = new T.Group(); this.body.position.set(0, 14, -20); this.body.add(first, this.skinMesh, this.wireMesh);
    this.head = new T.Group(); this.head.add(this.body); this.scene = new T.Scene(); this.scene.add(this.head);
  }

  /** A curved sheet where a pair of glasses would sit: flat across the eyes, then back along each temple. */
  makeGlasses() {
    const [l, r] = this.eyes, y0 = (l[1] + r[1]) / 2, z0 = (l[2] + r[2]) / 2 + 29, path = [], W = 69;
    for (let i = 0; i <= 10; i++) path.push([W + 7 - i * 0.55, z0 - 104 + i * 9.4]);
    for (let i = 1; i <= 6; i++) { const a = i / 6 * 1.57; path.push([W - 7 + 8 * Math.cos(a), z0 - 9 + 8 * Math.sin(a)]); }
    for (let i = 1; i <= 8; i++) { const x = (W - 7) * (1 - i / 8); path.push([x, z0 - 1 + 4 * (1 - (x / 62) ** 2)]); }
    const line = [...path, ...path.slice(0, -1).reverse().map(([x, z]) => [-x, z])], len = [0]; for (let i = 1; i < line.length; i++) len.push(len[i - 1] + Math.hypot(line[i][0] - line[i - 1][0], line[i][1] - line[i - 1][1]));
    const p = [], uv = [], id = [], n = line.length, rows = 8; for (let j = 0; j <= rows; j++) line.forEach(([x, z], i) => { p.push(x, y0 - 34 + 62 * j / rows, z); uv.push(len[i] / len[n - 1], j / rows); if (j < rows && i < n - 1) { const a = j * n + i; id.push(a, a + n, a + 1, a + 1, a + n, a + n + 1); } });
    const g = this.glassGeometry = new T.BufferGeometry(); g.setAttribute('position', new T.Float32BufferAttribute(p, 3)); g.setAttribute('atlas', new T.Float32BufferAttribute(uv, 2)); g.setIndex(id); g.computeVertexNormals();
    this.glassLook = { map: { value: null }, show: { value: 0 } };
    const m = this.glassMesh = new T.Mesh(g, new T.ShaderMaterial({ uniforms: this.glassLook, side: T.DoubleSide, transparent: true, depthWrite: false, premultipliedAlpha: true, blending: T.CustomBlending, blendSrc: T.OneFactor, blendDst: T.OneMinusSrcAlphaFactor,
      vertexShader: 'attribute vec2 atlas; varying vec2 v; varying vec3 vN; void main() { v = atlas; vN = normalize(normalMatrix * normal); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
      fragmentShader: `varying vec2 v; varying vec3 vN; uniform sampler2D map; uniform float show;
        void main() { vec4 t = texture2D(map, v); float a = smoothstep(0.14, 0.42, t.a) * show; if (a < 0.01) discard;
          float l = 0.75 + 0.35 * abs(vN.z); gl_FragColor = vec4(pow(clamp(t.rgb / max(t.a, 0.001) * l, 0.0, 1.0), vec3(1.0 / 2.2)) * a, a); }` }));
    m.frustumCulled = false; m.renderOrder = 2; m.visible = false; this.body.add(m);
  }

  makePainters() {
    const u = this.shared, plain = { depthTest: false, depthWrite: false, blending: T.NoBlending, side: T.DoubleSide };
    const scene = (geometry, material, before) => { const s = new T.Scene(), m = new T.Mesh(geometry, material); m.frustumCulled = false; if (before) s.add(before); s.add(m); return s; };
    const copy = (src) => { const m = new T.Mesh(new T.PlaneGeometry(2, 2), new T.ShaderMaterial({ ...plain, uniforms: { old: src }, vertexShader: 'varying vec2 v; void main() { v = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }', fragmentShader: 'varying vec2 v; uniform sampler2D old; void main() { gl_FragColor = textureLod(old, v, 0.0); }' })); m.frustumCulled = false; m.renderOrder = -1; return m; };
    this.depthScene = scene(this.geometry, new T.ShaderMaterial({ uniforms: u, side: T.DoubleSide, vertexShader: `${CAMERA} attribute float part; varying float z; varying float vPart; void main() { vec3 c = turned(position); z = c.z; vPart = part; gl_Position = vec4(project(c) / size * 2.0, -c.z / 300.0, 1.0); }`, fragmentShader: 'varying float z, vPart; void main() { if (vPart > 1.5) discard; gl_FragColor = vec4(z, 0.0, 0.0, 1.0); }' }));
    this.old = { value: null }; const paint = { ...u, old: this.old };
    this.bakeScene = scene(this.geometry, new T.ShaderMaterial({ ...plain, uniforms: paint,
      vertexShader: `${ATLAS} ${CAMERA} uniform vec3 eyeL, eyeR; varying vec2 vImg, vAt, vFlat, vZone; varying float vFace, vPart, vInner, vZ, vLow; varying vec3 vN;
        void main() { vec3 c = turned(position); vec2 px = project(c); vAt = atlas; vPart = part; vInner = inner; vZ = c.z; vFlat = px / size + 0.5; vImg = (px + shift) / size + 0.5;
          vN = normalize(turned(normal)); vFace = dot(vN, normalize(vec3(-px / focal, 1.0)));
          vZone = vec2(distance(position.xy, eyeL.xy), distance(position.xy, eyeR.xy)); vLow = position.y;
          gl_Position = vec4(atlas * 2.0 - 1.0, 0.0, 1.0); }`,
      fragmentShader: `${FRAME} varying vec2 vImg, vAt, vFlat, vZone; varying float vFace, vPart, vInner, vZ, vLow; varying vec3 vN; uniform sampler2D old; uniform float rate, hold, lips, lenses; uniform vec2 lids;
        void main() { if ((vPart > 1.5 && vPart < 2.5) || !(vFace > 0.1) || vImg != clamp(vImg, 0.002, 0.998)) discard;
          vec4 o = textureLod(old, vAt, 0.0);
          bool eye = vPart > 2.5;
          vec4 k = kind(vImg); float w = rate * pow(vFace, eye ? 3.0 : 4.0);
          // Leave out glasses, whatever covers the face, and anything the nose hides from the camera.
          w *= (1.0 - smoothstep(0.08, 0.3, k.r)) * smoothstep(0.55, 0.9, max(k.b, k.g));
          if (!eye && vZ < texture2D(depth, vFlat).r - 3.5) discard;
          float a = 1.0 - smoothstep(15.0, 24.0, vZone.x), b = 1.0 - smoothstep(15.0, 24.0, vZone.y);
          w *= mix(1.0, eye ? lids.x : max(lids.x, 0.04), a) * mix(1.0, eye ? lids.y : max(lids.y, 0.04), b) * mix(1.0, lips, smoothstep(-22.0, -32.0, vLow) * (1.0 - smoothstep(-80.0, -92.0, vLow)) * (1.0 - smoothstep(0.7, 1.0, vInner)));
          w *= 1.0 - smoothstep(-118.0, -150.0, vLow);                                        // the neck doesn't turn with the head
          vec3 c = linear(texture2D(video, vImg).rgb); c = eye ? c * skin / max((light * vec4(1.0, 0.0, 0.0, 1.0)).rgb, skin * 0.22) : evenly(c, vN);
          // Eyes hold less, because they blur if many glances are averaged.
          // Reflections in lenses move as the head turns, and only ever add light, so go by the darker view.
          if (lenses > 0.5 && o.a > 0.02) { float d = dot(c - o.rgb / o.a, vec3(0.33)) / max(dot(skin, vec3(0.33)), 0.05), z = max(a, b) * step(0.3, k.b); w *= mix(1.0, exp(-7.0 * max(d - 0.1, 0.0)), z); o *= 1.0 - z * rate * 0.5 * smoothstep(0.15, 0.5, -d); }
          float keep = min(1.0, hold * (eye ? 0.12 : 1.0) / max(o.a + w, 1e-5)); gl_FragColor = (o + vec4(min(c, 1.5), 1.0) * w) * keep; }` }), copy(this.old));
    this.oldGlass = { value: null };
    this.glassScene = scene(this.glassGeometry, new T.ShaderMaterial({ ...plain, uniforms: { ...u, old: this.oldGlass },
      vertexShader: `attribute vec2 atlas; ${CAMERA} varying vec2 vImg, vAt; varying float vFace, vZ;
        void main() { vec3 c = turned(position); vec2 px = project(c); vAt = atlas; vImg = px / size + 0.5; vZ = c.z; vFace = abs(dot(normalize(turned(normal)), normalize(vec3(-px / focal, 1.0)))); gl_Position = vec4(atlas * 2.0 - 1.0, 0.0, 1.0); }`,
      fragmentShader: `${FRAME} varying vec2 vImg, vAt; varying float vFace, vZ; uniform sampler2D old; uniform float rate;
        void main() { vec4 o = textureLod(old, vAt, 0.0); gl_FragColor = o; if (vImg != clamp(vImg, 0.002, 0.998) || vZ < texture2D(depth, vImg).r - 2.0) return;
          float m = smoothstep(0.2, 0.6, kind(vImg).r), w = clamp(rate * 0.35 * pow(vFace, 5.0), 0.0, 1.0);
          vec3 c = linear(texture2D(video, vImg).rgb) * skin / max((light * vec4(1.0, 0.0, 0.0, 1.0)).rgb, skin * 0.22);
          gl_FragColor = mix(o, vec4(min(c, 1.5) * m, m), w); }` }), copy(this.oldGlass));
  }

  /** The made-up person, as the made-up camera sees them. */
  makeTruth() {
    const g = this.truthGeometry = new T.BufferGeometry(); for (const k of ['position', 'normal']) g.setAttribute(k, new T.BufferAttribute(new Float32Array(this.pos.length), 3));
    const c = truthColours(this.model, this.ao, this.eyes);
    g.setAttribute('color', new T.BufferAttribute(c, 3)); g.setIndex(this.geometry.index);
    const mesh = new T.Mesh(g, new T.MeshStandardMaterial({ vertexColors: true, roughness: 0.55 })); mesh.frustumCulled = false; this.truth = new T.Group(); this.truth.add(mesh);
    this.truthScene = new T.Scene(); const key = new T.DirectionalLight(0xfff4ea, 2.4); key.position.set(-250, 300, 500); this.truthScene.add(new T.HemisphereLight(0xffffff, 0x8b807a, 1.9), key, this.truth);
  }

  /* ---------- shape ---------- */
  /** Copy a shape into a geometry, with smooth normals across texture seams. */
  fill(verts, pos, nor, g) {
    const { rv, tri } = this.model, { normals } = this; normals.fill(0);
    for (let i = 0; i < tri.length; i += 3) {
      const a = rv[tri[i]] * 3, b = rv[tri[i + 1]] * 3, c = rv[tri[i + 2]] * 3;
      const x = verts[b] - verts[a], y = verts[b + 1] - verts[a + 1], z = verts[b + 2] - verts[a + 2];
      const u = verts[c] - verts[a], v = verts[c + 1] - verts[a + 1], w = verts[c + 2] - verts[a + 2];
      const nx = y * w - z * v, ny = z * u - x * w, nz = x * v - y * u;
      normals[a] += nx; normals[a + 1] += ny; normals[a + 2] += nz; normals[b] += nx; normals[b + 1] += ny; normals[b + 2] += nz; normals[c] += nx; normals[c + 1] += ny; normals[c + 2] += nz;
    }
    for (let i = 0; i < rv.length; i++) {
      const v = rv[i] * 3, x = normals[v], y = normals[v + 1], z = normals[v + 2], l = 1 / (Math.sqrt(x * x + y * y + z * z) || 1);
      pos[i * 3] = verts[v]; pos[i * 3 + 1] = verts[v + 1]; pos[i * 3 + 2] = verts[v + 2];
      nor[i * 3] = x * l; nor[i * 3 + 1] = y * l; nor[i * 3 + 2] = z * l;
    }
    g.attributes.position.needsUpdate = g.attributes.normal.needsUpdate = true;
  }
  setShape(verts) { this.fill(verts, this.pos, this.nor, this.geometry); }
  setTruth(verts) { const a = this.truthGeometry.attributes; this.fill(verts, a.position.array, a.normal.array, this.truthGeometry); }
  spreadTo(values, dims, name) { const { rv } = this.model, a = this.geometry.attributes[name]; for (let i = 0; i < rv.length; i++) for (let k = 0; k < dims; k++) a.array[i * dims + k] = values[rv[i] * dims + k]; a.needsUpdate = true; }

  /* ---------- painting ---------- */
  useVideo(source) { this.video?.dispose(); this.video = source && new T.CanvasTexture(source); if (this.video) { this.video.generateMipmaps = false; this.video.minFilter = T.LinearFilter; } this.shared.video.value = this.video; }
  useMask(data, crop) { if (data) { this.mask.image.data.set(data); this.mask.needsUpdate = true; this.shared.crop.value.set(...crop); } this.shared.mask.value = data ? this.mask : this.blank; }

  /** Add the current frame to the texture. light: 3 rows of 4, how each colour changes with the way the skin faces. */
  bake(pose, size, f, { rate, hold, light, skin, lids, lips, glasses }) {
    const u = this.shared, { gl, camera } = this; this.video.needsUpdate = true; this.look.begun.value = Math.min(1, this.look.begun.value + 0.3);
    u.R.value.set(...pose.R); u.pose.value.set(pose.s, ...pose.t); u.size.value.set(...size); u.focal.value = f; u.rate.value = rate; u.hold.value = hold * CAP;
    u.light.value.set(...light[0], ...light[1], ...light[2], 0, 0, 0, 1); u.skin.value.set(...skin); u.lids.value.set(...lids); u.lips.value = lips; u.lenses.value = glasses ? 1 : 0;
    gl.setClearColor(0, 0); gl.setRenderTarget(this.depth); gl.setClearColor(new T.Color(-999, 0, 0), 1); gl.clear(); gl.setClearColor(0, 0);
    pass(gl, this.depth, this.depthScene, camera);
    this.old.value = this.atlas[0].texture; pass(gl, this.atlas[1], this.bakeScene, camera); this.atlas.reverse();
    if (glasses) { this.oldGlass.value = this.glass[0].texture; pass(gl, this.glass[1], this.glassScene, camera); this.glass.reverse(); }
  }

  /** Forget part of what was painted, when the shape under it has changed. */
  clear() { const { gl } = this; this.look.begun.value = 0; gl.setClearColor(0, 0); for (const t of [...this.atlas, ...this.glass]) { gl.setRenderTarget(t); gl.clear(); } gl.setRenderTarget(null); }

  /* ---------- drawing ---------- */
  setStyle(style, ink, dark) { this.look.photo.value = style === 'photo' ? 1 : 0; this.look.wire.value = style === 'mesh' ? 1 : 0; this.skinMesh.visible = style !== 'mesh'; this.wireMesh.visible = style === 'mesh'; this.look.line.value.set(ink).convertLinearToSRGB(); this.look.dark.value = dark ? 1 : 0; this.style = style; }
  setGlasses(amount, move) { this.glassLook.show.value = amount; this.glasses = amount > 0.02; if (move) { this.glassGeometry.userData.y ||= Float32Array.from(this.glassGeometry.attributes.position.array); const a = this.glassGeometry.attributes.position, b = this.glassGeometry.userData.y; for (let i = 0; i < b.length; i++) a.array[i] = b[i] + move[i % 3]; a.needsUpdate = true; } }

  resize() {
    const { clientWidth: w, clientHeight: h } = this.canvas; if (!w || !h) return;
    this.gl.setSize(w, h, false); this.camera.aspect = w / h;
    this.camera.fov = w < h ? 2 * Math.atan(Math.tan(0.19) * h / w * 0.95) * 57.3 : 26.5; this.camera.updateProjectionMatrix();
  }

  turn(group, R, offset) {
    group.quaternion.setFromRotationMatrix(new T.Matrix4().set(R[0], R[1], R[2], 0, R[3], R[4], R[5], 0, R[6], R[7], R[8], 0, 0, 0, 0, 1));
    if (offset) group.quaternion.premultiply(new T.Quaternion().setFromEuler(new T.Euler(offset[1], offset[0], 0, 'XYZ')));
  }
  draw(R) {
    const { gl } = this; this.turn(this.head, R, this.offset);
    this.look.atlasMap.value = this.atlas[0].texture; this.glassLook.map.value = this.glass[0].texture; this.glassMesh.visible = !!this.glasses && this.style === 'photo';
    gl.setClearColor(0, 0); gl.clear(); gl.render(this.scene, this.camera);
  }

  /** Draw the true head as a given camera would see it. Returns the area used, in canvas pixels. */
  drawTruth(R, W, H, f, distance) {
    const { gl } = this, cam = this.eye ||= new T.PerspectiveCamera(), { width, height } = this.canvas, k = Math.min(width / W, height / H), d = gl.getPixelRatio();
    cam.fov = 2 * Math.atan(H / 2 / f) * 57.29578; cam.aspect = W / H; cam.near = 100; cam.far = 3000; cam.position.z = distance; cam.updateProjectionMatrix();
    this.turn(this.truth, R); gl.outputColorSpace = T.SRGBColorSpace; gl.setViewport(0, 0, W * k / d, H * k / d); gl.setClearColor(0, 0); gl.clear(); gl.render(this.truthScene, cam);
    gl.setViewport(0, 0, width / d, height / d); gl.outputColorSpace = T.LinearSRGBColorSpace;
    return [0, height - H * k, W * k, H * k];
  }
}
