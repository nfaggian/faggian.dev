// Builds a texture of the face from the camera, and draws the fitted head.
//
// Every texel keeps a running total of colour and of how well it has been seen. What the camera
// hasn't seen, or the fit isn't sure of, fades out. The room's light is estimated and divided out
// of each frame, so views from both sides match and the head can be lit again when it's drawn.
import * as T from './lib/three.module.min.js';
import { TH, RW, LOW, H, STRANDS, STEPS } from './hair.js';

const SIZE = [1536, 1024],
  GLASS = [1024, 320],
  HAIR = [1024, 768],
  DEPTH = 384;
const PHONE = typeof matchMedia === 'function' && matchMedia('(pointer: coarse)').matches,
  COMBED = PHONE ? [512, 352] : [1024, 704],
  LAYERS = PHONE ? 12 : 22; // phones get fewer layers of hair, and coarser strands in them   // texture sizes
const CAP = 9; // most weight a texel can hold, so better views can still change it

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

const pass = (gl, target, scene, camera) => {
  gl.setRenderTarget(target);
  gl.render(scene, camera);
  gl.setRenderTarget(null);
};
const target = (w, h, o = {}) =>
  new T.WebGLRenderTarget(w, h, { depthBuffer: false, type: T.HalfFloatType, ...o });

/** Where each vertex sits in the texture, which part of the head it is, how enclosed it is, and the triangles to draw. */
export function layout(M, aos, eyes) {
  const n = M.rv.length,
    atlas = new Float32Array(n * 2),
    part = new Float32Array(n),
    ao = new Float32Array(n),
    inner = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const m = M.mat[i],
      v = M.rv[i],
      x = M.mean[v * 3],
      y = M.mean[v * 3 + 1];
    part[i] = m < 2 ? m : m < 4 ? 2 : 3;
    ao[i] = aos[v] / 255;
    inner[i] = Math.hypot(x / 60, (y + 12) / 76); // 0 at the middle of the face, 1 at its outline
    // The face gets most of the texture. The eyeballs are laid flat, as seen from the front.
    if (part[i] === 3) {
      const e = m < 6 ? 0 : 1,
        c = eyes[e];
      atlas[i * 2] = 2 / 3 + (e + 0.5 + (x - c[0]) / 34) / 6;
      atlas[i * 2 + 1] = 0.75 + (y - c[1]) / 68;
    } else {
      const u = M.uv[i * 2] / 65535,
        w = M.uv[i * 2 + 1] / 65535;
      atlas[i * 2] = m ? 2 / 3 + u / 3 : (u * 2) / 3;
      atlas[i * 2 + 1] = m ? w / 2 : w;
    }
    if (part[i] === 2)
      ao[i] = Math.max(0.1, Math.min(0.5, (y * 0 + M.mean[v * 3 + 2] - 60) / 90)) * (m === 3 ? 1 : 0.6); // darker further back in the mouth
  }
  // The model has a clear shell inside each eye that isn't needed.
  const tri = [];
  for (let i = 0; i < M.tri.length; i += 3)
    if (M.mat[M.tri[i]] !== 5 && M.mat[M.tri[i]] !== 7) tri.push(M.tri[i], M.tri[i + 1], M.tri[i + 2]);
  return { atlas, part, ao, inner, tri: Uint16Array.from(tri) };
}
/** Colours for the made-up person: skin, mouth and eyes. */
export function truthColours(M, ao, eyes) {
  const n = M.rv.length,
    c = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const m = M.mat[i],
      v = M.rv[i],
      e = m > 3 && eyes[m < 6 ? 0 : 1],
      d = e && Math.hypot(M.mean[v * 3] - e[0], M.mean[v * 3 + 1] - e[1]);
    c.set(
      m < 2
        ? [0.42, 0.26, 0.19].map((s) => s * (0.55 + (0.45 * ao[v]) / 255))
        : m < 4
          ? [0.3, 0.1, 0.1]
          : d < 2.6
            ? [0.01, 0.01, 0.01]
            : d < 6.4
              ? [0.07, 0.05, 0.035]
              : [0.5, 0.47, 0.44],
      i * 3,
    );
  }
  return c;
}

/**
 * Ask for 3D graphics. Safari can refuse every new request after the phone's graphics have been reset, sometimes only
 * for one kind of request, so try each kind. Returns null if there is nothing to be had.
 */
export function graphics(canvas) {
  for (const powerPreference of ['default', 'high-performance', 'low-power'])
    for (const antialias of [true, false]) {
      let gl = null;
      try {
        gl = canvas.getContext('webgl2', {
          alpha: true,
          depth: true,
          stencil: false,
          antialias,
          premultipliedAlpha: true,
          powerPreference,
        });
      } catch {}
      // It can also hand over one that is already dead.
      if (gl)
        return !gl.isContextLost() && gl.getShaderPrecisionFormat(gl.FRAGMENT_SHADER, gl.HIGH_FLOAT)
          ? gl
          : null;
    }
  return null;
}

/** The row under the head: how far it's turned in each, in radians (the page shows the canvas mirrored, so the left side ends up on the left), and how much of the height the row takes. */
export const SIDES = [Math.PI / 2, Math.PI / 4, -Math.PI / 4, -Math.PI / 2],
  ROW = 0.22,
  HEAT = 0.25,
  HEAD = 24;
/** The row of heat maps under that: the error from each side, then the difference from the average. */
export const MAPS = [
  [Math.PI / 2, 1],
  [-Math.PI / 2, 1],
  [Math.PI / 2, 0],
  [-Math.PI / 2, 0],
];
/** Where the colours run out, in mm, for the difference (either way) and the error, and the colours. */
export const MOST = [8, 4],
  COLOURS = [
    [
      [0.13, 0.4, 0.72],
      [0.9, 0.9, 0.88],
      [0.8, 0.25, 0.14],
    ],
    [
      [0.95, 0.93, 0.87],
      [0.93, 0.6, 0.2],
      [0.5, 0.06, 0.22],
    ],
  ];
const LABEL = 24; // pixels under each small view for its label
export const turned = (a) => [Math.cos(a), 0, Math.sin(a), 0, 1, 0, -Math.sin(a), 0, Math.cos(a)];
const smoothstep = (a, b, x) => {
  const t = Math.max(0, Math.min(1, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

export class View {
  constructor(canvas, context, model, ao, eyes) {
    Object.assign(this, { canvas, model, ao, eyes });
    const gl = (this.gl = new T.WebGLRenderer({ canvas, context, antialias: true, alpha: true }));
    gl.setPixelRatio(Math.min(devicePixelRatio, 2));
    gl.autoClear = false;
    gl.outputColorSpace = T.LinearSRGBColorSpace;
    this.camera = new T.PerspectiveCamera(24, 1, 100, 3000);
    this.camera.position.set(0, 0, 780);
    const mip = { generateMipmaps: true, minFilter: T.LinearMipmapLinearFilter };
    this.atlas = [target(...SIZE, mip), target(...SIZE, mip)];
    this.glass = [target(...GLASS, mip), target(...GLASS, mip)];
    this.locks = [0, 1].map(() => {
      const t = target(...HAIR, mip);
      t.texture.wrapS = T.RepeatWrapping;
      return t;
    });
    this.depth = target(DEPTH, DEPTH, {
      depthBuffer: true,
      minFilter: T.NearestFilter,
      magFilter: T.NearestFilter,
    });
    this.blank = new T.DataTexture(new Uint8Array([0, 0, 255, 255]), 1, 1);
    this.blank.needsUpdate = true;
    const mask = (this.mask = new T.DataTexture(new Uint8Array(256 * 256 * 4), 256, 256));
    mask.minFilter = mask.magFilter = T.LinearFilter;
    this.shared = {
      R: { value: new T.Matrix3() },
      pose: { value: new T.Vector3() },
      size: { value: new T.Vector2(1, 1) },
      focal: { value: 1 },
      video: { value: null },
      mask: { value: this.blank },
      depth: { value: this.depth.texture },
      crop: { value: new T.Vector4(0, 0, 1, 1) },
      light: { value: new T.Matrix4() },
      skin: { value: new T.Vector3(0.45, 0.28, 0.2) },
      old: { value: null },
      rate: { value: 1 },
      hold: { value: 1 },
      lids: { value: new T.Vector2(1, 1) },
      lips: { value: 1 },
      lenses: { value: 0 },
      eyeL: { value: new T.Vector3(...eyes[0]) },
      eyeR: { value: new T.Vector3(...eyes[1]) },
    };
    this.makeHead();
    this.makeGlasses();
    this.makeHair();
    this.makePainters();
    this.makeTruth();
    this.sheet = new T.Mesh(
      new T.PlaneGeometry(2, 2),
      new T.ShaderMaterial({
        uniforms: { map: { value: null } },
        depthTest: false,
        depthWrite: false,
        transparent: true,
        premultipliedAlpha: true,
        blending: T.CustomBlending,
        blendSrc: T.OneFactor,
        blendDst: T.OneMinusSrcAlphaFactor,
        vertexShader: 'varying vec2 v; void main() { v = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }',
        fragmentShader:
          'varying vec2 v; uniform sampler2D map; void main() { gl_FragColor = texture2D(map, v); }',
      }),
    );
    this.sheet.frustumCulled = false;
    this.sheetScene = new T.Scene();
    this.sheetScene.add(this.sheet);
    this.offset = [0, 0];
    this.clear();
    this.resize();
  }

  dispose() {
    this.gl.dispose();
    this.gl.forceContextLoss();
  }

  /* ---------- geometry ---------- */
  makeHead() {
    const M = this.model,
      n = M.rv.length,
      g = (this.geometry = new T.BufferGeometry()),
      a = (k, d, dyn) => {
        const b = new T.BufferAttribute(new Float32Array(n * d), d);
        if (dyn) b.setUsage(T.DynamicDrawUsage);
        g.setAttribute(k, b);
        return b.array;
      };
    this.pos = a('position', 3, true);
    this.nor = a('normal', 3, true);
    this.err = a('err', 1, true);
    this.shift = a('shift', 2, true);
    a('heat', 2, true);
    const L = layout(M, this.ao, this.eyes);
    for (const [k, d] of [
      ['atlas', 2],
      ['part', 1],
      ['ao', 1],
      ['inner', 1],
    ])
      a(k, d).set(L[k]);
    g.setIndex(new T.BufferAttribute(L.tri, 1));
    this.normals = new Float32Array(M.nv * 3);

    const vertexShader = `${ATLAS} varying vec2 vAtlas; varying float vPart, vAo, vErr, vInner; varying vec3 vN, vP, vEye, vHead;
      void main() { vAtlas = atlas; vPart = part; vAo = ao; vErr = err; vInner = inner; vHead = position; vN = normalize(normalMatrix * normal); vec4 p = modelViewMatrix * vec4(position, 1.0); vP = p.xyz; gl_Position = projectionMatrix * p; }`;
    this.look = {
      atlasMap: { value: null },
      photo: { value: 1 },
      skin: this.shared.skin,
      line: { value: new T.Color() },
      wire: { value: 0 },
      clay: { value: new T.Vector3(0.36, 0.38, 0.4) },
      dark: { value: 1 },
      begun: { value: 0 },
      texel: { value: new T.Vector2(1 / SIZE[0], 1 / SIZE[1]) },
    };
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
        float sure = 1.0 - smoothstep(9.0, 16.0, vErr);
        vec4 t = mouth ? vec4(vec3(0.5, 0.32, 0.28) , 1.0) : look(vAtlas);
        float near = mouth ? 1.0 : max(max(t.a, textureLod(atlasMap, vAtlas, 3.5).a), vPart < 0.5 ? max(textureLod(atlasMap, vAtlas, 5.5).a, textureLod(atlasMap, vAtlas, 7.2).a * 0.4) : 0.0);
        float seen = smoothstep(0.0008, 0.03, near) * sure; if (eye || mouth) seen = begun;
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
    const make = (o) => {
      const m = new T.Mesh(
        g,
        new T.ShaderMaterial({
          uniforms: this.look,
          vertexShader,
          fragmentShader,
          side: T.DoubleSide,
          transparent: true,
          premultipliedAlpha: true,
          blending: T.CustomBlending,
          blendSrc: T.OneFactor,
          blendDst: T.OneMinusSrcAlphaFactor,
          ...o,
        }),
      );
      m.frustumCulled = false;
      return m;
    };
    const first = make({ colorWrite: false, transparent: false });
    first.renderOrder = -1; // depth only, so just the nearest surface is drawn
    this.skinMesh = make({ depthFunc: T.LessEqualDepth });
    this.wireMesh = make({ wireframe: true, depthFunc: T.LessEqualDepth });
    this.wireMesh.visible = false;
    this.body = new T.Group();
    this.body.position.set(0, 14, -20);
    this.body.add(first, this.skinMesh, this.wireMesh);
    const vec = (c) => `vec3(${c.map((v) => v.toFixed(3)).join(', ')})`,
      ramp = ([a, b, c]) =>
        `mix(mix(${vec(a)}, ${vec(b)}, min(1.0, t * 2.0)), ${vec(c)}, max(0.0, t * 2.0 - 1.0))`;
    this.which = { value: 0 };
    this.heatMesh = new T.Mesh(
      g,
      new T.ShaderMaterial({
        uniforms: { which: this.which },
        side: T.DoubleSide,
        vertexShader:
          'attribute vec2 heat; attribute float part; varying vec2 h; varying vec3 n; varying float p; void main() { h = heat; p = part; n = normalMatrix * normal; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
        fragmentShader: `varying vec2 h; varying vec3 n; varying float p; uniform float which; void main() { float t = clamp(which < 0.5 ? h.x * 0.5 + 0.5 : h.y, 0.0, 1.0); vec3 c = which < 0.5 ? ${ramp(COLOURS[0])} : ${ramp(COLOURS[1])}; if (p > 1.5) c = vec3(0.45); gl_FragColor = vec4(c * (0.62 + 0.42 * abs(normalize(n).z) + 0.1 * normalize(n).y), 1.0); }`,
      }),
    );
    this.heatMesh.frustumCulled = false;
    this.heatMesh.visible = false;
    this.body.add(this.heatMesh);
    this.head = new T.Group();
    this.head.add(this.body);
    this.scene = new T.Scene();
    this.scene.add(this.head);
  }

  /** A curved sheet where a pair of glasses would sit: flat across the eyes, then back along each temple. */
  makeGlasses() {
    const [l, r] = this.eyes,
      y0 = (l[1] + r[1]) / 2,
      z0 = (l[2] + r[2]) / 2 + 29,
      path = [],
      W = 69;
    for (let i = 0; i <= 10; i++) path.push([W + 7 - i * 0.55, z0 - 104 + i * 9.4]);
    for (let i = 1; i <= 6; i++) {
      const a = (i / 6) * 1.57;
      path.push([W - 7 + 8 * Math.cos(a), z0 - 9 + 8 * Math.sin(a)]);
    }
    for (let i = 1; i <= 8; i++) {
      const x = (W - 7) * (1 - i / 8);
      path.push([x, z0 - 1 + 4 * (1 - (x / 62) ** 2)]);
    }
    const line = [
        ...path,
        ...path
          .slice(0, -1)
          .reverse()
          .map(([x, z]) => [-x, z]),
      ],
      len = [0];
    for (let i = 1; i < line.length; i++)
      len.push(len[i - 1] + Math.hypot(line[i][0] - line[i - 1][0], line[i][1] - line[i - 1][1]));
    const p = [],
      uv = [],
      id = [],
      n = line.length,
      rows = 8;
    for (let j = 0; j <= rows; j++)
      line.forEach(([x, z], i) => {
        p.push(x, y0 - 34 + (62 * j) / rows, z);
        uv.push(len[i] / len[n - 1], j / rows);
        if (j < rows && i < n - 1) {
          const a = j * n + i;
          id.push(a, a + n, a + 1, a + 1, a + n, a + n + 1);
        }
      });
    const g = (this.glassGeometry = new T.BufferGeometry());
    g.setAttribute('position', new T.Float32BufferAttribute(p, 3));
    g.setAttribute('atlas', new T.Float32BufferAttribute(uv, 2));
    g.setIndex(id);
    g.computeVertexNormals();
    this.glassLook = { map: { value: null }, show: { value: 0 } };
    const m = (this.glassMesh = new T.Mesh(
      g,
      new T.ShaderMaterial({
        uniforms: this.glassLook,
        side: T.DoubleSide,
        transparent: true,
        depthWrite: false,
        premultipliedAlpha: true,
        blending: T.CustomBlending,
        blendSrc: T.OneFactor,
        blendDst: T.OneMinusSrcAlphaFactor,
        vertexShader:
          'attribute vec2 atlas; varying vec2 v; varying vec3 vN; void main() { v = atlas; vN = normalize(normalMatrix * normal); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
        fragmentShader: `varying vec2 v; varying vec3 vN; uniform sampler2D map; uniform float show;
        void main() { vec4 t = texture2D(map, v); float a = smoothstep(0.14, 0.42, t.a) * show; if (a < 0.01) discard;
          float l = 0.75 + 0.35 * abs(vN.z); gl_FragColor = vec4(pow(clamp(t.rgb / max(t.a, 0.001) * l, 0.0, 1.0), vec3(1.0 / 2.2)) * a, a); }`,
      }),
    ));
    m.frustumCulled = false;
    m.renderOrder = 2;
    m.visible = false;
    this.body.add(m);
  }

  /** Hair: many thin layers between the scalp side of the hair and its outside. Each layer lets through the strands that reach its height. */
  makeHair() {
    const g = (this.hairGeometry = new T.BufferGeometry()),
      across = TH + 1,
      n = across * RW,
      a = (k, d) => {
        const b = new T.BufferAttribute(new Float32Array(n * d), d);
        b.setUsage(T.DynamicDrawUsage);
        g.setAttribute(k, b);
        return b.array;
      };
    for (const [k, d] of [
      ['position', 3],
      ['inner', 3],
      ['normal', 3],
      ['flow', 3],
      ['show', 3],
      ['atlas', 2],
    ])
      a(k, d);
    const uv = g.attributes.atlas.array,
      id = [];
    for (let j = 0; j < RW; j++)
      for (let i = 0; i < across; i++) {
        uv[(j * across + i) * 2] = i / TH;
        uv[(j * across + i) * 2 + 1] = (j + 0.5) / RW;
        if (j < RW - 1 && i < TH) {
          const o = j * across + i;
          id.push(o, o + 1, o + across, o + 1, o + across + 1, o + across);
        }
      }
    g.setIndex(id);
    // Random dots, and the same dots smeared along the hair's direction, which is what makes them strands.
    const dots = new Uint8Array(256 * 256 * 4);
    let dot = 12345;
    for (let i = 0; i < dots.length; i++) {
      dot = (Math.imul(dot, 1664525) + 1013904223) | 0;
      dots[i] = dot >>> 24;
    }
    const noise = (this.hairNoise = new T.DataTexture(dots, 256, 256));
    noise.wrapS = noise.wrapT = T.RepeatWrapping;
    noise.minFilter = noise.magFilter = T.LinearFilter;
    noise.needsUpdate = true;
    const way = (this.hairWay = new T.DataTexture(new Uint8Array(TH * RW * 4), TH, RW));
    way.wrapS = T.RepeatWrapping;
    way.minFilter = way.magFilter = T.LinearFilter;
    this.combed = new T.WebGLRenderTarget(...COMBED, {
      depthBuffer: false,
      generateMipmaps: true,
      minFilter: T.LinearMipmapLinearFilter,
    });
    this.combed.texture.wrapS = T.RepeatWrapping;
    this.combLook = {
      way: { value: way },
      noise: { value: noise },
      reach: { value: 20 },
      curl: { value: 0 },
    };
    this.combScene = new T.Scene();
    const quad = new T.Mesh(
      new T.PlaneGeometry(2, 2),
      new T.ShaderMaterial({
        uniforms: this.combLook,
        depthTest: false,
        depthWrite: false,
        blending: T.NoBlending,
        vertexShader: 'varying vec2 v; void main() { v = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }',
        fragmentShader: `varying vec2 v; uniform sampler2D way, noise; uniform float reach, curl;
        // Roughly where a place on the map is on a head, in mm, so that the dots are the same size everywhere.
        vec3 where(vec2 u) { float t = u.x * 6.28319, j = u.y * ${RW}.0 - 0.5, p = max(0.0, j - ${LOW}.0) / ${RW - 1 - LOW}.0 * 1.5708; return vec3(100.0 * sin(t) * cos(p), j < ${LOW}.0 ? -${H}.0 * (1.0 - j / ${LOW}.0) : 100.0 * sin(p), -100.0 * cos(t) * cos(p)); }
        vec4 grain(vec2 u, float f) { vec3 p = where(u), n = abs(normalize(vec3(p.x, max(p.y, 0.0) * 1.2, p.z))); vec2 q = n.y > max(n.x, n.z) ? p.xz : n.x > n.z ? p.zy : p.xy; return texture2D(noise, q * f + n.yz * 0.37); }
        void main() { vec4 sum = vec4(0.0); float all = 0.0; const float STEPS = 14.0; float bend = curl * 2.6 * (grain(v, 0.011).r + grain(v, 0.027).g - 1.0), phase = grain(v, 0.02).b * 40.0;
          for (float side = -1.0; side < 2.0; side += 2.0) { vec2 p = v; for (float k = 0.0; k < STEPS; k++) {
            vec4 f = texture2D(way, p); vec2 d = f.xy * 2.0 - 1.0; float m = f.z * f.z * 0.05, l = length(d); if (l > 0.05) { d /= l;
              float turn = bend + curl * 1.2 * sin(k * 0.9 + phase); d = vec2(d.x * cos(turn) - d.y * sin(turn) * 1.4, d.x * sin(turn) / 1.4 + d.y * cos(turn));
              p += side * d * m * reach / (2.0 * STEPS); }
            float w = 1.0 - k / STEPS; sum += w * (grain(p, 0.006) * 0.65 + grain(p, 0.0022) * 0.35); all += w; } }
          gl_FragColor = clamp(0.5 + (sum / all - 0.5) * 3.4, 0.0, 1.0); }`,
      }),
    );
    quad.frustumCulled = false;
    this.combScene.add(quad);
    this.hairLook = {
      map: { value: null },
      combed: { value: this.combed.texture },
      photo: this.look.photo,
      clay: this.look.clay,
      skin: this.shared.skin,
      show: { value: 0 },
      tone: { value: new T.Vector3(0.05, 0.035, 0.025) },
      fine: { value: 1 },
      gain: { value: new T.Vector3(1, 1, 1) },
      rough: { value: 1 },
      soft: { value: 1.5 },
    };
    const common = `uniform sampler2D map; uniform vec3 clay, skin, tone, gain; uniform float photo, show, rough, soft;
      vec4 look(vec2 uv, float lod) { vec4 t = textureLod(map, uv, lod); for (int i = 2; i < 9; i++) t += textureLod(map, uv, float(i)) * 0.04 * max(0.0, 1.0 - t.a * 12.0); return vec4((t.rgb + tone * 2e-4) / (t.a + 2e-4), t.a); }
      // Hair shines in a band across the strands. One band is white, the other takes the hair's colour.
      vec3 shine(vec3 base, vec3 F, vec3 N, vec3 V, float open) { vec3 L = normalize(vec3(-0.5, 0.55, 0.9)), H = normalize(L + V); float a = dot(normalize(F + N * 0.12), H), b = dot(normalize(F - N * 0.16), H), on = smoothstep(-0.3, 0.4, dot(N, L)) * open;
        float fl = dot(F, L), body = sqrt(max(0.0, 1.0 - fl * fl)) * mix(0.35, 1.0, clamp(dot(N, L) * 0.6 + 0.4, 0.0, 1.0));
        vec3 sky = mix(vec3(0.38, 0.37, 0.37), vec3(0.72, 0.75, 0.8), N.y * 0.5 + 0.5);
        float lum = dot(base, vec3(0.33)) + 0.004; vec3 lit = (base + 0.004) * (0.55 + sky * 0.25 * open + body * 0.3 * open) + on * (pow(max(0.0, 1.0 - a * a), 34.0) * (0.02 + 0.1 * lum) * mix(vec3(1.0), (base + 0.004) / lum, 0.6) + pow(max(0.0, 1.0 - b * b), 18.0) * 0.45 * base);
        return mix(lit, lit * gain, photo); }`;
    this.hairMesh = new T.Group();
    this.hairLayers = [];
    for (let k = 0; k < LAYERS; k++) {
      const m = new T.Mesh(
        g,
        new T.ShaderMaterial({
          uniforms: { ...this.hairLook, up: { value: k / (LAYERS - 1) }, nth: { value: k } },
          side: T.DoubleSide,
          alphaToCoverage: true,
          blending: T.CustomBlending,
          blendSrc: T.OneFactor,
          blendDst: T.ZeroFactor,
          blendSrcAlpha: T.OneFactor,
          blendDstAlpha: T.OneFactor, // a strand that half covers a pixel mustn't make the picture see-through there

          vertexShader: `attribute vec2 atlas; attribute vec3 flow, inner, show; uniform float up; varying vec2 vAt; varying vec3 vShow; varying vec3 vN, vF, vP;
          void main() { vAt = atlas; vShow = show; vN = normalMatrix * normal; vF = normalMatrix * flow; vec4 p = modelViewMatrix * vec4(mix(inner, position, up), 1.0); vP = p.xyz; gl_Position = projectionMatrix * p; }`,
          fragmentShader: `varying vec2 vAt; varying vec3 vShow, vN, vF, vP; uniform float up, nth, fine; uniform sampler2D combed; ${common}
          void main() { vec4 t = look(vAt, 0.5); vec3 N = normalize(vN), V = normalize(-vP); if (!gl_FrontFacing) N = -N;
            // At the hairline, go by whether the picture there looks more like hair or more like skin.
            float a = vShow.x, thin = 1.0; if (t.a > 0.02) { vec3 h = log(tone + 0.02), c = log(t.rgb + 0.02), k = log(skin + 0.02); float dh = distance(c, h), dk = distance(c, k), like = dk / (dh + dk + 0.01); a += 0.55 * (like - 0.5) * (1.0 - smoothstep(0.8, 1.0, vShow.x)) * smoothstep(0.02, 0.2, vShow.x);
              // Where the picture is between hair and skin, as at faded sides, the hair is thin and the scalp shows through.
              thin = mix(1.0, mix(0.3, 1.0, smoothstep(0.22, 0.5, like)), smoothstep(0.1, 0.4, t.a)); }
            // Hair thins out towards its edge over a centimetre or so, and there's no line where it stops.
            float g = smoothstep(0.05, 0.42, a) * mix(0.12, 1.0, smoothstep(0.2 + 0.15 * soft, 0.45 + 0.3 * soft, vShow.z)) * thin;
            // Each layer shows the strands that reach it: all of them at the bottom, few at the top, and fewer where the hair thins out.
            float x = nth * 0.37, i = floor(x); vec4 c4 = texture2D(combed, vAt + vec2(0.31, 0.17) * floor(nth / 11.0)), pick = vec4(equal(vec4(mod(i, 4.0)), vec4(0.0, 1.0, 2.0, 3.0))), next = vec4(equal(vec4(mod(i + 1.0, 4.0)), vec4(0.0, 1.0, 2.0, 3.0)));
            float s = mix(dot(c4, pick), dot(c4, next), x - i), need = nth < 0.5 ? -1.0 : mix(-0.25, 0.62, up * up) + (1.0 - g) * 0.8 + (1.0 - smoothstep(0.5, 0.85, vShow.y)) * 0.12 * up, edge = nth < 0.5 ? 0.3 * soft : max(fwidth(s) * 1.2, 0.05);
            // The bottom layer is solid, and near the hair's edge it is the picture itself, where sparse hair and skin are already mixed.
            float on = nth < 0.5 ? smoothstep(0.03, 0.3, a) : smoothstep(need - edge, need + edge, s) * step(0.02, g); on *= show; if (on < 0.02) discard;
            vec3 base = mix(clay * 0.7, t.rgb, photo) * (1.0 + 0.2 * rough * (s - 0.5)) * mix(1.0 - 0.2 * rough * g, 1.0, up * up * (3.0 - 2.0 * up)); if (nth < 0.5) base = mix(skin * photo + clay * 0.7 * (1.0 - photo), base, smoothstep(0.08, 0.5, g));
            vec3 F = normalize(normalize(vF) + N * (0.15 * rough * (s - 0.5) + 0.1));
            gl_FragColor = vec4(pow(clamp(shine(base, F, N, V, mix(1.0 - 0.3 * rough * g, 1.0, up)), 0.0, 1.0), vec3(1.0 / 2.2)), on); }`,
        }),
      );
      m.frustumCulled = false;
      m.renderOrder = 0.5 + k * 0.01;
      this.hairLayers.push(m);
      this.hairMesh.add(m);
    }
    // Strands are ribbons that always face the camera.
    const s = (this.strandGeometry = new T.BufferGeometry()),
      per = STEPS + 1,
      v = STRANDS * per * 2,
      put = (k, d) => {
        const b = new T.BufferAttribute(new Float32Array(v * d), d);
        if (k !== 'extra') b.setUsage(T.DynamicDrawUsage);
        s.setAttribute(k, b);
        return b.array;
      };
    put('position', 3);
    put('along', 3);
    put('side', 1);
    put('at', 2);
    put('normal', 3);
    const extra = put('extra', 2),
      ids = new Uint32Array(STRANDS * STEPS * 6);
    let w = 0;
    for (let i = 0; i < STRANDS; i++) {
      const tint = (i * 0.618034) % 1;
      for (let k = 0; k < per; k++) {
        const o = (i * per + k) * 2;
        extra.set([tint, k / STEPS, tint, k / STEPS], o * 2);
        if (k < STEPS) {
          ids.set([o, o + 1, o + 2, o + 1, o + 3, o + 2], w);
          w += 6;
        }
      }
    }
    s.setIndex(new T.BufferAttribute(ids, 1));
    const strands = new T.Mesh(
      s,
      new T.ShaderMaterial({
        uniforms: this.hairLook,
        side: T.DoubleSide,
        vertexShader: `attribute vec3 along; attribute float side; attribute vec2 at, extra; varying vec3 vC, vN, vF, vP; ${common}
        void main() { vec4 p = modelViewMatrix * vec4(position, 1.0); vF = normalize(normalMatrix * along + vec3(1e-5)); vN = normalize(normalMatrix * normal); vec3 V = normalize(-p.xyz); p.xyz += normalize(cross(vF, V) + vec3(1e-5)) * side * show; vP = p.xyz;
          vec4 t = look(at, 1.0); float d = extra.x; vC = mix(clay * 0.7, t.rgb, photo) * (1.0 + rough * 0.26 * (d * d - 0.35)) * mix(0.9, 1.04, extra.y); gl_Position = projectionMatrix * p; }`,
        fragmentShader: `varying vec3 vC, vN, vF, vP; ${common} void main() { gl_FragColor = vec4(pow(clamp(shine(vC, normalize(vF), normalize(vN), normalize(-vP), 1.0), 0.0, 1.0), vec3(1.0 / 2.2)), 1.0); }`,
      }),
    );
    strands.frustumCulled = false;
    strands.renderOrder = 0.7;
    this.hairMesh.add(strands);
    this.hairMesh.visible = false;
    this.body.add(this.hairMesh);
  }
  showHair(amount) {
    if (this.hairLook) this.hairLook.show.value = amount;
    this.hairy = amount > 0.02;
  }
  /** Copy the hair's surface in, and comb the strands along it again every so often. */
  setHair(hair, count) {
    this.top = Math.max(this.top || 0, hair.top + (hair.top - (this.top || hair.top)) * 0.1);
    this.hairLook.tone.value.set(...hair.tone);
    const g = this.hairGeometry.attributes,
      { pos, under, nor, flow, line: show, sure } = hair,
      across = TH + 1;
    for (let j = 0; j < RW; j++)
      for (let i = 0; i < across; i++) {
        const o = j * TH + (i % TH),
          q = j * across + i;
        for (let k = 0; k < 3; k++) {
          g.position.array[q * 3 + k] = pos[o * 3 + k];
          g.inner.array[q * 3 + k] = under[o * 3 + k];
          g.normal.array[q * 3 + k] = nor[o * 3 + k];
          g.flow.array[q * 3 + k] = flow[o * 3 + k];
        }
        g.show.array[q * 3] = show[o] * smoothstep(0, 8, j);
        g.show.array[q * 3 + 1] = sure[o];
        g.show.array[q * 3 + 2] = hair.taper[o];
      }
    for (const k of ['position', 'inner', 'normal', 'flow', 'show']) g[k].needsUpdate = true;
    if (
      (this.combAge = (this.combAge || 0) + 1) % 30 === 1 ||
      Math.abs(hair.long - this.combLook.reach.value) > 0.2 * hair.long
    ) {
      this.hairWay.image.data.set(hair.way);
      this.hairWay.needsUpdate = true;
      this.combLook.reach.value = hair.long;
      this.combLook.curl.value = hair.curl;
      const { gl } = this,
        was = gl.getRenderTarget();
      gl.setRenderTarget(this.combed);
      gl.render(this.combScene, this.camera);
      gl.setRenderTarget(was);
    }
    if (!count) return;
    const [a, b] = hair.grow(count),
      s = this.strandGeometry.attributes,
      per = STEPS + 1,
      { strand, width } = hair,
      q = [0, 0, 0];
    for (let n = a; n < b; n++)
      for (let k = 0; k < per; k++) {
        const i = n * per + k,
          o = i * 3,
          p = (n * per + Math.max(0, k - 1)) * 3,
          m = (n * per + Math.min(STEPS, k + 1)) * 3,
          w = i * 2;
        hair.place(strand[o], strand[o + 1], strand[o + 2], q);
        const c = Math.min(RW - 1, Math.round(q[1])) * TH + (Math.round(q[0]) % TH);
        for (const e of [0, 1]) {
          const h = w + e;
          for (let d = 0; d < 3; d++) {
            s.position.array[h * 3 + d] = strand[o + d];
            s.along.array[h * 3 + d] = strand[m + d] - strand[p + d];
            s.normal.array[h * 3 + d] = nor[c * 3 + d];
          }
          s.side.array[h] = (e ? 1 : -1) * width[i];
          s.at.array[h * 2] = q[0] / TH;
          s.at.array[h * 2 + 1] = (Math.min(RW - 1, q[1]) + 0.5) / RW;
        }
      }
    for (const [k, d] of [
      ['position', 3],
      ['along', 3],
      ['normal', 3],
      ['side', 1],
      ['at', 2],
    ]) {
      s[k].clearUpdateRanges();
      s[k].addUpdateRange(a * per * 2 * d, (b - a) * per * 2 * d);
      s[k].needsUpdate = true;
    }
  }

  /**
   * Analysis by synthesis for the hair's look. Draw the hair from where the camera is, compare that with the frame where both show hair,
   * and move three numbers towards agreement: its colour, how much the strands stand out, and how soft its edge is.
   */
  matchHair(pose, size, f) {
    const M = 160,
      { gl, hairLook: u } = this;
    if (!this.hairy || !this.video) return null;
    this.matched = [{ R: [...pose.R], s: pose.s, t: [...pose.t] }, size, f];
    if (!this.seen) {
      this.seen = new T.WebGLRenderTarget(M, M, { samples: 4 });
      this.seenFlat = new T.WebGLRenderTarget(M, M, { depthBuffer: false });
      this.frameSmall = new T.WebGLRenderTarget(M, M, { depthBuffer: false });
      this.eye = new T.PerspectiveCamera();
      const quad = (uniforms, fragmentShader) => {
        const s = new T.Scene(),
          m = new T.Mesh(
            new T.PlaneGeometry(2, 2),
            new T.ShaderMaterial({
              uniforms,
              depthTest: false,
              depthWrite: false,
              blending: T.NoBlending,
              vertexShader:
                'varying vec2 v; void main() { v = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }',
              fragmentShader,
            }),
          );
        m.frustumCulled = false;
        s.add(m);
        return s;
      };
      this.frameScene = quad(
        this.shared,
        `${FRAME} varying vec2 v; void main() { vec3 c = vec3(0.0); for (int i = 0; i < 4; i++) c += texture2D(video, v + (vec2(float(i / 2), float(i - i / 2 * 2)) - 0.5) * ${(0.5 / M).toFixed(5)}).rgb;
        // The frame as the hair's texture keeps it: with the room's light taken out.
        c = linear(c * 0.25) * skin / max((light * vec4(1.0, 0.0, 0.0, 0.75)).rgb, skin * 0.22); gl_FragColor = vec4(pow(min(c, 1.0), vec3(1.0 / 2.2)), kind(v).g); }`,
      );
      this.flatScene = quad(
        { map: { value: this.seen.texture } },
        'varying vec2 v; uniform sampler2D map; void main() { gl_FragColor = texture2D(map, v); }',
      );
      this.pixels = [new Uint8Array(M * M * 4), new Uint8Array(M * M * 4)];
      this.match = { gain: [1, 1, 1], rough: 1, n: 0 };
    }
    // The same camera as the one that took the frame.
    const e = this.eye,
      far = f / pose.s,
      [W, H] = size;
    e.position.set(-pose.t[0] / pose.s, -pose.t[1] / pose.s, far);
    e.quaternion.identity();
    e.updateMatrixWorld(true);
    const a = Math.max(20, far - 400),
      b = far + 400;
    e.projectionMatrix.set(
      ((2 * f) / pose.s / W) * pose.s,
      0,
      0,
      0,
      0,
      (2 * f) / H,
      0,
      0,
      0,
      0,
      -(b + a) / (b - a),
      (-2 * a * b) / (b - a),
      0,
      0,
      -1,
      0,
    );
    e.projectionMatrixInverse.copy(e.projectionMatrix).invert();
    const was = this.body.position.clone(),
      others = this.body.children.filter((m) => m !== this.hairMesh),
      shown = others.map((m) => m.visible),
      show = u.show.value,
      photo = u.photo.value,
      quat = this.head.quaternion.clone();
    this.body.position.set(0, 0, 0);
    this.turn(this.head, pose.R);
    others.forEach((m) => {
      m.visible = false;
    });
    this.hairMesh.visible = true;
    u.show.value = 1;
    u.photo.value = 1;
    u.map.value = this.locks[0].texture;
    gl.setClearColor(0, 0);
    gl.setRenderTarget(this.seen);
    gl.clear();
    gl.render(this.scene, e);
    pass(gl, this.seenFlat, this.flatScene, this.camera);
    pass(gl, this.frameSmall, this.frameScene, this.camera);
    this.body.position.copy(was);
    this.head.quaternion.copy(quat);
    others.forEach((m, i) => {
      m.visible = shown[i];
    });
    u.show.value = show;
    u.photo.value = photo;
    const [drawn, frame] = this.pixels;
    gl.readRenderTargetPixels(this.seenFlat, 0, 0, M, M, drawn);
    gl.readRenderTargetPixels(this.frameSmall, 0, 0, M, M, frame);
    // Compare where both are surely hair: the mean colour, and how much each pixel differs from its neighbours.
    const lin = (v) => (v / 255) ** 2.2,
      both = (i) => frame[i * 4 + 3] > 215 && drawn[i * 4 + 3] > 215,
      sum = [
        [0, 0, 0],
        [0, 0, 0],
      ],
      grain = [0, 0],
      edge = [0, 0],
      area = [0, 0];
    let n = 0,
      g = 0;
    for (let y = 1; y < M - 1; y++)
      for (let x = 1; x < M - 1; x++) {
        const i = y * M + x,
          p = frame[i * 4 + 3] / 255,
          q = drawn[i * 4 + 3] / 255;
        edge[0] += p * (1 - p);
        area[0] += p;
        edge[1] += q * (1 - q);
        area[1] += q;
        if (!both(i)) continue;
        n++;
        for (let h = 0; h < 3; h++) {
          sum[0][h] += lin(frame[i * 4 + h]);
          sum[1][h] += lin(drawn[i * 4 + h]);
        }
        if (both(i - 1) && both(i + 1) && both(i - M) && both(i + M)) {
          g++;
          [frame, drawn].forEach((d, k) => {
            const l = (j) => d[j * 4] + d[j * 4 + 1] + d[j * 4 + 2] + 12,
              v = l(i) / (0.25 * (l(i - 1) + l(i + 1) + l(i - M) + l(i + M))) - 1;
            grain[k] += v * v;
          });
        }
      }
    const m = this.match;
    m.seen = n;
    if (n < 40 || area[1] < 100) return m;
    const step = 0.5,
      to = (v, r, lo, hi) => Math.min(hi, Math.max(lo, v * Math.min(2, Math.max(0.5, r)) ** step));
    m.frame = sum[0].map((v) => v / n);
    m.drawn = sum[1].map((v) => v / n);
    m.grain = grain.map((v) => Math.sqrt(v / Math.max(1, g)));
    m.edge = edge.map((v, k) => v / area[k]);
    m.gain = m.gain.map((v, h) => to(v, (m.frame[h] + 0.002) / (m.drawn[h] + 0.002), 0.4, 4));
    if (g > 15) m.rough = to(m.rough, (m.grain[0] + 0.01) / (m.grain[1] + 0.01), 0.25, 1.6);
    m.n++;
    u.gain.value.set(...m.gain);
    u.rough.value = m.rough;
    return m;
  }

  makePainters() {
    const u = this.shared,
      plain = { depthTest: false, depthWrite: false, blending: T.NoBlending, side: T.DoubleSide };
    const scene = (geometry, material, before) => {
      const s = new T.Scene(),
        m = new T.Mesh(geometry, material);
      m.frustumCulled = false;
      if (before) s.add(before);
      s.add(m);
      return s;
    };
    const copy = (src) => {
      const m = new T.Mesh(
        new T.PlaneGeometry(2, 2),
        new T.ShaderMaterial({
          ...plain,
          uniforms: { old: src },
          vertexShader: 'varying vec2 v; void main() { v = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }',
          fragmentShader:
            'varying vec2 v; uniform sampler2D old; void main() { gl_FragColor = textureLod(old, v, 0.0); }',
        }),
      );
      m.frustumCulled = false;
      m.renderOrder = -1;
      return m;
    };
    this.depthScene = scene(
      this.geometry,
      new T.ShaderMaterial({
        uniforms: u,
        side: T.DoubleSide,
        vertexShader: `${CAMERA} attribute float part; varying float z; varying float vPart; void main() { vec3 c = turned(position); z = c.z; vPart = part; gl_Position = vec4(project(c) / size * 2.0, -c.z / 300.0, 1.0); }`,
        fragmentShader:
          'varying float z, vPart; void main() { if (vPart > 1.5) discard; gl_FragColor = vec4(z, 0.0, 0.0, 1.0); }',
      }),
    );
    this.old = { value: null };
    const paint = { ...u, old: this.old };
    this.bakeScene = scene(
      this.geometry,
      new T.ShaderMaterial({
        ...plain,
        uniforms: paint,
        vertexShader: `${ATLAS} ${CAMERA} uniform vec3 eyeL, eyeR; varying vec2 vImg, vAt, vFlat, vZone; varying float vFace, vPart, vInner, vZ, vLow; varying vec3 vN;
        void main() { vec3 c = turned(position); vec2 px = project(c); vAt = atlas; vPart = part; vInner = inner; vZ = c.z; vFlat = px / size + 0.5; vImg = (px + shift) / size + 0.5;
          vN = normalize(turned(normal)); vFace = dot(vN, normalize(vec3(-px / focal, 1.0)));
          vZone = vec2(distance(position.xy, eyeL.xy), distance(position.xy, eyeR.xy)); vLow = position.y;
          gl_Position = vec4(atlas * 2.0 - 1.0, 0.0, 1.0); }`,
        fragmentShader: `${FRAME} varying vec2 vImg, vAt, vFlat, vZone; varying float vFace, vPart, vInner, vZ, vLow; varying vec3 vN; uniform sampler2D old; uniform float rate, hold, lips, lenses; uniform vec2 lids;
        void main() { if ((vPart > 1.5 && vPart < 2.5) || !(vFace > 0.1) || vImg != clamp(vImg, 0.002, 0.998)) discard;
          vec4 o = textureLod(old, vAt, 0.0);
          bool eye = vPart > 2.5;
          vec4 k = kind(vImg); float w = rate * pow(vFace, 3.0);
          // Leave out glasses, whatever covers the face, and anything the nose hides from the camera.
          w *= (1.0 - smoothstep(0.08, 0.3, k.r)) * smoothstep(0.55, 0.9, k.b);
          if (!eye && vZ < texture2D(depth, vFlat).r - 3.5) discard;
          float a = 1.0 - smoothstep(15.0, 24.0, vZone.x), b = 1.0 - smoothstep(15.0, 24.0, vZone.y);
          w *= mix(1.0, eye ? lids.x : max(lids.x, 0.04), a) * mix(1.0, eye ? lids.y : max(lids.y, 0.04), b) * mix(1.0, lips, smoothstep(-22.0, -32.0, vLow) * (1.0 - smoothstep(-80.0, -92.0, vLow)) * (1.0 - smoothstep(0.7, 1.0, vInner)));
          w *= 1.0 - smoothstep(-118.0, -150.0, vLow);                                        // the neck doesn't turn with the head
          vec3 c = linear(texture2D(video, vImg).rgb); c = eye ? c * skin / max((light * vec4(1.0, 0.0, 0.0, 1.0)).rgb, skin * 0.22) : evenly(c, vN);
          // Eyes hold less, because they blur if many glances are averaged.
          // Reflections in lenses move as the head turns, and only ever add light, so go by the darker view.
          if (lenses > 0.5 && o.a > 0.02) { float d = dot(c - o.rgb / o.a, vec3(0.33)) / max(dot(skin, vec3(0.33)), 0.05), z = max(a, b) * step(0.3, k.b); w *= mix(1.0, exp(-7.0 * max(d - 0.1, 0.0)), z); o *= 1.0 - z * rate * 0.5 * smoothstep(0.15, 0.5, -d); }
          float keep = min(1.0, hold * (eye ? 0.12 : 1.0) / max(o.a + w, 1e-5)); gl_FragColor = (o + vec4(min(c, 1.5), 1.0) * w) * keep; }`,
      }),
      copy(this.old),
    );
    this.oldGlass = { value: null };
    this.glassScene = scene(
      this.glassGeometry,
      new T.ShaderMaterial({
        ...plain,
        uniforms: { ...u, old: this.oldGlass },
        vertexShader: `attribute vec2 atlas; ${CAMERA} varying vec2 vImg, vAt; varying float vFace, vZ;
        void main() { vec3 c = turned(position); vec2 px = project(c); vAt = atlas; vImg = px / size + 0.5; vZ = c.z; vFace = abs(dot(normalize(turned(normal)), normalize(vec3(-px / focal, 1.0)))); gl_Position = vec4(atlas * 2.0 - 1.0, 0.0, 1.0); }`,
        fragmentShader: `${FRAME} varying vec2 vImg, vAt; varying float vFace, vZ; uniform sampler2D old; uniform float rate;
        void main() { vec4 o = textureLod(old, vAt, 0.0); gl_FragColor = o; if (vImg != clamp(vImg, 0.002, 0.998) || vZ < texture2D(depth, vImg).r - 2.0) return;
          float m = smoothstep(0.2, 0.6, kind(vImg).r), w = clamp(rate * 0.35 * pow(vFace, 5.0), 0.0, 1.0);
          vec3 c = linear(texture2D(video, vImg).rgb) * skin / max((light * vec4(1.0, 0.0, 0.0, 1.0)).rgb, skin * 0.22);
          gl_FragColor = mix(o, vec4(min(c, 1.5) * m, m), w); }`,
      }),
      copy(this.oldGlass),
    );
    this.oldLocks = { value: null };
    this.hairRate = { value: 1 };
    this.locksScene = scene(
      this.hairGeometry,
      new T.ShaderMaterial({
        ...plain,
        uniforms: { ...u, old: this.oldLocks, rate: this.hairRate },
        vertexShader: `attribute vec2 atlas; ${CAMERA} varying vec2 vImg, vAt; varying float vFace, vZ;
        void main() { vec3 c = turned(position); vec2 px = project(c); vAt = atlas; vImg = px / size + 0.5; vZ = c.z; vFace = dot(normalize(turned(normal)), normalize(vec3(-px / focal, 1.0))); gl_Position = vec4(atlas * 2.0 - 1.0, 0.0, 1.0); }`,
        // Keep the best look at each place, because averaging views would blur the strands away.
        fragmentShader: `${FRAME} varying vec2 vImg, vAt; varying float vFace, vZ; uniform sampler2D old; uniform float rate;
        void main() { vec4 o = textureLod(old, vAt, 0.0); gl_FragColor = o; if (!(vFace > 0.1) || vImg != clamp(vImg, 0.003, 0.997) || vZ < texture2D(depth, vImg).r - 4.0) return;
          float w = smoothstep(0.6, 0.96, kind(vImg).g) * pow(vFace, 3.0) * rate; if (w < 0.01) return;
          vec3 c = linear(texture2D(video, vImg).rgb) * skin / max((light * vec4(1.0, 0.0, 0.0, 0.75)).rgb, skin * 0.22);
          float k = smoothstep(-0.12, 0.2, w - o.a * 0.97) * 0.7; gl_FragColor = vec4(mix(o.rgb / max(o.a, 1e-4), min(c, 1.5), o.a < 0.01 ? 1.0 : k), 1.0) * mix(o.a, max(w, o.a * 0.97), o.a < 0.01 ? 1.0 : k); }`,
      }),
      copy(this.oldLocks),
    );
  }

  /** The made-up person, as the made-up camera sees them. */
  makeTruth() {
    const g = (this.truthGeometry = new T.BufferGeometry());
    for (const k of ['position', 'normal'])
      g.setAttribute(k, new T.BufferAttribute(new Float32Array(this.pos.length), 3));
    const c = truthColours(this.model, this.ao, this.eyes);
    g.setAttribute('color', new T.BufferAttribute(c, 3));
    g.setIndex(this.geometry.index);
    const mesh = new T.Mesh(g, new T.MeshStandardMaterial({ vertexColors: true, roughness: 0.55 }));
    mesh.frustumCulled = false;
    this.truth = new T.Group();
    this.truth.add(mesh);
    this.truthScene = new T.Scene();
    const key = new T.DirectionalLight(0xfff4ea, 2.4);
    key.position.set(-250, 300, 500);
    this.truthScene.add(new T.HemisphereLight(0xffffff, 0x8b807a, 1.9), key, this.truth);
  }

  /* ---------- shape ---------- */
  /** Copy a shape into a geometry, with smooth normals across texture seams. */
  fill(verts, pos, nor, g) {
    const { rv, tri } = this.model,
      { normals } = this;
    normals.fill(0);
    for (let i = 0; i < tri.length; i += 3) {
      const a = rv[tri[i]] * 3,
        b = rv[tri[i + 1]] * 3,
        c = rv[tri[i + 2]] * 3;
      const x = verts[b] - verts[a],
        y = verts[b + 1] - verts[a + 1],
        z = verts[b + 2] - verts[a + 2];
      const u = verts[c] - verts[a],
        v = verts[c + 1] - verts[a + 1],
        w = verts[c + 2] - verts[a + 2];
      const nx = y * w - z * v,
        ny = z * u - x * w,
        nz = x * v - y * u;
      normals[a] += nx;
      normals[a + 1] += ny;
      normals[a + 2] += nz;
      normals[b] += nx;
      normals[b + 1] += ny;
      normals[b + 2] += nz;
      normals[c] += nx;
      normals[c + 1] += ny;
      normals[c + 2] += nz;
    }
    for (let i = 0; i < rv.length; i++) {
      const v = rv[i] * 3,
        x = normals[v],
        y = normals[v + 1],
        z = normals[v + 2],
        l = 1 / (Math.sqrt(x * x + y * y + z * z) || 1);
      pos[i * 3] = verts[v];
      pos[i * 3 + 1] = verts[v + 1];
      pos[i * 3 + 2] = verts[v + 2];
      nor[i * 3] = x * l;
      nor[i * 3 + 1] = y * l;
      nor[i * 3 + 2] = z * l;
    }
    g.attributes.position.needsUpdate = g.attributes.normal.needsUpdate = true;
  }
  setShape(verts) {
    this.fill(verts, this.pos, this.nor, this.geometry);
  }
  setTruth(verts) {
    const a = this.truthGeometry.attributes;
    this.fill(verts, a.position.array, a.normal.array, this.truthGeometry);
  }
  spreadTo(values, dims, name) {
    const { rv } = this.model,
      a = this.geometry.attributes[name];
    for (let i = 0; i < rv.length; i++)
      for (let k = 0; k < dims; k++) a.array[i * dims + k] = values[rv[i] * dims + k];
    a.needsUpdate = true;
  }

  /** What the heat maps show, at each vertex: difference from the average along the skin's normal, and error, in mm. */
  setHeat(apart, error) {
    const { rv } = this.model,
      a = this.geometry.attributes.heat;
    for (let i = 0; i < rv.length; i++) {
      a.array[i * 2] = apart[rv[i]] / MOST[0];
      a.array[i * 2 + 1] = error[rv[i]] / MOST[1];
    }
    a.needsUpdate = true;
  }

  /* ---------- painting ---------- */
  useVideo(source) {
    this.video?.dispose();
    this.video = source && new T.CanvasTexture(source);
    if (this.video) {
      this.video.generateMipmaps = false;
      this.video.minFilter = T.LinearFilter;
    }
    this.shared.video.value = this.video;
  }
  useMask(data, crop) {
    if (data) {
      this.mask.image.data.set(data);
      this.mask.needsUpdate = true;
      this.shared.crop.value.set(...crop);
    }
    this.shared.mask.value = data ? this.mask : this.blank;
  }

  /** Add the current frame to the texture. light: 3 rows of 4, how each colour changes with the way the skin faces. */
  bake(pose, size, f, { rate, hold, light, skin, lids, lips, glasses, hair }) {
    const u = this.shared,
      { gl, camera } = this;
    this.video.needsUpdate = true;
    this.look.begun.value = Math.min(1, this.look.begun.value + 0.3);
    u.R.value.set(...pose.R);
    u.pose.value.set(pose.s, ...pose.t);
    u.size.value.set(...size);
    u.focal.value = f;
    u.rate.value = rate;
    u.hold.value = hold * CAP;
    u.light.value.set(...light[0], ...light[1], ...light[2], 0, 0, 0, 1);
    u.skin.value.set(...skin);
    u.lids.value.set(...lids);
    u.lips.value = lips;
    u.lenses.value = glasses ? 1 : 0;
    gl.setClearColor(0, 0);
    gl.setRenderTarget(this.depth);
    gl.setClearColor(new T.Color(-999, 0, 0), 1);
    gl.clear();
    gl.setClearColor(0, 0);
    pass(gl, this.depth, this.depthScene, camera);
    this.old.value = this.atlas[0].texture;
    pass(gl, this.atlas[1], this.bakeScene, camera);
    this.atlas.reverse();
    if (glasses) {
      this.oldGlass.value = this.glass[0].texture;
      pass(gl, this.glass[1], this.glassScene, camera);
      this.glass.reverse();
    }
    if (hair) {
      this.hairRate.value = hair;
      this.oldLocks.value = this.locks[0].texture;
      pass(gl, this.locks[1], this.locksScene, camera);
      this.locks.reverse();
    }
  }

  /** Forget part of what was painted, when the shape under it has changed. */
  clear() {
    const { gl } = this;
    if (this.match) {
      this.match = { gain: [1, 1, 1], rough: 1, n: 0 };
      this.hairLook.gain.value.set(1, 1, 1);
      this.hairLook.rough.value = 1;
    }
    this.look.begun.value = 0;
    gl.setClearColor(0, 0);
    this.showHair(0);
    this.top = 0;
    for (const t of [...this.atlas, ...this.glass, ...this.locks]) {
      gl.setRenderTarget(t);
      gl.clear();
    }
    gl.setRenderTarget(null);
  }

  /* ---------- drawing ---------- */
  setStyle(style, ink, dark) {
    this.fresh = 0;
    this.look.photo.value = style === 'photo' ? 1 : 0;
    this.look.wire.value = style === 'mesh' ? 1 : 0;
    this.skinMesh.visible = style !== 'mesh';
    this.wireMesh.visible = style === 'mesh';
    this.look.line.value.set(ink).convertLinearToSRGB();
    this.look.dark.value = dark ? 1 : 0;
    this.style = style;
  }
  setGlasses(amount, move) {
    this.glassLook.show.value = amount;
    this.glasses = amount > 0.02;
    if (move) {
      this.glassGeometry.userData.y ||= Float32Array.from(this.glassGeometry.attributes.position.array);
      const a = this.glassGeometry.attributes.position,
        b = this.glassGeometry.userData.y;
      for (let i = 0; i < b.length; i++) a.array[i] = b[i] + move[i % 3];
      a.needsUpdate = true;
    }
  }

  resize() {
    const { clientWidth: w, clientHeight: h } = this.canvas;
    if (!w || !h) return;
    const d = this.gl.getPixelRatio();
    this.gl.setSize(w, h, false);
    const low = Math.round(h * (ROW + HEAT));
    Object.assign(this, { w, h, low });
    this.row?.dispose();
    this.row = new T.WebGLRenderTarget(Math.ceil((w / 4) * d) * 4, Math.ceil(low * d), { samples: 4 });
    this.fresh = 0;
    this.sheet.material.uniforms.map.value = this.row.texture;
  }
  /** Fit the head, and however much hair it has, into a space. */
  aim(w, h, close) {
    const c = this.camera,
      top = Math.max(150, this.top || 0),
      low = close ? -115 : -150,
      mid = (top + low) / 2 + 14,
      tall = (top - low) / 2 + 12,
      k = Math.max(tall, ((close ? 118 : 112) * h) / w);
    c.aspect = w / h;
    c.fov = 2 * Math.atan(k / 780) * 57.3;
    c.position.y = mid;
    c.updateProjectionMatrix();
  }

  turn(group, R, offset) {
    group.quaternion.setFromRotationMatrix(
      new T.Matrix4().set(R[0], R[1], R[2], 0, R[3], R[4], R[5], 0, R[6], R[7], R[8], 0, 0, 0, 0, 1),
    );
    if (offset)
      group.quaternion.premultiply(
        new T.Quaternion().setFromEuler(new T.Euler(offset[1], offset[0], 0, 'XYZ')),
      );
  }
  draw(R) {
    const { gl, w, h, low, row } = this,
      free = Math.round(w * (1 - (this.side || 0)));
    if (!w) return;
    this.turn(this.head, R, this.offset);
    this.look.atlasMap.value = this.atlas[0].texture;
    this.glassLook.map.value = this.glass[0].texture;
    this.hairLook.map.value = this.locks[0].texture;
    this.hairMesh.visible = !!this.hairy && this.style !== 'mesh';
    this.glassMesh.visible = !!this.glasses && this.style === 'photo';
    gl.setClearColor(0, 0);
    gl.clear();
    this.aim(free, h - low);
    gl.setViewport(0, low, free, h - low);
    gl.render(this.scene, this.camera);
    // The rows of small views. Draw one a frame, and keep the others.
    const wide = row.width / 4,
      d = row.height / low,
      gap = LABEL * d,
      heatTall = Math.round((row.height * HEAT) / (ROW + HEAT)),
      solids = this.body.children.filter((m) => m !== this.heatMesh),
      was = solids.map((m) => m.visible);
    for (let k = 0; k < (this.fresh ? 1 : 8); k++) {
      const i = this.fresh ? this.fresh % 8 : k,
        heat = i > 3,
        y = heat ? 0 : heatTall,
        tall = heat ? heatTall : row.height - heatTall,
        [angle, which] = heat ? MAPS[i - 4] : [SIDES[i]];
      row.viewport.set((i % 4) * wide, y, wide, tall);
      row.scissor.copy(row.viewport);
      row.scissorTest = true;
      gl.setRenderTarget(row);
      gl.clear();
      const room = tall - gap - (heat ? HEAD * d : 0);
      row.viewport.set((i % 4) * wide, y + gap, wide, room);
      gl.setRenderTarget(row);
      if (heat) {
        solids.forEach((m) => {
          m.visible = false;
        });
        this.heatMesh.visible = true;
        this.which.value = which;
      }
      this.turn(this.head, turned(angle));
      this.aim(wide, room, true);
      gl.render(this.scene, this.camera);
      if (heat) {
        solids.forEach((m, j) => {
          m.visible = was[j];
        });
        this.heatMesh.visible = false;
      }
    }
    this.fresh++;
    gl.setRenderTarget(null);
    gl.setViewport(0, 0, w, low);
    gl.render(this.sheetScene, this.camera);
    gl.setViewport(0, 0, w, h);
  }

  /** Draw the true head as a given camera would see it. Returns the area used, in canvas pixels. */
  drawTruth(R, W, H, f, distance) {
    const { gl } = this,
      cam = (this.eye ||= new T.PerspectiveCamera()),
      { width, height } = this.canvas,
      k = Math.min(width / W, height / H),
      d = gl.getPixelRatio();
    cam.fov = 2 * Math.atan(H / 2 / f) * 57.29578;
    cam.aspect = W / H;
    cam.near = 100;
    cam.far = 3000;
    cam.position.z = distance;
    cam.updateProjectionMatrix();
    this.turn(this.truth, R);
    gl.outputColorSpace = T.SRGBColorSpace;
    gl.setViewport(0, 0, (W * k) / d, (H * k) / d);
    gl.setClearColor(0, 0);
    gl.clear();
    gl.render(this.truthScene, cam);
    gl.setViewport(0, 0, width / d, height / d);
    gl.outputColorSpace = T.LinearSRGBColorSpace;
    return [0, height - H * k, W * k, H * k];
  }
}
