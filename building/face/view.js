// Draws the fitted head, and builds its texture from the camera image.
import * as T from './lib/three.module.min.js';

const ATLAS = `
  attribute vec2 atlas; attribute float part;
  uniform mat3 R; uniform vec3 pose; uniform vec2 size; uniform float focal;`;
// pose = (scale in px per mm, tx, ty). Each model point is projected back into the camera image.
const PROJECT = `
  vec3 c = R * position; float k = 1.0 - c.z * pose.x / focal;
  vec2 px = (c.xy * pose.x + pose.yz) / k;
  vec2 img = px / size + 0.5;`;

export class View {
  constructor(canvas, model) {
    this.canvas = canvas; this.model = model;
    const gl = this.gl = new T.WebGLRenderer({ canvas, antialias: true, alpha: true });
    gl.setPixelRatio(Math.min(devicePixelRatio, 2)); gl.autoClear = false;
    this.camera = new T.PerspectiveCamera(24, 1, 100, 3000); this.camera.position.set(0, 0, 780);
    this.scene = new T.Scene();
    this.scene.add(new T.HemisphereLight(0xffffff, 0x6b6460, 1.5));
    const key = new T.DirectionalLight(0xffffff, 2.1); key.position.set(-250, 300, 500);
    const rim = new T.DirectionalLight(0xffffff, 0.7); rim.position.set(400, 50, -100);
    this.scene.add(key, rim);

    this.atlas = new T.WebGLRenderTarget(2048, 1024, { depthBuffer: false, type: T.HalfFloatType, generateMipmaps: true, minFilter: T.LinearMipmapLinearFilter });
    this.skin = new T.Color(0.62, 0.47, 0.4);
    this.head = this.makeHead(true); this.truth = this.makeHead(false);
    this.truth.group.visible = false;
    this.scene.add(this.head.group, this.truth.group);

    this.bakeMaterial = new T.ShaderMaterial({
      uniforms: { R: { value: new T.Matrix3() }, pose: { value: new T.Vector3() }, size: { value: new T.Vector2() }, focal: { value: 1 }, video: { value: null }, rate: { value: 0.2 }, skin: { value: new T.Vector3(0.7, 0.55, 0.5) } },
      vertexShader: `${ATLAS} attribute float inner; varying vec2 vImg; varying float vFace, vPart, vInner;
        void main() { ${PROJECT} vImg = img; vPart = part; vInner = inner;
          vec3 n = normalize(R * normal), eye = normalize(vec3(-px / focal, 1.0));
          vFace = dot(n, eye);
          gl_Position = vec4(atlas * 2.0 - 1.0, 0.0, 1.0); }`,
      fragmentShader: `varying vec2 vImg; varying float vFace, vPart, vInner; uniform sampler2D video; uniform float rate; uniform vec3 skin;
        void main() { if (vPart > 0.5 || vInner > 1.35 || !(vFace > 0.3) || vImg != clamp(vImg, 0.0, 1.0)) discard;
          vec3 c = texture2D(video, vImg).rgb, d = (c - skin) / (skin + 0.15);
          // Away from the middle of the face, only accept colours that look like skin, not hair or wall.
          float w = rate * pow(vFace, 6.0) * mix(exp(-22.0 * dot(d, d)), 1.0, 1.0 - smoothstep(0.7, 0.9, vInner));
          gl_FragColor = vec4(c * w, w); }`,
      side: T.DoubleSide, depthTest: false, depthWrite: false, transparent: true, blending: T.CustomBlending,
      blendSrc: T.OneFactor, blendDst: T.OneFactor,   // a running weighted sum; alpha holds the total weight
    });
    this.bakeScene = new T.Scene();
    const m = new T.Mesh(this.head.mesh.geometry, this.bakeMaterial); m.frustumCulled = false; this.bakeScene.add(m);
    this.offset = [0, 0]; this.clear(); this.resize();
  }

  makeHead(textured) {
    const M = this.model, n = M.rv.length, g = new T.BufferGeometry();
    const pos = new Float32Array(n * 3), nor = new Float32Array(n * 3), col = new Float32Array(n * 3), atlas = new Float32Array(n * 2), part = new Float32Array(n), inner = new Float32Array(n);
    const flat = { M_GumsTongue: [0.42, 0.15, 0.14], M_Teeth: [0.72, 0.69, 0.62] };
    // The eyeballs are plain spheres, so paint the iris and pupil around each one's forward axis.
    const ball = {};
    for (let i = 0; i < n; i++) { const k = M.materials[M.mat[i]]; if (k.startsWith('M_Sclera')) { const b = ball[k] ||= { c: [0, 0, 0], n: 0 }; for (let a = 0; a < 3; a++) b.c[a] += M.mean[M.rv[i] * 3 + a]; b.n++; } }
    for (const b of Object.values(ball)) b.c = b.c.map((v) => v / b.n);
    for (let i = 0; i < n; i++) {
      const name = M.materials[M.mat[i]]; part[i] = Math.min(M.mat[i], 2);
      atlas[i * 2] = (M.uv[i * 2] / 65535 + Math.min(M.mat[i], 1)) / 2; atlas[i * 2 + 1] = M.uv[i * 2 + 1] / 65535;
      const x = M.mean[M.rv[i] * 3], y = M.mean[M.rv[i] * 3 + 1], far = Math.hypot(x / 60, (y + 12) / 76);
      inner[i] = M.mat[i] ? 3 : far;                 // 0 at the middle of the face, 1 at its outline
      let c = flat[name] || [1, 1, 1];
      if (ball[name]) {
        const d = [0, 1, 2].map((a) => M.mean[M.rv[i] * 3 + a] - ball[name].c[a]), t = Math.acos(d[2] / Math.hypot(...d)) * 57.3;
        c = t < 11 ? [0.01, 0.01, 0.01] : t < 28 ? [0.1, 0.06, 0.035] : [0.62, 0.6, 0.57];
      } else if (name.startsWith('M_Iris')) c = [0.05, 0.03, 0.02];
      col.set(c, i * 3);
    }
    g.setAttribute('position', new T.BufferAttribute(pos, 3).setUsage(T.DynamicDrawUsage));
    g.setAttribute('normal', new T.BufferAttribute(nor, 3).setUsage(T.DynamicDrawUsage));
    g.setAttribute('color', new T.BufferAttribute(col, 3));
    g.setAttribute('atlas', new T.BufferAttribute(atlas, 2)); g.setAttribute('part', new T.BufferAttribute(part, 1)); g.setAttribute('inner', new T.BufferAttribute(inner, 1));
    g.setIndex(new T.BufferAttribute(M.tri, 1));
    const uniforms = { atlasMap: { value: this.atlas.texture }, photo: { value: textured ? 1 : 0 }, skin: { value: textured ? this.skin : new T.Color(0.5, 0.52, 0.54) } };
    const material = new T.MeshStandardMaterial({ vertexColors: true, roughness: 0.62 });
    material.onBeforeCompile = (s) => {
      Object.assign(s.uniforms, uniforms);
      s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nattribute vec2 atlas; attribute float part, inner; varying vec2 vAtlas; varying float vPart, vInner;')
        .replace('#include <begin_vertex>', '#include <begin_vertex>\nvAtlas = atlas; vPart = part; vInner = inner;');
      s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>\nuniform sampler2D atlasMap; uniform float photo; uniform vec3 skin; varying vec2 vAtlas; varying float vPart, vInner;\nvec3 lin(vec3 c) { return pow(c, vec3(2.2)); }')
        .replace('#include <color_fragment>', `#include <color_fragment>
          vec3 unlit = vec3(0.0); float flatness = 0.0;
          if (vPart < 1.5) { vec4 t = texture2D(atlasMap, vAtlas); float seen = smoothstep(0.01, 0.4, t.a) * photo * (1.0 - smoothstep(0.85, 1.3, vInner));  // fade to plain skin at the outline
            vec3 photoColour = lin(t.rgb / max(t.a, 0.0001));
            diffuseColor.rgb = mix(skin, photoColour, seen); flatness = photo * mix(0.55, 0.85, seen); unlit = diffuseColor.rgb; }`)
        // The camera image already has the room's light in it, so the photo is mostly left unlit.
        .replace('#include <opaque_fragment>', 'outgoingLight = mix(outgoingLight, unlit, flatness);\n#include <opaque_fragment>');
    };
    const mesh = new T.Mesh(g, material); mesh.frustumCulled = false;
    const wire = new T.Mesh(g, new T.MeshBasicMaterial({ wireframe: true, transparent: true, opacity: 0.35 })); wire.frustumCulled = false; wire.visible = false;
    const body = new T.Group(); body.add(mesh, wire); if (textured) body.position.set(0, 14, -20);
    const group = new T.Group(); group.add(body);
    return { group, mesh, wire, uniforms, verts: new Float32Array(M.nv * 3), normals: new Float32Array(M.nv * 3), pos, nor };
  }

  /** Copy a shape into a head, with smooth normals across texture seams. */
  setShape(head, verts) {
    const { rv, tri } = this.model, { normals, pos, nor } = head; normals.fill(0);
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
    head.mesh.geometry.attributes.position.needsUpdate = head.mesh.geometry.attributes.normal.needsUpdate = true;
  }

  setStyle(style, ink) {
    const { mesh, wire, uniforms } = this.head;
    uniforms.photo.value = style === 'photo' ? 1 : 0; uniforms.skin.value = style === 'photo' ? this.skin : this.clay || (this.clay = new T.Color(0.5, 0.52, 0.54));
    mesh.visible = style !== 'mesh'; wire.visible = style === 'mesh'; wire.material.color.set(ink);
  }

  useVideo(video) { this.video?.dispose(); this.video = video && new T.CanvasTexture(video); if (this.video) this.video.generateMipmaps = false, this.video.minFilter = T.LinearFilter; this.bakeMaterial.uniforms.video.value = this.video; }

  /** Add the current camera frame to the texture, weighted towards skin that faces the camera. */
  bake(pose, size, f, rate) {
    const u = this.bakeMaterial.uniforms; this.video.needsUpdate = true;
    u.R.value.set(...pose.R); u.pose.value.set(pose.s, ...pose.t); u.size.value.set(...size); u.focal.value = f; u.rate.value = rate;
    this.gl.setRenderTarget(this.atlas); this.gl.render(this.bakeScene, this.camera); this.gl.setRenderTarget(null);
  }

  clear() { this.gl.setRenderTarget(this.atlas); this.gl.setClearColor(0, 0); this.gl.clear(); this.gl.setRenderTarget(null); }

  resize() {
    const { clientWidth: w, clientHeight: h } = this.canvas; if (!w || !h) return;
    this.gl.setSize(w, h, false); this.camera.aspect = w / h;
    this.camera.fov = w < h ? 2 * Math.atan(Math.tan(0.21) * h / w * 0.95) * 57.3 : 29; this.camera.updateProjectionMatrix();
  }

  draw(R) { this.render(this.head, R, this.camera, this.offset); }

  /** Draw the true head as a given camera would see it. Returns the size used, in canvas pixels. */
  drawTruth(R, W, H, f, distance) {
    const cam = this.eye ||= new T.PerspectiveCamera(), { width, height } = this.canvas, k = Math.min(width / W, height / H), d = this.gl.getPixelRatio();
    cam.fov = 2 * Math.atan(H / 2 / f) * 57.29578; cam.aspect = W / H; cam.near = 100; cam.far = 3000; cam.position.z = distance; cam.updateProjectionMatrix();
    this.gl.setViewport(0, 0, W * k / d, H * k / d); this.render(this.truth, R, cam);
    this.gl.setViewport(0, 0, width / d, height / d);
    return [0, height - H * k, W * k, H * k];
  }

  render(head, R, camera, offset) {
    for (const h of [this.head, this.truth]) h.group.visible = h === head;
    const m = new T.Matrix4().set(R[0], R[1], R[2], 0, R[3], R[4], R[5], 0, R[6], R[7], R[8], 0, 0, 0, 0, 1);
    head.group.quaternion.setFromRotationMatrix(m);
    if (offset) head.group.quaternion.premultiply(new T.Quaternion().setFromEuler(new T.Euler(offset[1], offset[0], 0, 'XYZ')));
    this.gl.setClearColor(0, 0); this.gl.clear(); this.gl.render(this.scene, camera);
  }
}
