import { gunzip, parseModel } from './model.js';
import { Fitter, angles } from './fit.js';
import { Person, euler, shapeError } from './synth.js';
import { View } from './view.js';

const $ = (id) => document.getElementById(id);
const root = document.documentElement, stage = $('stage'), video = $('video'), seen = $('seen'), map = $('map');
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
const css = (name) => getComputedStyle(root).getPropertyValue(name).trim();
const ETA = 3, LIMIT = 60;                       // trust in the average face; most views to use

let model, fitter, view, landmarker, detector, ready;
let mode = 'idle', person, truth, meanError, error, W = 640, H = 480, f = 560;
let weights, shown, goal, lastVideo = -1, lastTime = 0, clock = 0, lost = 0, run = 0;
let drag = null, spin = 0, samples = 0;
const verts = {}, still = document.createElement('canvas'); still.width = still.height = 0;

/* ---------- loading ---------- */
const load = (url, as) => fetch(new URL(url, import.meta.url)).then((r) => { if (!r.ok) throw new Error(`${url}: ${r.status}`); return r[as](); });

function loadModel() {
  return ready ||= (async () => {
    const [buf, marks] = await Promise.all([load('model.bin.gz', 'arrayBuffer'), load('landmarks.json', 'json')]);
    // Some servers unpack .gz files on the way, so look at the first bytes before unpacking.
    const b = new Uint8Array(buf, 0, 2);
    model = parseModel(b[0] === 0x1f && b[1] === 0x8b ? await gunzip(buf) : buf);
    fitter = new Fitter(model, marks, { eta: ETA }); view = new View($('head'), model);
    weights = new Float32Array(model.nex); shown = new Float64Array(model.nid); goal = new Float64Array(model.nid);
    for (const k of ['out', 'true']) verts[k] = new Float32Array(model.nv * 3);
    setStyle(document.querySelector('[name=style]:checked').value);
  })();
}

async function loadDetector() {
  if (landmarker) return;
  const { FaceLandmarker } = await import('./lib/vision_bundle.mjs');
  const at = (p) => new URL(p, import.meta.url).href;
  const files = { wasmLoaderPath: at('lib/vision_wasm_internal.js'), wasmBinaryPath: at('lib/vision_wasm_internal.wasm') };
  // Browsers differ in which canvas they let the detector draw with, and iPhones are the strictest. A bad
  // choice can fail at once or only on the first frame, so try each one on a blank frame before using it.
  const canvases = [() => new OffscreenCanvas(1, 1), () => { const c = document.createElement('canvas'); c.id = 'detector'; c.hidden = true; document.getElementById('detector')?.remove(); document.body.prepend(c); return c; }];
  const blank = Object.assign(document.createElement('canvas'), { width: 64, height: 64 }); blank.getContext('2d').fillRect(0, 0, 64, 64);
  let why;
  for (const delegate of ['GPU', 'CPU']) for (const canvas of canvases) {
    let made;
    try {
      made = await FaceLandmarker.createFromOptions(files, { baseOptions: { modelAssetPath: at('lib/face_landmarker.task'), delegate }, canvas: canvas(), runningMode: 'VIDEO', numFaces: 1, outputFaceBlendshapes: true });
      made.detectForVideo(blank, 0);   // before any real frame: times must only go up
      landmarker = made; detector = delegate; return;
    } catch (e) { why ||= e; console.warn(`Face detector (${delegate}, ${canvas === canvases[0] ? 'offscreen' : 'page'} canvas):`, e); try { made?.close(); } catch {} }
  }
  throw why;
}

/* ---------- starting and stopping ---------- */
function reset() {
  fitter.reset(); fitter.eta = (+$('eta').value) ** 2; goal.fill(0); shown.fill(0); weights.fill(0); model.setIdentity(shown);
  view.setShape(view.head, model.neutral); view.clear(); view.offset = [0, 0]; spin = 0; error = meanError = undefined; samples = 0; sampleSkin.known = false; lost = 0; lastVideo = -1;
}
function setMode(m) {
  mode = m; stage.dataset.mode = m; stage.toggleAttribute('data-sim', !!person && m !== 'idle');
  $('freeze').textContent = m === 'frozen' ? 'Start again' : 'Keep this face';
  $('left-label').textContent = m === 'made-up' ? 'The true face' : 'Your camera';
}
const say = (t) => { if ($('hint').textContent !== t) $('hint').textContent = t; };
function stopCamera() { video.srcObject?.getTracks().forEach((t) => t.stop()); video.srcObject = null; }

const WHY = {
  NotAllowedError: 'The camera is blocked for this page. Allow it in your browser’s site settings, or try the made-up face.',
  NotFoundError: 'I can’t find a camera on this device. The made-up face works without one.',
  NotReadableError: 'Another app is using the camera. Close it and try again.',
};

async function startCamera() {
  const id = ++run; setMode('loading'); say('Starting the camera…');
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw Object.assign(new Error(), { name: 'NotFoundError' });
    const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
    if (id !== run) return stream.getTracks().forEach((t) => t.stop());
    video.srcObject = stream; await video.play(); say('Loading the face detector, about 18 MB the first time…');
    await Promise.all([loadModel(), loadDetector()]); if (id !== run) return;
    reset(); pick('photo'); setMode('camera'); say('Look at the camera');
  } catch (e) {
    if (id !== run) return;
    console.error(e); stopCamera(); setMode('idle'); say(WHY[e.name] || `Something went wrong while loading. Please reload the page and try again. (${String(e?.message || e?.type || e).split('\n')[0].slice(0, 140)})`);
  }
}

async function startMadeUp() {
  const id = ++run; stopCamera(); setMode('loading'); say('Loading the face model…');
  try {
    await loadModel(); if (id !== run) return;
    reset(); W = 960; H = 720; f = 820; clock = 0;
    person = new Person(fitter, (Math.random() * 1e9) | 0);
    model.setIdentity(person.alpha); truth = Float32Array.from(model.neutral); view.setShape(view.truth, truth);
    model.setIdentity(shown); meanError = shapeError(model.neutral, truth);
    pick('shape'); setMode('made-up'); say('Watch the fit settle as the head turns');
  } catch (e) { if (id === run) { console.error(e); setMode('idle'); say('The face model didn’t load. Please reload the page and try again.'); } }
}

function keep() {
  if (mode === 'frozen') { if (person) startMadeUp(); else startCamera(); return; }
  stopCamera(); weights.fill(0); setMode('frozen'); spin = calm ? 0 : 0.35; say(person ? 'Drag to turn the head' : 'The camera is off. Drag to turn the head');
}

/* ---------- each frame ---------- */
const side = { Left: '_L', Right: '_R' };
function readExpression(categories) {
  const score = {};
  for (const { categoryName: n, score: v } of categories) { score[n.replace(/(Left|Right)$/, (s) => side[s])] = v; if (!/Left|Right/.test(n)) { score[`${n}_L`] = v; score[`${n}_R`] = v; } }
  score.mouthLeft = score.mouth_L; score.mouthRight = score.mouth_R; score.jawLeft = score.jaw_L; score.jawRight = score.jaw_R;
  model.expressions.forEach((n, k) => { const v = Math.max(0, ((score[n] || 0) - 0.08) / 0.92); weights[k] += 0.5 * (v - weights[k]); });
}
const busy = () => weights[model.expressions.indexOf('jawOpen')] > 0.25 || weights[model.expressions.indexOf('mouthSmile_L')] > 0.5;

function learn() {
  if (fitter.views.length < LIMIT && fitter.isNew() && !busy() && fitter.rms < 6) {
    const t = performance.now(); goal = fitter.addView(); $('ms').textContent = `${(performance.now() - t).toFixed(1)} ms`;
    return true;
  }
}

function cameraFrame(now) {
  if (video.currentTime === lastVideo || !video.videoWidth) return;
  lastVideo = video.currentTime; W = video.videoWidth; H = video.videoHeight; f = 0.85 * Math.max(W, H);
  // Work on a copy of the frame, so the landmarks and the texture come from the same instant.
  if (still.width !== W || still.height !== H) { still.width = W; still.height = H; view.useVideo(still); }
  still.getContext('2d').drawImage(video, 0, 0, W, H);
  const r = landmarker.detectForVideo(still, now), face = r.faceLandmarks[0];
  if (!face) { if (++lost > 10) { fitter.pose = null; say('I can’t see a face. Move into the light and look at the camera'); } drawSeen(null); return; }
  lost = 0;
  const p = new Float64Array(fitter.n * 2);
  fitter.index.forEach((j, i) => { p[i * 2] = (face[j].x - 0.5) * W; p[i * 2 + 1] = (0.5 - face[j].y) * H; });
  readExpression(r.faceBlendshapes[0].categories);
  const pose = fitter.track(p, f, weights, Math.min(0.2, (now - lastTime) / 1000 || 0.03)); lastTime = now;
  learn();
  if (samples++ % 15 === 0) sampleSkin();
  if (fitter.rms < 5) view.bake(pose, [W, H], f, fitter.views.length < 6 ? 0.03 : 0.3);
  const [yaw] = angles(pose.R), v = fitter.views, most = Math.max(...v.map((a) => a[0])), least = Math.min(...v.map((a) => a[0]));
  say(pose.s * 150 < Math.min(W, H) * 0.17 ? 'Come a little closer' : busy() ? 'Relax your face for a moment' : most < 25 ? 'Slowly turn your head to your left' : least > -25 ? 'Now slowly to your right' : v.length < 18 ? 'Now tip your chin up and down' : Math.abs(yaw) > 20 ? 'Nice. Keep going, or look back at the camera' : 'That’s a good set of views. Keep this face when you’re happy');
  drawSeen(p);
}

function madeUpFrame(dt) {
  clock += dt; const t = clock, grow = Math.min(1, t / 4);
  const R = euler(0.8 * grow * Math.sin(t * 0.7), 0.3 * grow * Math.sin(t * 0.43 + 1), 0.1 * Math.sin(t * 0.31));
  const p = person.look(R, f, 620, weights); fitter.track(p, f, weights, dt);
  if (learn()) { model.setIdentity(goal); error = shapeError(model.neutral, truth); model.setIdentity(shown); }
  return [p, R];
}

/* ---------- drawing ---------- */
function drawSeen(p, R) {
  const c = seen.getContext('2d'), w = (seen.width = W), h = (seen.height = H);
  if (R) { // the true head, under its landmarks
    c.drawImage(view.canvas, ...view.drawTruth(R, W, H, f, 620), 0, 0, w, h);
  }
  if (mode === 'camera') c.drawImage(still, 0, 0);  // the frame the landmarks belong to
  if (!p) return;
  c.fillStyle = css('--accent'); const r = Math.max(1.6, W / 420);
  for (let i = 0; i < p.length; i += 2) { c.beginPath(); c.arc(p[i] + w / 2, h / 2 - p[i + 1], r, 0, 7); c.fill(); }
}

function drawMap() {
  const c = map.getContext('2d'), n = map.width, m = n / 2, k = m / 62; c.clearRect(0, 0, n, n);
  c.strokeStyle = css('--line'); c.lineWidth = 2;
  for (const r of [20, 40, 60]) { c.beginPath(); c.arc(m, m, r * k, 0, 7); c.stroke(); }
  // The video is mirrored, so the map is too: turn to your left and the marker goes left.
  const at = ([y, x]) => [m - y * k, m + x * k];
  c.fillStyle = css('--accent');
  for (const v of fitter.views) { c.beginPath(); c.arc(...at(v), 5, 0, 7); c.fill(); }
  if (fitter.pose && mode !== 'frozen') { c.strokeStyle = css('--text'); c.lineWidth = 3; c.beginPath(); c.arc(...at(angles(fitter.pose.R)), 9, 0, 7); c.stroke(); }
}

function sampleSkin() {                          // average colour of the forehead and cheeks, for skin the camera hasn't seen
  const c = sampleSkin.c ||= Object.assign(document.createElement('canvas'), { width: 48, height: 48 }).getContext('2d', { willReadFrequently: true });
  const { s, t } = fitter.pose, x = W / 2 + t[0], y = H / 2 - t[1]; c.drawImage(still, x - 45 * s, y - 45 * s, 90 * s, 90 * s, 0, 0, 48, 48);
  // A little above the middle of the values, which skips brows, eyes, lips and hair.
  const d = c.getImageData(4, 4, 40, 40).data, n = d.length / 4;
  const a = [0, 1, 2].map((k) => Uint8Array.from({ length: n }, (_, i) => d[i * 4 + k]).sort()[(n * 0.62) | 0]);
  const now = a.map((v) => v / 255), u = view.bakeMaterial.uniforms.skin.value, mix = sampleSkin.known ? 0.3 : 1; sampleSkin.known = true;
  u.set(...['x', 'y', 'z'].map((k, i) => u[k] + mix * (now[i] - u[k]))); view.skin.setRGB(u.x ** 2.2, u.y ** 2.2, u.z ** 2.2);
}

let previous = 0, tick = 0;
function frame(now) {
  requestAnimationFrame(frame);
  const dt = Math.min(0.1, (now - previous) / 1000); previous = now;
  if (!view || mode === 'idle' || mode === 'loading' || document.hidden) return;
  let sim; if (mode === 'camera') cameraFrame(now); else if (mode === 'made-up') sim = madeUpFrame(dt);
  let moved = 0; for (let k = 0; k < shown.length; k++) { const d = goal[k] - shown[k]; moved = Math.max(moved, Math.abs(d)); shown[k] += d * (calm ? 1 : Math.min(1, dt * 7)); }
  if (moved > 0.002) model.setIdentity(shown);
  if (moved > 0.002 || mode !== 'frozen' || frame.mode !== mode) { model.setExpression(weights, verts.out); view.setShape(view.head, verts.out); }
  frame.mode = mode;
  if (sim) drawSeen(...sim);
  if (spin && !drag) view.offset[0] += spin * dt;
  view.draw(mode === 'frozen' || !fitter.pose ? [1, 0, 0, 0, 1, 0, 0, 0, 1] : fitter.pose.R);
  if (tick++ % 6 === 0) {
    drawMap();
    $('views').textContent = fitter.views.length; $('rms').textContent = fitter.rms ? `${fitter.rms.toFixed(1)} mm` : '–';
    $('err').textContent = error ? `${error.toFixed(1)} mm` : '–'; $('err-note').textContent = meanError ? `The average face is ${meanError.toFixed(1)} mm off` : '';
  }
}

/* ---------- controls ---------- */
function setStyle(s) { view?.setStyle(s, css('--accent')); }
function pick(s) { document.querySelector(`[name=style][value=${s}]`).checked = true; setStyle(s); }
document.querySelectorAll('[name=style]').forEach((r) => r.addEventListener('change', () => setStyle(r.value)));
$('start').addEventListener('click', () => { person = null; startCamera(); });
$('made').addEventListener('click', startMadeUp); $('freeze').addEventListener('click', keep);
$('again').addEventListener('click', () => { if (mode === 'made-up' || (mode === 'frozen' && person)) startMadeUp(); else if (mode === 'camera') reset(); else startCamera(); });
$('leave').addEventListener('click', () => { run++; stopCamera(); setMode('idle'); say(''); });
$('eta').addEventListener('input', () => {
  const v = +$('eta').value; $('eta-out').textContent = (v * v).toFixed(v < 3 ? 1 : 0);
  if (fitter?.views.length) { fitter.eta = v * v; goal = fitter.solve(); if (truth && person) { model.setIdentity(goal); error = shapeError(model.neutral, truth); model.setIdentity(shown); } }
});
const head = $('head');
head.addEventListener('pointerdown', (e) => { drag = [e.clientX, e.clientY]; spin = 0; head.setPointerCapture(e.pointerId); });
head.addEventListener('pointermove', (e) => { if (!drag || !view) return; view.offset[0] -= (e.clientX - drag[0]) * 0.008; view.offset[1] = Math.max(-1, Math.min(1, view.offset[1] + (e.clientY - drag[1]) * 0.008)); drag = [e.clientX, e.clientY]; });
for (const t of ['pointerup', 'pointercancel']) head.addEventListener(t, () => { drag = null; });
head.addEventListener('dblclick', () => { if (view) view.offset = [0, 0]; });
head.addEventListener('keydown', (e) => { const d = { ArrowLeft: [0.15, 0], ArrowRight: [-0.15, 0], ArrowUp: [0, -0.1], ArrowDown: [0, 0.1] }[e.key]; if (d && view) { e.preventDefault(); spin = 0; view.offset[0] += d[0]; view.offset[1] = Math.max(-1, Math.min(1, view.offset[1] + d[1])); } });
new ResizeObserver(() => view?.resize()).observe(head);
$('theme').addEventListener('click', () => {
  const dark = root.dataset.theme ? root.dataset.theme === 'dark' : !matchMedia('(prefers-color-scheme: light)').matches;
  root.dataset.theme = dark ? 'light' : 'dark'; try { localStorage.setItem('theme', root.dataset.theme); } catch {}
  setStyle(document.querySelector('[name=style]:checked').value);
});
addEventListener('pagehide', stopCamera);
requestAnimationFrame(frame);
window.demo = { get fitter() { return fitter; }, get error() { return error; }, get meanError() { return meanError; }, get mode() { return mode; }, get detector() { return detector; } };
