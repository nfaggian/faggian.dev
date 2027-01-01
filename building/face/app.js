import { gunzip, parseModel } from './model.js';
import { Fitter, angles } from './fit.js';
import { Person, euler, gaps, shapeError } from './synth.js';
import { View, graphics, COLOURS, MOST } from './view.js';
import { FlatView } from './flat.js';
import { Field } from './field.js';
import { Hair, STRANDS } from './hair.js';
import { Light } from './light.js';
import { Segmenter, create } from './segment.js';
import { Habits } from './refine.js';
import { bytes, forget, onProgress } from './load.js';

const $ = (id) => document.getElementById(id);
const root = document.documentElement, stage = $('stage'), video = $('video'), seen = $('seen'), map = $('map');
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
const css = (name) => getComputedStyle(root).getPropertyValue(name).trim();
const ETA = 3, LIMIT = 60;                       // trust in the average face; most views to use

let model, fitter, view, field, light, landmarker, segmenter, detector, ready;
let mode = 'idle', person = null, truth, meanError, error, W = 640, H = 480, f = 560;
let weights, shown, goal, lastVideo = -1, lastTime = 0, clock = 0, lost = 0, run = 0;
let drag = null, spin = 0;
let glasses = 0, glassesShown = 0, lastYaw = 0, lastPitch = 0, painted = -9, pause = 90, settle = 0, paint = null, outward, parts, hair, hairShown = 0, raw, cover;
const verts = {}, still = document.createElement('canvas'); still.width = still.height = 0;

/* ---------- loading ---------- */
const text = (b) => new TextDecoder().decode(b), wait = (ms) => new Promise((r) => setTimeout(r, ms));

/** Set up the drawing. Ask for 3D graphics, wait and ask again in case they're busy, then do without. */
async function openView(simple) {
  let gl = null;
  for (let turn = 0; !simple && !gl && turn < 3; turn++) {
    if (turn) await wait(400 * turn);
    const c = freshHead(); gl = graphics(c);
    if (gl) { try { view = new View(c, gl, ...parts); } catch (e) { console.warn('3D graphics:', e); gl = null; } }
  }
  if (!gl) view = new FlatView(freshHead(), ...parts);
  else view.canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); if (view.gl && e.target === view.canvas) recover(); });
  $('simple').hidden = !view.flat;
}
/** The phone took the graphics away part way through. Carry on with the same fit, and paint the face again. */
async function recover() {
  const was = mode; if (recover.busy) return; recover.busy = true; paint = null; parts.held = true;
  try { await openView(recover.again); recover.again = true; } finally { recover.busy = parts.held = false; }   // a second loss in one visit means it won't last
  view.setShape(was === 'idle' || was === 'loading' ? model.neutral : verts.out); if (truth) view.setTruth(truth); view.spreadTo(verts.err, 1, 'err'); light.reset(); hair.reset(); hairShown = 0; heat(); glasses = glassesShown = 0; still.width = 0; settle = 40; frame.mode = null;
  if (person) { still.width = W; still.height = H; view.useVideo(still); view.useMask(null); }
  setStyle(document.querySelector('[name=style]:checked').value);
}

function loadModel() {
  return ready ||= (async () => {
    const [buf, marks, ao] = await Promise.all([bytes('model.bin.gz'), bytes('landmarks.json').then((b) => JSON.parse(text(b))), bytes('ao.bin')]);
    // Some servers unpack .gz files on the way, so look at the first bytes before unpacking.
    const open = async (b) => (b[0] === 0x1f && b[1] === 0x8b ? gunzip(b) : b.buffer), packed = await open(buf); fine.start = async () => { const h = await open(await bytes('habits.bin.gz')); forget('habits.bin.gz'); fine.open(packed, marks, h); }; model = parseModel(packed); forget('model.bin.gz');
    fitter = new Fitter(model, marks, { eta: ETA }); field = new Field(model, fitter); light = new Light(model, field.eyes); hair = new Hair(model); parts = [model, ao, field.eyes]; await openView();
    raw = new Float32Array(model.nex); cover = new Float32Array(fitter.n).fill(1); weights = new Float32Array(model.nex); shown = new Float64Array(model.nid); goal = new Float64Array(model.nid);
    for (const k of ['out', 'true', 'local', 'localGoal']) verts[k] = new Float32Array(model.nv * 3);
    for (const k of ['err', 'apart', 'off']) verts[k] = new Float32Array(model.nv); verts.normal = new Float32Array(model.nv * 3); verts.errGoal = new Float32Array(model.nv); verts.shift = new Float32Array(model.nv * 2);
    // Which way the skin faces at each landmark, for judging which ones a view can really see.
    model.setIdentity(shown); view.setShape(model.neutral); outward = new Float64Array(fitter.n * 3);
    const first = new Int32Array(model.nv).fill(-1); model.rv.forEach((v, i) => { if (first[v] < 0) first[v] = i; });
    for (let v = 0; v < model.nv; v++) for (let a = 0; a < 3; a++) verts.normal[v * 3 + a] = view.nor[Math.max(0, first[v]) * 3 + a];
    marks.forEach((m, i) => { for (let a = 0; a < 3; a++) outward[i * 3 + a] = view.nor[first[m[1][0]] * 3 + a]; });
    setStyle(document.querySelector('[name=style]:checked').value);
  })().catch((e) => { ready = null; throw e; });
}

async function loadDetector(plain) {
  if (landmarker) return;
  const { FaceLandmarker } = await import('./lib/vision_bundle.mjs');
  const blank = Object.assign(document.createElement('canvas'), { width: 64, height: 64 }); blank.getContext('2d').fillRect(0, 0, 64, 64);
  // Times must only go up, so the trial frame comes before any real one.
  [landmarker, detector] = await create(FaceLandmarker, { runningMode: 'VIDEO', numFaces: 1, outputFaceBlendshapes: true }, 'lib/face_landmarker.task', (t) => t.detectForVideo(blank, 0), plain);
}
// Without this the demo still runs, but glasses and hair end up on the skin.
const loadSegmenter = (plain) => (loadSegmenter.p ||= Segmenter.load(plain).then((s) => { segmenter = s; }, (e) => { loadSegmenter.p = null; console.warn('No segmenter:', e); }));
/** One thing at a time, because starting them together asks a lot of a phone at once. */
async function loadAll(plain) { await loadModel(); const p = plain || view.flat || undefined; await loadDetector(p); await loadSegmenter(p); await fine.load(); }
const preload = () => ['model.bin.gz', 'lib/vision_wasm_internal.wasm', 'lib/face_landmarker.task', 'lib/selfie_multiclass.tflite', 'habits.bin.gz'].slice(landmarker ? 5 : ready ? 1 : 0).forEach((p) => bytes(p).catch(() => {}));

/* ---------- the finer fit, in the background ---------- */
// Everything still works without it, only less accurately.
const fine = {
  worker: null, habits: null, x: null, run: 0, seen: [], grab: document.createElement('canvas'),
  async load() { if (fine.worker || fine.failed) return; try { await fine.start(); } catch (e) { fine.failed = true; console.warn('No finer fit:', e); } },
  open(packed, marks, habits) {
    const w = new Worker(new URL('./refine-worker.js', import.meta.url), { type: 'module' }); w.onerror = (e) => { console.warn('Finer fit stopped:', e.message); fine.failed = true; fine.worker = null; fitter.held = false; };
    w.onmessage = ({ data }) => { if (!data.ready && data.run === fine.run) fine.take(data); }; w.postMessage({ type: 'start', model: packed, marks, habits, at: field.at, points: field.points }); fine.habits = new Habits(habits); fine.none = new Float64Array(fine.habits.K + fine.habits.nu); fine.worker = w; fine.reset();
  },
  reset() { fine.x = null; fine.seen = []; fine.worker?.postMessage({ type: 'reset', run: ++fine.run, prior: fine.prior() }); },
  prior: () => (+$('eta').value) ** 2 / ETA,
  /** Take the detector's habits out of the landmarks. */
  correct(p) { if (!fine.habits || !fitter.pose) return p; const b = fine.habits.bias(fitter.pose.R, fine.x || fine.none), { s } = fitter.pose, q = Float64Array.from(p); for (let i = 0; i < q.length; i++) q[i] -= b[i] * s; return q; },
  /** Send a view over, if it's sharp and from a new angle. */
  offer(p, speed) {
    if (!fine.worker || fine.seen.length >= 24 || speed > 25 || busy() || fitter.rms > 6) return; const { R, s, t } = fitter.pose, [yaw, tip] = angles(R); if (fine.seen.some((a) => Math.hypot(a[0] - yaw, a[1] - tip) < 7)) return; fine.seen.push([yaw, tip]); fine.left = -1;
    const r = 112 * s, k = Math.min(1, 2 / s), c = fine.grab, side = c.width = c.height = Math.round(2 * r * k), x0 = Math.round(W / 2 + t[0] - r), y0 = Math.round(H / 2 - t[1] - r), g = c.getContext('2d', { willReadFrequently: true }); g.fillStyle = '#888'; g.fillRect(0, 0, side, side); g.drawImage(still, x0, y0, side / k, side / k, 0, 0, side, side);
    const d = g.getImageData(0, 0, side, side).data, grey = new Uint8Array(side * side), skin = segmenter?.crop ? new Uint8Array(segmenter.data.length / 4) : null; for (let i = 0; i < grey.length; i++) grey[i] = d[i * 4] * 0.3 + d[i * 4 + 1] * 0.6 + d[i * 4 + 2] * 0.1; if (skin) for (let i = 0; i < skin.length; i++) skin[i] = segmenter.data[i * 4 + 2];
    fine.worker.postMessage({ type: 'view', run: fine.run, p, w: Float32Array.from(raw), f, keep: Float32Array.from(cover), skin: { grey, w: side, h: side, x: x0 + 0.5 / k - W / 2, y: H / 2 - y0 - 0.5 / k, k, sigma: 2.6 * s * k }, mask: skin && { skin, crop: [...segmenter.crop], W, H } }, [grey.buffer]);
  },
  /** A better face has arrived. */
  take({ x, soft, marks, err, left, patches }) { fine.x = x; fine.left = left; fine.patches = patches; goal = Float64Array.from(x.subarray(0, model.nid)); fitter.alpha = Float64Array.from(goal); fitter.d.set(marks); fitter.held = true; verts.localGoal.set(soft); field.error(verts.errGoal, err); heat(); settle = 40; },
};

/* ---------- starting and stopping ---------- */
function reset() {
  fine.reset(); cover.fill(1); raw.fill(0); fitter.reset(); fitter.eta = (+$('eta').value) ** 2; goal.fill(0); shown.fill(0); weights.fill(0); model.setIdentity(shown);
  verts.local.fill(0); verts.localGoal.fill(0); field.error(verts.errGoal); verts.err.set(verts.errGoal); view.spreadTo(verts.err, 1, 'err'); view.setShape(model.neutral); view.clear(); light.reset(); hair.reset(); hairShown = 0; glasses = glassesShown = 0; view.setGlasses(0); painted = -9; settle = 0; paint = null; view.offset = [0, 0]; spin = 0; error = meanError = undefined; lost = 0; lastVideo = -1; verts.apart.fill(0); verts.localGoal.fill(0); view.setHeat(verts.apart, verts.errGoal);
}
function setMode(m) {
  const began = mode === 'idle' && m !== 'idle'; mode = m; stage.dataset.mode = m; stage.toggleAttribute('data-sim', !!person && m !== 'idle');
  $('error-label').textContent = person ? 'Actual error' : 'Expected error';
  $('freeze').textContent = m === 'frozen' ? 'Start again' : 'Keep this face';
  if (began && innerWidth <= 700) requestAnimationFrame(() => stage.scrollIntoView({ behavior: calm ? 'auto' : 'smooth', block: 'start' }));   // on a phone the demo fills the screen
  $('left-label').textContent = m === 'made-up' ? 'The true face' : 'Your camera';
}
const say = (t) => { if ($('hint').textContent !== t) $('hint').textContent = t; };
function stopCamera() { video.srcObject?.getTracks().forEach((t) => t.stop()); video.srcObject = null; }

const WHY = {
  NotAllowedError: 'The camera is blocked for this page. Allow it in your browser’s site settings, or try the made-up face.',
  NotFoundError: 'I can’t find a camera on this device. The made-up face works without one.',
  NotReadableError: 'Another app is using the camera. Close it and try again.',
  DownloadError: 'The download stopped part way. Check your connection, then tap the button to try again.',
  DetectorError: 'The face detector wouldn’t start in this browser. The made-up face still works.',
};

const loading = (id, what) => { say(what); onProgress((p) => { if (id === run && mode === 'loading') say(p < 1 ? `${what.replace('…', '')}: ${Math.round(p * 100)}%` : 'Nearly there…'); }); };
function failed(e) {
  console.error(e); stopCamera(); setMode('idle'); const why = String(e?.message || e?.type || e).split('\n')[0].slice(0, 120), lost = /import|module|Load failed|fetch|network/i.test(why);
  say(WHY[e?.name] || (lost ? WHY.DownloadError : `That didn’t start. Tap the button to try again. If it keeps happening, close your browser completely and open it again. (${why})`));
}

async function startCamera() {
  const id = ++run; setMode('loading'); say('Starting the camera…');
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw Object.assign(new Error(), { name: 'NotFoundError' });
    const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
    if (id !== run) return stream.getTracks().forEach((t) => t.stop());
    video.srcObject = stream; await video.play(); loading(id, 'Loading the face detector, about 18 MB the first time…'); preload();
    await loadAll(); if (id !== run) return;
    reset(); pick('photo'); setMode('camera'); say('Look at the camera');
  } catch (e) {
    if (id !== run) return;
failed(e);
  }
}

async function startMadeUp() {
  const id = ++run; stopCamera(); setMode('loading'); loading(id, 'Loading the face model…');
  try {
    await loadModel(); if (id !== run) return;
    reset(); W = 960; H = 720; f = 820; clock = 0;
    glasses = 0; person = new Person(fitter, (Math.random() * 1e9) | 0);
    model.setIdentity(person.alpha); truth = Float32Array.from(model.neutral); view.setTruth(truth); view.useVideo(still); still.width = W; still.height = H; view.useMask(null);
    model.setIdentity(shown); meanError = shapeError(model.neutral, truth);
    pick('shape'); setMode('made-up'); say('Watch the fit settle as the head turns');
  } catch (e) { if (id === run) failed(e); }
}

function keep() {
  if (mode === 'frozen') { if (person) startMadeUp(); else startCamera(); return; }
  stopCamera(); weights.fill(0); setMode('frozen'); spin = calm ? 0 : 1; clock = 0; say(person ? 'Drag to turn the head' : 'The camera is off. Drag to turn the head');
}

/* ---------- each frame ---------- */
const side = { Left: '_L', Right: '_R' };
function readExpression(categories) {
  const score = {};
  for (const { categoryName: n, score: v } of categories) { score[n.replace(/(Left|Right)$/, (s) => side[s])] = v; if (!/Left|Right/.test(n)) { score[`${n}_L`] = v; score[`${n}_R`] = v; } }
  score.mouthLeft = score.mouth_L; score.mouthRight = score.mouth_R; score.jawLeft = score.jaw_L; score.jawRight = score.jaw_R;
  model.expressions.forEach((n, k) => { const v = raw[k] = Math.max(0, ((score[n] || 0) - 0.08) / 0.92), u = Math.min(1, Math.max(0, (v - 0.35) / 0.35)); weights[k] += 0.5 * (v * (0.25 + 0.75 * u * u * (3 - 2 * u)) - weights[k]); });   // low scores are mostly the detector's habit
}
const busy = (w = person ? weights : raw) => w[model.expressions.indexOf('jawOpen')] > 0.25 || w[model.expressions.indexOf('mouthSmile_L')] > 0.5;

function learn() {
  if (fitter.views.length < LIMIT && fitter.isNew() && !busy() && fitter.rms < 6) {
    const t = performance.now(); const a = fitter.addView(); if (!fitter.held) { goal = a; settled(); } $('ms').textContent = `${(performance.now() - t).toFixed(1)} ms`;
    return true;
  }
}
function settled() { field.carry(fitter.d, 3, verts.localGoal); field.error(verts.errGoal); heat(); }
/** The heat maps: how far the face is from the average one, outwards or inwards, and how far off it is or may be. */
function heat() {
  model.setIdentity(goal); const v = Float32Array.from(model.neutral, (x, i) => x + verts.localGoal[i]), { mean } = model, n = verts.normal; model.setIdentity(shown);
  for (let i = 0, j = 0; i < model.nv; i++, j += 3) verts.apart[i] = (v[j] - mean[j]) * n[j] + (v[j + 1] - mean[j + 1]) * n[j + 1] + (v[j + 2] - mean[j + 2]) * n[j + 2];
  view.setHeat(verts.apart, person && truth ? gaps(v, truth, verts.off) : verts.errGoal);
}

/** How much to believe each landmark in this view: less if it faces away, or glasses, hair or a beard cover it. */
function trust(pose, p) {
  const { R } = pose, { v, n, X0 } = fitter, sorted = segmenter?.crop && p;
  for (let i = 0; i < n; i++) {
    const away = R[6] * outward[i * 3] + R[7] * outward[i * 3 + 1] + R[8] * outward[i * 3 + 2]; const facing = Math.max(0.05, Math.min(1, (away + 0.1) / 0.35)); let t = 1;
    if (sorted) {
      const x = p[i * 2] / W + 0.5, y = p[i * 2 + 1] / H + 0.5, e = 4 * pose.s / W; let worn = 0, hair = 0;
      for (const [a, b] of [[0, 0], [e, 0], [-e, 0], [0, e * W / H], [0, -e * W / H]]) { const k = segmenter.kind(x + a, y + b); worn = Math.max(worn, k[0]); hair = Math.max(hair, k[1]); }
      t *= 1 - 0.85 * Math.min(1, worn * 2); t *= 1 - 0.7 * hair;
      const yy = X0[i * 3 + 1]; if (yy < -36 && Math.hypot(X0[i * 3] / 30, (yy + 42) / 13) > 1) t *= 1 - 0.9 * Math.min(1, Math.max(0, light.beardness - 0.55) * 4);
    }
    if (sorted) cover[i] = t; v[i] = facing * t;
  }
}

/** A detector stopped working, usually because its graphics were taken away. Start both again without any. */
async function restart(e) {
  console.warn('Detector stopped:', e); if (restart.done) { run++; failed(Object.assign(new Error(), { name: 'DetectorError' })); return; } restart.done = true;
  const id = run; try { landmarker?.close(); } catch {} try { segmenter?.task.close(); } catch {} landmarker = segmenter = null; loadSegmenter.p = null; fitter.pose = null; paint = null; setMode('loading'); loading(id, 'Restarting the face detector…');
  try { await loadAll(true); if (id === run) { setMode('camera'); say('Look at the camera'); } } catch (err) { if (id === run) failed(err); }
}

const source = { get el() { return source.test || video; } };
function cameraFrame(now) {
  const el = source.el, w = el.videoWidth || el.width, h = el.videoHeight || el.height, time = source.test ? now : video.currentTime;
  if (time === lastVideo || !w) return;
  lastVideo = time; W = w; H = h; f = 0.85 * Math.max(W, H);
  // Work on a copy of the frame, so the landmarks and the texture come from the same instant.
  if (still.width !== W || still.height !== H || view.shared.video.value?.image !== still) { still.width = W; still.height = H; view.useVideo(still); }
  still.getContext('2d').drawImage(el, 0, 0, W, H);
  let r; try { r = landmarker.detectForVideo(still, now); } catch (e) { restart(e); return; }
  const face = r.faceLandmarks[0];
  if (!face) { if (++lost > 10) { fitter.pose = null; say('I can’t see a face. Move into the light and look at the camera'); } drawSeen(null); return; }
  lost = 0;
  let p = new Float64Array(fitter.n * 2);
  fitter.index.forEach((j, i) => { p[i * 2] = (face[j].x - 0.5) * W; p[i * 2 + 1] = (0.5 - face[j].y) * H; });
  readExpression(r.faceBlendshapes[0].categories); const found = p; p = fine.correct(p);
  if (fitter.pose) trust(fitter.pose, null);
  const dt = Math.min(0.2, (now - lastTime) / 1000 || 0.03), pose = fitter.track(p, f, weights, dt); lastTime = now;
  const [yaw, pitch] = angles(pose.R), speed = Math.hypot(yaw - lastYaw, pitch - lastPitch) / dt; lastYaw = yaw; lastPitch = pitch;
  // Painting needs a steady head and a picture sorted into parts, so do it a few times a second.
  if (now - painted > pause && fitter.rms < 6 && speed < 60) { const t0 = performance.now(); painted = now; paint = { p, pose, speed }; if (segmenter) { try { view.useMask(segmenter.run(still, pose), segmenter.crop); } catch (e) { restart(e); return; } } else view.useMask(null); pause += 0.2 * (Math.min(600, Math.max(90, 4 * (performance.now() - t0))) - pause); trust(pose, found); learn(); fine.offer(found, speed); }
  const v = fitter.views, most = Math.max(...v.map((a) => a[0])), least = Math.min(...v.map((a) => a[0]));
  say(pose.s * 150 < Math.min(W, H) * 0.17 ? 'Come a little closer' : busy() ? 'Relax your face for a moment' : most < 25 ? 'Slowly turn your head to your left' : least > -25 ? 'Now slowly to your right' : v.length < 18 ? 'Now tip your chin up and down' : Math.abs(yaw) > 20 ? 'Nice. Keep going, or look back at the camera' : 'That’s a good set of views. Keep this face when you’re happy');
  drawSeen(found);
}

/** Add this frame to the texture, once the head has its shape for the frame. */
function painting() {
  const { p, pose, speed } = paint, { s, t, R } = pose, X = fitter.X, n = fitter.n, off = new Float64Array(n * 2); paint = null;
  // How far each landmark is from where the head puts it. The texture follows the landmark.
  for (let i = 0; i < n; i++) {
    const x = X[i * 3], y = X[i * 3 + 1], z = X[i * 3 + 2], k = 1 - (R[6] * x + R[7] * y + R[8] * z) * s / f, most = 5 * s, g = fitter.v[i] ** 0.5;
    off[i * 2] = g * Math.max(-most, Math.min(most, p[i * 2] - ((R[0] * x + R[1] * y + R[2] * z) * s + t[0]) / k));
    off[i * 2 + 1] = g * Math.max(-most, Math.min(most, p[i * 2 + 1] - ((R[3] * x + R[4] * y + R[5] * z) * s + t[1]) / k));
  }
  view.spreadTo(field.carry(off, 2, verts.shift, field.close), 2, 'shift');
  const kind = segmenter && person === null ? (x, y) => segmenter.kind(x, y) : () => [0, 0, 1, 0];
  light.read(still, pose, verts.out, view.nor, f, kind); if (!light.rows) return;
  if (segmenter && person === null) { // is anything worn round the eyes?
    let on = 0, all = 0; for (const e of field.eyes) for (let a = 0; a < 24; a++) { let most = 0; for (const r of [15, 19, 23, 27]) { const x = e[0] + 1.15 * r * Math.cos(a * 0.262), y = e[1] + r * Math.sin(a * 0.262), z = e[2] + 24, c = 1 - (R[6] * x + R[7] * y + R[8] * z) * s / f; most = Math.max(most, kind((s * (R[0] * x + R[1] * y + R[2] * z) + t[0]) / c / W + 0.5, (s * (R[3] * x + R[4] * y + R[5] * z) + t[1]) / c / H + 0.5)[0]); } all++; if (most > 0.4) on++; }
    glasses += 0.3 * (Math.min(1, on / all * 2.2) - glasses);
  }
  // Eyes are painted from the moments they're open and looking ahead, when the front of the eyeball shows a dark pupil.
  const score = (k) => weights[model.expressions.indexOf(k)], blink = (e) => {
    const c = field.eyes[e === 'L' ? 0 : 1], l = e === 'L' ? 0 : 1, shift = field.move(verts.local, l), x = c[0] + shift[0], y = c[1] + shift[1], z = c[2] + shift[2] + 14, k = 1 - (R[6] * x + R[7] * y + R[8] * z) * s / f;
    const dark = light.at(W / 2 + ((R[0] * x + R[1] * y + R[2] * z) * s + t[0]) / k, H / 2 - ((R[3] * x + R[4] * y + R[5] * z) * s + t[1]) / k), q = light.rows.map((v) => v[0] + 0.75 * v[3]), skin = q[0] * 0.3 + q[1] * 0.6 + q[2] * 0.1;
    return Math.max(0, 1 - 3 * Math.max(0, score(`eyeBlink_${e}`) - 0.12)) * Math.max(0, Math.min(1, (0.5 - dark / skin) / 0.15));
  }, open = weights[model.expressions.indexOf('jawOpen')] + weights[model.expressions.indexOf('mouthSmile_L')] * 0.7;
  const few = fitter.views.length < 4;
  // Hair, once the head is placed well enough to measure from.
  const hairy = segmenter && person === null; if (hairy) { hair.look(still, pose, f, segmenter, verts.out, light); if (hair.ready) { view.setHair(hair, STRANDS / 4); } }
  view.bake(pose, [W, H], f, { rate: (few ? 0.35 : 1) * Math.exp(-((speed / 30) ** 2)), hold: few ? 0.25 : 1, light: light.rows, skin: light.skin, lids: [blink('L'), blink('R')], lips: Math.max(0.03, 1 - 3 * open), glasses: glasses > 0.35, hair: hairy && hair.ready && Math.exp(-((speed / 25) ** 2)) });
}

function measure() { model.setIdentity(goal); const v = Float32Array.from(model.neutral, (x, i) => x + verts.localGoal[i]); error = shapeError(v, truth); model.setIdentity(shown); }
function madeUpFrame(dt) {
  clock += dt; const t = clock, grow = Math.min(1, t / 4);
  const R = euler(0.8 * grow * Math.sin(t * 0.7), 0.3 * grow * Math.sin(t * 0.43 + 1), 0.1 * Math.sin(t * 0.31));
  const p = person.look(R, f, 620, weights); if (fitter.pose) trust(fitter.pose, null);
  const pose = fitter.track(p, f, weights, dt); if (learn()) measure();
  const c = still.getContext('2d'); c.fillStyle = css('--pane'); c.fillRect(0, 0, W, H); c.drawImage(view.canvas, ...view.drawTruth(R, W, H, f, 620), 0, 0, W, H);
  if (clock - painted > 0.09) { painted = clock; paint = { p, pose, speed: 0 }; }
  return [p, R];
}

/* ---------- drawing ---------- */
function drawSeen(p, R) {
  const c = seen.getContext('2d'), w = (seen.width = W), h = (seen.height = H);
  if (mode === 'camera' || R) c.drawImage(still, 0, 0);  // the frame the landmarks belong to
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

let previous = 0, tick = 0;
function frame(now) {
  requestAnimationFrame(frame);
  const dt = Math.min(0.1, (now - previous) / 1000); previous = now;
  if (!view || parts.held || mode === 'idle' || mode === 'loading' || document.hidden) return;
  let sim; if (mode === 'camera') cameraFrame(now); else if (mode === 'made-up') sim = madeUpFrame(dt);
  const step = calm ? 1 : Math.min(1, dt * 7); let moved = 0;
  for (let k = 0; k < shown.length; k++) { const d = goal[k] - shown[k]; moved = Math.max(moved, Math.abs(d)); shown[k] += d * step; }
  if (moved > 0.002) { model.setIdentity(shown); settle = 40; }
  if (settle-- > 0) { const { local, localGoal, err, errGoal } = verts; for (let i = 0; i < local.length; i++) local[i] += step * (localGoal[i] - local[i]); for (let i = 0; i < err.length; i++) err[i] += step * (errGoal[i] - err[i]); view.spreadTo(err, 1, 'err'); }
  if (settle > 0 || mode !== 'frozen' || frame.mode !== mode) { model.setExpression(weights, verts.out); const { out, local } = verts; for (let i = 0; i < out.length; i++) out[i] += local[i]; view.setShape(out); }
  frame.mode = mode;
  if (paint && light) painting();
  glassesShown += Math.min(1, dt * 3) * ((glasses > 0.35 ? 1 : 0) - glassesShown); view.setGlasses(glassesShown);
  hairShown += Math.min(1, dt * 3) * ((hair.amount > 0.05 ? 1 : 0) - hairShown); view.showHair(hairShown);
  if (sim) drawSeen(...sim);
  if (spin && !drag) { clock += dt; view.offset[0] += (0.6 * Math.sin(clock * 0.7) - view.offset[0]) * Math.min(1, dt * 3); }   // sway, and stay where the face was seen
  view.draw(mode === 'frozen' || !fitter.pose ? [1, 0, 0, 0, 1, 0, 0, 0, 1] : fitter.pose.R);
  if (tick++ % 6 === 0) {
    drawMap();
    $('views').textContent = fitter.views.length; $('rms').textContent = fitter.rms ? `${fitter.rms.toFixed(1)} mm` : '–';
    $('err').textContent = error ? `${error.toFixed(1)} mm` : '–'; $('err-note').textContent = meanError ? `The average face is ${meanError.toFixed(1)} mm off` : '';
  }
}

/* ---------- controls ---------- */
const isDark = () => (root.dataset.theme ? root.dataset.theme === 'dark' : !matchMedia('(prefers-color-scheme: light)').matches);
function setStyle(s) { view?.setStyle(s, css('--accent'), isDark()); }
function pick(s) { document.querySelector(`[name=style][value=${s}]`).checked = true; setStyle(s); }
document.querySelectorAll('[name=style]').forEach((r) => r.addEventListener('change', () => setStyle(r.value)));
$('start').addEventListener('click', () => { person = null; startCamera(); });
$('made').addEventListener('click', startMadeUp); $('freeze').addEventListener('click', keep);
$('again').addEventListener('click', () => { if (mode === 'made-up' || (mode === 'frozen' && person)) startMadeUp(); else if (mode === 'camera') reset(); else startCamera(); });
$('leave').addEventListener('click', () => { run++; stopCamera(); setMode('idle'); say(''); });
$('eta').addEventListener('input', () => {
  const v = +$('eta').value; $('eta-out').textContent = (v * v).toFixed(v < 3 ? 1 : 0);
  if (fitter?.views.length) { fitter.eta = v * v; if (fitter.held) { fine.worker?.postMessage({ type: 'prior', prior: fine.prior() }); return; } goal = fitter.solve(); settled(); settle = 40; if (truth && person) measure(); }
});
const sized = new ResizeObserver(() => view?.resize());
function listen(head) {
  head.addEventListener('pointerdown', (e) => { drag = [e.clientX, e.clientY]; spin = 0; head.setPointerCapture(e.pointerId); });
  head.addEventListener('pointermove', (e) => { if (!drag || !view) return; view.offset[0] -= (e.clientX - drag[0]) * 0.008; view.offset[1] = Math.max(-1, Math.min(1, view.offset[1] + (e.clientY - drag[1]) * 0.008)); drag = [e.clientX, e.clientY]; });
  for (const t of ['pointerup', 'pointercancel']) head.addEventListener(t, () => { drag = null; });
  head.addEventListener('dblclick', () => { if (view) view.offset = [0, 0]; });
  head.addEventListener('keydown', (e) => { const d = { ArrowLeft: [0.15, 0], ArrowRight: [-0.15, 0], ArrowUp: [0, -0.1], ArrowDown: [0, 0.1] }[e.key]; if (d && view) { e.preventDefault(); spin = 0; view.offset[0] += d[0]; view.offset[1] = Math.max(-1, Math.min(1, view.offset[1] + d[1])); } });
  sized.disconnect(); sized.observe(head);
}
/** A canvas that has been given one kind of drawing can't change to another, so each try gets a new one. */
function freshHead() { const old = $('head'), c = old.cloneNode(); old.replaceWith(c); listen(c); return c; }
$('theme').addEventListener('click', () => {
  const dark = isDark();
  root.dataset.theme = dark ? 'light' : 'dark'; try { localStorage.setItem('theme', root.dataset.theme); } catch {}
  setStyle(document.querySelector('[name=style]:checked').value);
});
addEventListener('pagehide', stopCamera);
const rgb = (c) => `rgb(${c.map((v) => Math.round(v * 255)).join()})`; ['apart', 'error'].forEach((k, i) => { $(`${k}-scale`).style.background = `linear-gradient(90deg,${COLOURS[i].map(rgb).join()})`; });
$('apart-low').textContent = `−${MOST[0]}`; $('apart-high').textContent = `+${MOST[0]} mm`; $('error-high').textContent = `${MOST[1]}+ mm`;
requestAnimationFrame(frame);
window.demo = { source, get fitter() { return fitter; }, get view() { return view; }, get light() { return light; }, get hair() { return hair; }, get glasses() { return glasses; }, get segmenter() { return segmenter; }, get error() { return error; }, get meanError() { return meanError; }, get mode() { return mode; }, get detector() { return detector; }, fine, face() { model.setIdentity(goal); const v = Float32Array.from(model.neutral, (x, i) => x + verts.localGoal[i]); model.setIdentity(shown); return v; } };
