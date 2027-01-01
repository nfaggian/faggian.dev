// Runs refine.js away from the page, so the picture stays smooth while it works.
import { parseModel } from './model.js';
import { Habits, Refiner, flatten } from './refine.js';

let fit, at, points, run = 0, busy = false;
const BOX = 256;
/** Is a point of the picture bare skin? From the same frame's sorted picture, see segment.js. */
const bare = ({ skin, crop: [x, y, w, h], W, H }) => (px, py) => { const u = Math.round((px / W + 0.5 - x) / w * BOX), v = Math.round((py / H + 0.5 - y) / h * BOX); return u >= 0 && v >= 0 && u < BOX && v < BOX && skin[v * BOX + u] > 128; };
function send() {
  const { habits: { K }, model: { nid }, x, X0, n } = fit, z = x.subarray(nid, K), soft = fit.bumps.spread(z, at, new Float32Array(at.length)), marks = fit.bumps.spread(z, X0, new Float64Array(n * 3));
  const err = fit.expect(points), message = { run, x: x.slice(), soft, marks, err, views: fit.views.length, patches: fit.used || 0, left: fit.turnsLeft }; postMessage(message, [soft.buffer, marks.buffer, err.buffer]);
}
function go() { if (busy) return; busy = true; const next = () => { const id = run; if (!fit.work()) { busy = false; return; } if (id === run) send(); setTimeout(next, 0); }; setTimeout(next, 0); }
onmessage = ({ data: d }) => {
  if (d.type === 'start') { const model = parseModel(d.model); fit = new Refiner(model, d.marks, new Habits(d.habits)); at = d.at; points = d.points; postMessage({ ready: true }); }
  else if (!fit) return;
  else if (d.type === 'reset') { fit.reset(); fit.prior = d.prior; run = d.run; }
  else if (d.type === 'prior') { fit.prior = d.prior; if (fit.views.length) { fit.turnsLeft = Math.max(fit.turnsLeft, 3); go(); } }
  else if (d.type === 'view' && d.run === run) { const { grey, w, h, x, y, k, sigma } = d.skin; fit.add({ p: d.p, w: d.w, f: d.f, keep: d.keep, skin: { data: flatten(grey, w, h, sigma), w, h, x, y, k }, mask: d.mask && bare(d.mask) }); go(); }
};
