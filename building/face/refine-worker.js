// Runs refine.js away from the page, so the picture stays smooth while it works.
import { parseModel } from './model.js';
import { Habits, Refiner, flatten, ROUNDS } from './refine.js';
import { Contours, prober } from './contour.js';
import { Look } from './look.js';

let fit,
  edges,
  look,
  at,
  points,
  run = 0,
  busy = false;
const BOX = 256;
/** Is a point of the picture bare skin? From the same frame's sorted picture, see segment.js. */
const bare =
  ({ skin, crop: [x, y, w, h], W, H }) =>
  (px, py) => {
    const u = Math.round(((px / W + 0.5 - x) / w) * BOX),
      v = Math.round(((py / H + 0.5 - y) / h) * BOX);
    return u >= 0 && v >= 0 && u < BOX && v < BOX && skin[v * BOX + u] > 128;
  };
/** What is at a point of the picture, pixels from its centre, y up. */
const kinds =
  ({ kinds: c, crop: [x, y, w, h], W, H }) =>
  (px, py) => {
    const u = Math.round(((px / W + 0.5 - x) / w) * BOX),
      v = Math.round(((py / H + 0.5 - y) / h) * BOX);
    return u >= 0 && v >= 0 && u < BOX && v < BOX ? c[v * BOX + u] : -1;
  };
function send() {
  const {
      habits: { K },
      model: { nid },
      x,
      X0,
      n,
    } = fit,
    z = x.subarray(nid, K),
    soft = fit.bumps.spread(z, at, new Float32Array(at.length)),
    marks = fit.bumps.spread(z, X0, new Float64Array(n * 3));
  const err = fit.expect(points),
    message = {
      run,
      x: x.slice(),
      scale: fit.scale,
      soft,
      marks,
      err,
      views: fit.views.length,
      patches: fit.used || 0,
      left: fit.turnsLeft,
      last: ROUNDS,
      edges: null,
      gap: 0,
    };
  const shown = fit.views.map((v) => (v.probe ? edges.show(v) : null)),
    all = shown.flatMap((s) => s?.gaps || []).sort((a, b) => a - b);
  message.edges = shown.map((s) => s?.points);
  message.gap = all[all.length >> 1] || 0;
  postMessage(message, [soft.buffer, marks.buffer, err.buffer]);
}
function go() {
  if (busy) return;
  busy = true;
  const next = () => {
    const id = run;
    if (!fit.work()) {
      busy = false;
      return;
    }
    if (id === run) send();
    setTimeout(next, 0);
  };
  setTimeout(next, 0);
}
onmessage = ({ data: d }) => {
  if (d.type === 'start') {
    const model = parseModel(d.model);
    fit = new Refiner(model, d.marks, new Habits(d.habits));
    fit.tell = (doing) => postMessage({ run, doing, left: fit.turnsLeft, last: ROUNDS });
    at = d.at;
    points = d.points;
    postMessage({ ready: true });
  } else if (!fit) return;
  else if (d.type === 'reset') {
    fit.reset();
    fit.prior = d.prior;
    run = d.run;
  } else if (d.type === 'prior') {
    fit.prior = d.prior;
    if (fit.contours) {
      fit.turnsLeft = Math.max(fit.turnsLeft, 3);
      go();
    }
  } else if (d.type === 'view' && d.run === run) {
    const { grey, w, h, x, y, k, sigma } = d.skin,
      size = sigma / 2.6 / k,
      on = d.mask && bare(d.mask),
      kind = d.mask && kinds(d.mask);
    fit.add({
      p: d.p,
      w: d.w,
      f: d.f,
      keep: d.keep,
      skin: { data: flatten(grey, w, h, sigma), w, h, x, y, k },
      mask: on,
      box: [x, x + w / k, y - h / k, y],
      probe: d.mask && prober({ grey, w, h, x, y, k, kind, size }),
    });
    const view = fit.views[fit.views.length - 1];
    if (d.mask) {
      const place = (X, Y) => [x + X / k, y - Y / k]; // a pixel of the square, in the whole picture
      view.pic = {
        grey,
        n: w,
        h,
        k,
        cx: -x * k,
        cy: y * k,
        mask: (X, Y) => {
          const p = place(X, Y);
          return kind(...p) === 3 && on(...p);
        },
      };
    }
    fit.turnsLeft = 0;
  } else if (d.type === 'finish' && d.run === run) {
    edges ||= new Contours(fit.model, fit);
    fit.finish(edges, d.guess, d.from, (look ||= new Look(fit.model, fit, edges)));
    send();
    go();
  }
};
