/* The network figure of the walkthrough: the whole 784-8-4-2 MLP drawn weight by weight,
 * with the factors that Backward Factor Tracing finds laid over it.
 *
 * No DOM in here. create(data, palette) returns a renderer that is given a 2D context to
 * draw into, so the same code runs in the page and in a test without a browser. The page
 * side (story.js) owns the canvas, the scroll steps and the panels.
 *
 * A view says what to show:
 *   { mode: "run" | "factors" | "split" | "input" | "cut",
 *     focus: factor name or null,            factors: even | odd, split: zero | four
 *     branch: "zero" | "four" | null,        input mode: one branch only
 *     leaf: index or null,                   input mode: one input-layer factor of the branch
 *     example: pool index,                   run and cut modes: the image sent through
 *     cut: { name, n, reveal } }             cut mode: ranking, weights removed, show where
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.BFTNet = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const W = 800, H = 450;
  const GRID = { x: 26, y: 117, cell: 8, n: 28 };
  const COL_X = [0, 452, 596, 722];
  const UNIT_R = [0, 12, 14, 16];
  const SPACING = [0, 46, 78, 120];
  const MID_Y = 229;
  const STROKE = 5;   // floats per stroke: r, g, b, alpha, width
  const TWEEN_MS = 600;   // a change of view eases in over this long
  const FLOW_SPEED = 70;  // layout pixels per second that the dots of a signal travel
  const FLOW_GAP = 17;    // layout pixels between two dots on the same weight
  const DASH = [5, 5];    // an inhibitory connection
  const UNIT = 12;    // floats per unit: two fills and a ring, rgba each

  /* ── decoding ───────────────────────────────────────────────────────────── */

  function bytes(b64) {
    if (typeof atob === "function") {
      const bin = atob(b64);
      const out = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
      return out;
    }
    return new Uint8Array(Buffer.from(b64, "base64"));
  }

  function floats(b64) {
    const b = bytes(b64);
    return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
  }

  function flat(matrix) {
    const rows = matrix.length, cols = matrix[0].length;
    const out = new Float32Array(rows * cols);
    for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) out[i * cols + j] = matrix[i][j];
    return out;
  }

  function maxOf(array) {
    let m = 0;
    for (let i = 0; i < array.length; i++) if (array[i] > m) m = array[i];
    return m;
  }

  // Seeded generator, for the one random ranking the page shows.
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function decode(D) {
    const sizes = D.net.sizes;
    const weights = D.net.weights.map(floats);
    const biases = D.net.biases.map(floats);
    const side = D.pool.side, npx = side * side;
    const pool = bytes(D.pool.images);

    const factors = {};
    Object.keys(D.factors).forEach(function (name) {
      const f = D.factors[name];
      factors[name] = {
        name: name, layer: f.layer, share: f.share, profile: f.profile,
        sample: f.sample, top: f.top, wavg: bytes(f.wavg),
        conn: flat(f.conn), inh: flat(f.inhibitory),
      };
    });

    // input-layer factors: the arbor mass each one puts on every first-layer weight
    const leaves = {};
    Object.keys(D.input_factors).forEach(function (branch) {
      leaves[branch] = D.input_factors[branch].map(function (f) {
        const q = bytes(f.conn_u8);
        const claim = new Float32Array(q.length);
        const scale = (f.conn_max / 255) * f.mass;
        for (let i = 0; i < q.length; i++) claim[i] = q[i] * scale;
        return {
          share: f.share, profile: f.profile, sample: f.sample, top: f.top,
          wavg: bytes(f.wavg), claim: claim, max: maxOf(claim),
        };
      });
    });
    const branchClaim = {};
    Object.keys(leaves).forEach(function (branch) {
      const total = new Float32Array(sizes[1] * sizes[0]);
      leaves[branch].forEach(function (leaf) {
        for (let i = 0; i < total.length; i++) total[i] += leaf.claim[i];
      });
      branchClaim[branch] = total;
    });

    // one random ranking of the first-layer weights, as long as the stored ones
    const nOrder = D.pruning.order.zero.length;
    const rand = mulberry32(20261119);
    const perm = new Int32Array(weights[0].length);
    for (let i = 0; i < perm.length; i++) perm[i] = i;
    for (let i = perm.length - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      const t = perm[i]; perm[i] = perm[j]; perm[j] = t;
    }
    const order = {
      zero: Int32Array.from(D.pruning.order.zero),
      four: Int32Array.from(D.pruning.order.four),
      random: perm.slice(0, nOrder),
    };

    return {
      sizes: sizes, weights: weights, biases: biases, side: side, npx: npx, pool: pool,
      poolDigits: D.pool.digits, digits: D.digits, outputs: D.outputs, examples: D.examples,
      unitOrder: D.net.unit_order, factors: factors, leaves: leaves, branchClaim: branchClaim,
      order: order, pruning: D.pruning, net: D.net,
    };
  }

  /* ── the model ──────────────────────────────────────────────────────────── */

  // Class probabilities and activations of one image; mask marks removed first-layer weights.
  function forward(M, x, mask) {
    const sizes = M.sizes;
    const acts = [x];
    let a = x;
    for (let l = 0; l < 3; l++) {
      const nIn = sizes[l], nOut = sizes[l + 1];
      const Wl = M.weights[l], bl = M.biases[l];
      const z = new Float32Array(nOut);
      for (let i = 0; i < nOut; i++) {
        let s = bl[i];
        const row = i * nIn;
        if (l === 0 && mask) {
          for (let j = 0; j < nIn; j++) if (!mask[row + j]) s += Wl[row + j] * a[j];
        } else {
          for (let j = 0; j < nIn; j++) s += Wl[row + j] * a[j];
        }
        z[i] = s;
      }
      if (l < 2) {
        for (let i = 0; i < nOut; i++) z[i] = 1 / (1 + Math.exp(-z[i]));
        acts.push(z);
        a = z;
      } else {
        const top = Math.max(z[0], z[1]);
        const e0 = Math.exp(z[0] - top), e1 = Math.exp(z[1] - top);
        acts.push(Float32Array.from([e0 / (e0 + e1), e1 / (e0 + e1)]));
      }
    }
    return { acts: acts, probs: acts[3] };
  }

  /* ── the renderer ───────────────────────────────────────────────────────── */

  function create(D, palette, options) {
    const M = decode(D);
    const P = palette;
    const opts = options || {};
    const sizes = M.sizes;
    const nEdges = [sizes[1] * sizes[0], sizes[2] * sizes[1], sizes[3] * sizes[2]];
    // Strokes per weight. A weight is one line from unit to unit, and every stroke of it lies on
    // that line and only fades or changes color, so nothing moves when the view changes. First
    // layer: the plain wire, and over it the color of whatever claims the weight (a factor, or
    // its removal). Small layers: the plain wire and one stroke (lane) per factor of the layer.
    const slots = [2, 3, 3];
    const LANE = { even: 0, odd: 1, zero: 0, four: 1 };
    const wmax = M.weights.map(function (w) {
      let m = 0;
      for (let i = 0; i < w.length; i++) if (Math.abs(w[i]) > m) m = Math.abs(w[i]);
      return m;
    });

    // 1. where everything sits
    const pos = [null, [], [], []];
    for (let l = 1; l <= 3; l++) {
      const n = sizes[l];
      for (let u = 0; u < n; u++) {
        const slot = l < 3 ? M.unitOrder[l - 1].indexOf(u) : u;
        pos[l][u] = { x: COL_X[l], y: MID_Y + (slot - (n - 1) / 2) * SPACING[l] };
      }
    }
    const geo = nEdges.map(function (n) { return new Float32Array(n * 4); });
    for (let i = 0; i < sizes[1]; i++) {
      for (let j = 0; j < sizes[0]; j++) {
        const o = (i * sizes[0] + j) * 4;
        geo[0][o] = GRID.x + ((j % GRID.n) + 0.5) * GRID.cell;
        geo[0][o + 1] = GRID.y + (Math.floor(j / GRID.n) + 0.5) * GRID.cell;
        geo[0][o + 2] = pos[1][i].x - UNIT_R[1];
        geo[0][o + 3] = pos[1][i].y;
      }
    }
    for (let l = 1; l <= 2; l++) {
      for (let i = 0; i < sizes[l + 1]; i++) {
        for (let j = 0; j < sizes[l]; j++) {
          const o = (i * sizes[l] + j) * 4;
          geo[l][o] = pos[l][j].x + UNIT_R[l];
          geo[l][o + 1] = pos[l][j].y;
          geo[l][o + 2] = pos[l + 1][i].x - UNIT_R[l + 1];
          geo[l][o + 3] = pos[l + 1][i].y;
        }
      }
    }

    // 2. what is drawn now (cur) and what it is heading for (tgt)
    const cur = [], tgt = [];
    for (let l = 0; l < 3; l++) {
      cur.push(new Float32Array(nEdges[l] * slots[l] * STROKE));
      tgt.push(new Float32Array(nEdges[l] * slots[l] * STROKE));
    }
    const unitCur = [null], unitTgt = [null];
    for (let l = 1; l <= 3; l++) {
      unitCur.push(new Float32Array(sizes[l] * UNIT));
      unitTgt.push(new Float32Array(sizes[l] * UNIT));
    }
    const gridCur = new Float32Array(M.npx * 3), gridTgt = new Float32Array(M.npx * 3);
    // what the change of view starts from, and how far it has come (1: arrived)
    const fromE = cur.map(function (a) { return new Float32Array(a.length); });
    const fromU = unitCur.map(function (a) { return a && new Float32Array(a.length); });
    const fromG = new Float32Array(gridCur.length);
    let tween = 1;
    // the moving dots: one stream per weight that carries a signal; the old ones fade out
    let streams = [], oldStreams = [], streamAge = 1e9;
    let clock = 0;
    let view = null;
    let started = false;
    const state = { result: null, edgesDirty: true, labels: {} };

    // scales shared by every view, so that focusing on one factor does not rescale the rest
    const F = M.factors;
    const claimMax = [
      Math.max(maxOf(M.branchClaim.zero), maxOf(M.branchClaim.four)),
      Math.max(maxOf(F.zero.conn), maxOf(F.four.conn), maxOf(F.zero.inh), maxOf(F.four.inh)),
      Math.max(maxOf(F.even.conn), maxOf(F.odd.conn), maxOf(F.even.inh), maxOf(F.odd.inh)),
    ];
    const colorOf = { even: P.even, odd: P.odd, zero: P.zero, four: P.four };

    // 3. the lanes of the small layers, fixed once: what a factor's stroke on a weight looks
    // like (excitatory solid, inhibitory dashed and lighter: the second half of the story).
    // A weight that both factors of a layer claim shows both on its one line: the narrower
    // stroke as a core inside the wider one, and two dashed strokes taking turns along it.
    const lanes = [null, {}, {}];
    const laneDash = [null], laneShift = [null], laneFirst = [null], laneShared = [null];
    [[1, ["zero", "four"]], [2, ["even", "odd"]]].forEach(function (item) {
      const l = item[0], n = nEdges[l];
      const dashed = new Uint8Array(n * 3), shift = new Uint8Array(n * 3);
      const first = new Uint8Array(n).fill(1), shared = new Uint8Array(n);
      item[1].forEach(function (name) {
        const f = F[name], top = claimMax[l];
        const alpha = new Float32Array(n), width = new Float32Array(n);
        for (let e = 0; e < n; e++) {
          const exc = f.conn[e] / top, inh = f.inh[e] / top;
          const s = Math.max(exc, inh);
          if (s < 0.08) continue;
          const isInh = inh > exc;
          alpha[e] = (0.3 + 0.7 * Math.sqrt(s)) * (isInh ? 0.6 : 1);
          width[e] = isInh ? 0.8 + 1.4 * s : 1 + 3.4 * s;
          dashed[e * 3 + 1 + LANE[name]] = isInh ? 1 : 0;
        }
        lanes[l][name] = { alpha: alpha, width: width };
      });
      const a = lanes[l][item[1][0]], b = lanes[l][item[1][1]];
      for (let e = 0; e < n; e++) {
        if (!(a.alpha[e] > 0 && b.alpha[e] > 0)) continue;
        shared[e] = 1;
        // the wider stroke is drawn first, the other one over it
        const over = a.width[e] < b.width[e] ? 1 : 2;
        const top = over === 1 ? a : b, under = over === 1 ? b : a;
        first[e] = 3 - over;
        if (dashed[e * 3 + 1] && dashed[e * 3 + 2]) shift[e * 3 + over] = DASH[0];
        else top.width[e] = Math.min(top.width[e], 0.55 * under.width[e]);
      }
      laneDash[l] = dashed; laneShift[l] = shift; laneFirst[l] = first; laneShared[l] = shared;
    });
    // the first layer's wires are drawn faint to strong, in an order that never changes
    const wireOrder = Array.from({ length: nEdges[0] }, function (_, e) { return e; })
      .sort(function (a, b) { return Math.abs(M.weights[0][a]) - Math.abs(M.weights[0][b]); });

    /* ── targets ──────────────────────────────────────────────────────────── */

    function put(array, index, rgb, alpha, width) {
      const o = index * STROKE;
      array[o] = rgb[0]; array[o + 1] = rgb[1]; array[o + 2] = rgb[2];
      array[o + 3] = alpha; array[o + 4] = width;
    }

    function wire(l, e) {
      const m = Math.abs(M.weights[l][e]) / wmax[l];
      if (l === 0) return [0.03 + 0.5 * Math.pow(m, 1.5), 0.6];
      return [0.22 + 0.5 * m, 0.7 + 2.4 * m];
    }

    // Every weight as a plain wire, dimmed per layer, with nothing laid over it.
    function wireAll(dim) {
      for (let l = 0; l < 3; l++) {
        const n = slots[l];
        for (let e = 0; e < nEdges[l]; e++) {
          const w = wire(l, e);
          put(tgt[l], e * n, P.wire, w[0] * dim[l], w[1]);
          for (let k = 1; k < n; k++) tgt[l][(e * n + k) * STROKE + 3] = 0;
        }
      }
    }

    // A factor's connections on a small layer, in its own stroke.
    function claimSmall(l, name, gain) {
      const lane = lanes[l][name], rgb = colorOf[name];
      for (let e = 0; e < nEdges[l]; e++) {
        if (lane.alpha[e] > 0) put(tgt[l], e * 3 + 1 + LANE[name], rgb, gain * lane.alpha[e], lane.width[e]);
      }
    }

    // After the claims on a small layer: the wire under a claim goes, the other wires step back.
    function dimUnclaimed(l) {
      for (let e = 0; e < nEdges[l]; e++) {
        const o = (e * 3) * STROKE;
        const claimed = tgt[l][o + STROKE + 3] > 0.02 || tgt[l][o + 2 * STROKE + 3] > 0.02;
        tgt[l][o + 3] = claimed ? 0 : tgt[l][o + 3] * 0.45;
      }
    }

    function unitFill(l, u, which, rgb, alpha) {
      const o = u * UNIT + which * 4;
      unitTgt[l][o] = rgb[0]; unitTgt[l][o + 1] = rgb[1]; unitTgt[l][o + 2] = rgb[2];
      unitTgt[l][o + 3] = alpha;
    }

    function resetUnits(ringAlpha) {
      for (let l = 1; l <= 3; l++) {
        for (let u = 0; u < sizes[l]; u++) {
          unitFill(l, u, 0, P.text, 0);
          unitFill(l, u, 1, P.text, 0);
          unitFill(l, u, 2, P.wire, ringAlpha[l]);
        }
      }
    }

    // Mass a factor puts on the units at both ends of a small layer; fills them in its color.
    function unitsFromClaim(l, name, which) {
      const f = F[name], rgb = colorOf[name];
      const nIn = sizes[l], nOut = sizes[l + 1];
      const inMass = new Float32Array(nIn), outMass = new Float32Array(nOut);
      for (let i = 0; i < nOut; i++) {
        for (let j = 0; j < nIn; j++) {
          inMass[j] += f.conn[i * nIn + j];
          outMass[i] += f.conn[i * nIn + j];
        }
      }
      const topIn = maxOf(inMass), topOut = maxOf(outMass);
      for (let j = 0; j < nIn; j++) {
        const s = inMass[j] / (topIn || 1);
        if (s > 0.2) { unitFill(l, j, which, rgb, 0.25 + 0.75 * s); unitFill(l, j, 2, rgb, 0.9); }
      }
      for (let i = 0; i < nOut; i++) {
        const s = outMass[i] / (topOut || 1);
        if (s > 0.2) {
          unitFill(l + 1, i, which, rgb, 0.25 + 0.75 * s);
          unitFill(l + 1, i, 2, rgb, 0.9);
        }
      }
    }

    function gridImage(image, rgb, strength) {
      for (let p = 0; p < M.npx; p++) {
        const v = (image[p] / 255) * strength;
        for (let c = 0; c < 3; c++) gridTgt[p * 3 + c] = P.cell[c] + (rgb[c] - P.cell[c]) * v;
      }
    }

    function poolImage(index) {
      return M.pool.subarray(index * M.npx, (index + 1) * M.npx);
    }

    function inputOf(index) {
      const img = poolImage(index);
      const x = new Float32Array(M.npx);
      for (let p = 0; p < M.npx; p++) x[p] = img[p] / 255;
      return x;
    }

    function maskFor(name, n) {
      const mask = new Uint8Array(nEdges[0]);
      const order = M.order[name];
      for (let i = 0; i < n && i < order.length; i++) mask[order[i]] = 1;
      return mask;
    }

    function targetRun(v, mask) {
      const res = forward(M, inputOf(v.example), mask);
      resetUnits([0, 0.75, 0.75, 0.75]);
      for (let l = 1; l <= 2; l++) {
        for (let u = 0; u < sizes[l]; u++) unitFill(l, u, 0, P.text, res.acts[l][u]);
      }
      unitFill(3, 0, 0, P.even, 0.12 + 0.88 * res.probs[0]);
      unitFill(3, 1, 0, P.odd, 0.12 + 0.88 * res.probs[1]);
      unitFill(3, 0, 2, P.even, 0.9);
      unitFill(3, 1, 2, P.odd, 0.9);
      gridImage(poolImage(v.example), P.text, 1);
      state.result = res;
    }

    // Input mode: the first-layer weights each branch (or one of its factors) claims.
    function targetInput(v) {
      const nIn = sizes[0], nOut = sizes[1];
      const names = v.branch ? [v.branch] : ["zero", "four"];
      const claims = names.map(function (name) {
        if (v.leaf != null && v.branch) {
          const leaf = M.leaves[name][v.leaf];
          return { rgb: colorOf[name], claim: leaf.claim, top: leaf.max, power: 0.6, floor: 0.03 };
        }
        // a whole branch claims many weights a little: only its strongest stand out
        return { rgb: colorOf[name], claim: M.branchClaim[name], top: claimMax[0], power: 1.5, floor: 0.1 };
      });
      const px = claims.map(function () { return new Float32Array(nIn); });
      const um = claims.map(function () { return new Float32Array(nOut); });
      for (let e = 0; e < nEdges[0]; e++) {
        let best = 0, s = 0;
        for (let c = 0; c < claims.length; c++) {
          const sc = claims[c].claim[e] / claims[c].top;
          px[c][e % nIn] += sc;
          um[c][Math.floor(e / nIn)] += sc;
          if (sc > s) { s = sc; best = c; }
        }
        if (s > claims[best].floor) {
          const alpha = Math.min(0.95, 0.1 + 0.9 * Math.pow(s, claims[best].power));
          put(tgt[0], e * 2 + 1, claims[best].rgb, alpha, 0.7 + 0.9 * s);
        }
      }
      // pixels: how much the claimed weights start there; units: how much arrives
      let topPx = 0, topUnit = 0;
      for (let c = 0; c < claims.length; c++) {
        topPx = Math.max(topPx, maxOf(px[c]));
        topUnit = Math.max(topUnit, maxOf(um[c]));
      }
      for (let p = 0; p < M.npx; p++) {
        let best = 0, s = 0;
        for (let c = 0; c < claims.length; c++) if (px[c][p] > s) { s = px[c][p]; best = c; }
        const t = Math.pow(s / (topPx || 1), claims[best].power > 1 ? 1.3 : 0.55);
        for (let k = 0; k < 3; k++) gridTgt[p * 3 + k] = P.cell[k] + (claims[best].rgb[k] - P.cell[k]) * t;
      }
      for (let u = 0; u < nOut; u++) {
        for (let c = 0; c < claims.length; c++) {
          const s = um[c][u] / (topUnit || 1);
          const which = claims.length === 2 ? c : 0;
          unitFill(1, u, which, claims[c].rgb, 0.95 * Math.pow(s, 1.6));
          if (s > 0.6) unitFill(1, u, 2, claims[c].rgb, 0.9);
        }
      }
    }

    function buildTarget(v) {
      const mode = v.mode;
      state.result = null;
      state.labels = { removed: 0 };
      if (mode === "run") {
        wireAll([1, 1, 1]);
        targetRun(v, null);
      } else if (mode === "cut") {
        wireAll([1, 1, 1]);
        const n = v.cut.n;
        const mask = maskFor(v.cut.name, n);
        const order = M.order[v.cut.name];
        for (let i = 0; i < n && i < order.length; i++) {
          tgt[0][order[i] * 2 * STROKE + 3] = 0;   // the weight itself is gone
          put(tgt[0], order[i] * 2 + 1, P.cut, v.cut.reveal ? 0.85 : 0.16, v.cut.reveal ? 1.1 : 0.6);
        }
        targetRun(v, mask);
        if (v.cut.reveal) {
          // where the removed weights start: removed weights per pixel, out of 8
          const count = new Uint8Array(M.npx);
          for (let i = 0; i < n && i < order.length; i++) count[order[i] % sizes[0]] += 51;
          gridImage(count, P.cut, 1);
        }
        state.labels.removed = n;
      } else if (mode === "factors") {
        wireAll([0.3, 0.3, 1]);
        resetUnits([0, 0.3, 0.6, 0.6]);
        const names = v.focus ? [v.focus] : ["even", "odd"];
        names.forEach(function (name) {
          claimSmall(2, name, 1);
          unitsFromClaim(2, name, 0);
        });
        dimUnclaimed(2);
        if (v.focus) gridImage(F[v.focus].wavg, colorOf[v.focus], 1);
        else gridImage(poolImage(v.example), P.text, 0.3);
      } else {
        // split and input: the even factor stays lit, the layer below is split
        wireAll(mode === "split" ? [0.3, 1, 1] : [0.1, 1, 1]);
        resetUnits(mode === "split" ? [0, 0.55, 0.5, 0.35] : [0, 0.5, 0.5, 0.35]);
        claimSmall(2, "even", 0.75);
        dimUnclaimed(2);
        unitsFromClaim(2, "even", 0);
        const only = mode === "split" ? v.focus : v.branch;
        const names = only ? [only] : ["zero", "four"];
        // the second hidden layer's unit takes the colors of what is traced through it
        for (let u = 0; u < sizes[2]; u++) { unitFill(2, u, 0, P.text, 0); unitFill(2, u, 1, P.text, 0); }
        names.forEach(function (name) {
          const which = names.length === 2 ? (name === "zero" ? 0 : 1) : 0;
          claimSmall(1, name, 1);
          unitsFromClaim(1, name, which);
        });
        dimUnclaimed(1);
        if (mode === "split") {
          const shown = only || "even";
          gridImage(F[shown].wavg, colorOf[shown], 1);
        } else {
          // the first hidden layer is filled from the first-layer claims instead
          for (let u = 0; u < sizes[1]; u++) {
            unitFill(1, u, 0, P.text, 0); unitFill(1, u, 1, P.text, 0); unitFill(1, u, 2, P.wire, 0.5);
          }
          targetInput(v);
        }
      }
    }

    /* ── the moving dots ─────────────────────────────────────────────────── */

    // A stream of dots along a weight; phase sets its dots off against another stream's.
    function stream(l, e, rgb, strength, back, phase) {
      const o = e * 4;
      const x0 = geo[l][o], y0 = geo[l][o + 1], x1 = geo[l][o + 2], y1 = geo[l][o + 3];
      return {
        x0: x0, y0: y0, x1: x1, y1: y1, len: Math.hypot(x1 - x0, y1 - y0) || 1,
        rgb: rgb, back: back, phase: phase || 0,
        alpha: 0.3 + 0.7 * strength, size: 0.9 + 1.5 * strength,
      };
    }

    // Forward (run and cut): the signals that actually flow for this image, weight times the
    // activity arriving on it, per layer the strongest ones down to a fifth of the largest.
    // Excitatory signals in white, inhibitory ones dimmer. Backward (the trace): along the
    // connections the shown factors claim, excitatory ones only, in the factor's color; on a
    // weight that two factors claim their dots take turns.
    function buildStreams(v) {
      const out = [];
      if (opts.still) return out;
      if (v.mode === "run" || v.mode === "cut") {
        if (!state.result) return out;
        const acts = state.result.acts;
        const mask = v.mode === "cut" ? maskFor(v.cut.name, v.cut.n) : null;
        const cap = [44, 16, 8];
        for (let l = 0; l < 3; l++) {
          const nIn = sizes[l];
          const signal = [];
          for (let e = 0; e < nEdges[l]; e++) {
            if (l === 0 && mask && mask[e]) continue;
            const c = M.weights[l][e] * acts[l][e % nIn];
            if (c !== 0) signal.push([Math.abs(c), e, c > 0]);
          }
          signal.sort(function (a, b) { return b[0] - a[0]; });
          const top = signal.length ? signal[0][0] : 1;
          for (let i = 0; i < cap[l] && i < signal.length && signal[i][0] >= 0.2 * top; i++) {
            const exc = signal[i][2], strength = signal[i][0] / top;
            out.push(stream(l, signal[i][1], exc ? P.text : P.muted, exc ? strength : 0.5 * strength, false));
          }
        }
        return out;
      }
      for (let l = 2; l >= 1; l--) {
        for (let e = 0; e < nEdges[l]; e++) {
          for (let s = 1; s <= 2; s++) {
            const index = e * 3 + s, o = index * STROKE;
            if (tgt[l][o + 3] < 0.5 || laneDash[l][index]) continue;
            const strength = Math.min(1, (tgt[l][o + 3] - 0.3) / 0.7);
            const phase = s === 2 && laneShared[l][e] ? FLOW_GAP / 2 : 0;
            out.push(stream(l, e, [tgt[l][o], tgt[l][o + 1], tgt[l][o + 2]], strength, true, phase));
          }
        }
      }
      if (v.mode === "input") {
        const lit = [];
        for (let e = 0; e < nEdges[0]; e++) {
          const a = tgt[0][(e * 2 + 1) * STROKE + 3];
          if (a > 0.45) lit.push([a, e]);
        }
        lit.sort(function (a, b) { return b[0] - a[0]; });
        for (let i = 0; i < 44 && i < lit.length; i++) {
          const o = (lit[i][1] * 2 + 1) * STROKE;
          out.push(stream(0, lit[i][1], [tgt[0][o], tgt[0][o + 1], tgt[0][o + 2]], 0.6 * lit[i][0], true));
        }
      }
      return out;
    }

    /* ── stepping ─────────────────────────────────────────────────────────── */

    // Before a change of view: whatever is invisible at the start takes its new color and width
    // at once, so that it fades in clean; whatever fades out keeps its old ones.
    function prepare(f, t, stride, alphaAt) {
      for (let o = 0; o < f.length; o += stride) {
        if (f[o + alphaAt] < 0.02) {
          for (let q = 0; q < stride; q++) if (q !== alphaAt) f[o + q] = t[o + q];
        } else if (t[o + alphaAt] < 0.02) {
          for (let q = 0; q < stride; q++) if (q !== alphaAt) t[o + q] = f[o + q];
        }
      }
    }

    function ease(x) {
      return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
    }

    function lerp(c, f, t, e) {
      for (let i = 0; i < c.length; i++) c[i] = f[i] + (t[i] - f[i]) * e;
    }

    function arrive() {
      for (let l = 0; l < 3; l++) cur[l].set(tgt[l]);
      for (let l = 1; l <= 3; l++) unitCur[l].set(unitTgt[l]);
      gridCur.set(gridTgt);
      tween = 1;
    }

    function setView(v, instant) {
      const previous = view;
      view = v;
      buildTarget(v);
      const next = buildStreams(v);
      if (instant || !started || opts.still) {
        arrive();
        streams = next; oldStreams = []; streamAge = 1e9;
        started = true;
      } else {
        // every change starts from what is on screen now, so an interrupted one stays smooth
        for (let l = 0; l < 3; l++) {
          fromE[l].set(cur[l]);
          prepare(fromE[l], tgt[l], STROKE, 3);
        }
        for (let l = 1; l <= 3; l++) {
          fromU[l].set(unitCur[l]);
          prepare(fromU[l], unitTgt[l], 4, 3);
        }
        fromG.set(gridCur);
        if (v.mode === "cut") flashCut(previous, v);
        tween = 0;
        oldStreams = streamAge < 250 ? oldStreams : streams;
        streams = next; streamAge = 0;
      }
      state.edgesDirty = true;
    }

    // Weights that have just been removed light up before they settle.
    function flashCut(previous, v) {
      const was = previous && previous.mode === "cut" && previous.cut.name === v.cut.name
        ? previous.cut.n : 0;
      const order = M.order[v.cut.name];
      for (let i = was; i < v.cut.n && i < order.length; i++) {
        put(fromE[0], order[i] * 2 + 1, P.cut, 1, 1.8);
      }
    }

    // Advance by dt milliseconds; returns whether anything is still moving.
    function tick(dt) {
      clock += dt;
      streamAge += dt;
      if (streamAge > 250) oldStreams = [];
      if (tween < 1) {
        tween = Math.min(1, tween + dt / TWEEN_MS);
        if (tween >= 1) arrive();
        else {
          const e = ease(tween);
          for (let l = 0; l < 3; l++) lerp(cur[l], fromE[l], tgt[l], e);
          for (let l = 1; l <= 3; l++) lerp(unitCur[l], fromU[l], unitTgt[l], e);
          lerp(gridCur, fromG, gridTgt, e);
        }
        state.edgesDirty = true;
        return true;
      }
      return streams.length > 0 || oldStreams.length > 0;
    }

    /* ── drawing ──────────────────────────────────────────────────────────── */

    function rgba(r, g, b, a) {
      return "rgba(" + (r | 0) + "," + (g | 0) + "," + (b | 0) + "," + (a < 0 ? 0 : a > 1 ? 1 : a).toFixed(3) + ")";
    }

    function line(ctx, c, o, x0, y0, x1, y1) {
      ctx.strokeStyle = rgba(c[o], c[o + 1], c[o + 2], c[o + 3]);
      ctx.lineWidth = c[o + 4];
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      ctx.stroke();
    }

    function drawEdges(ctx) {
      ctx.lineCap = "round";
      // first layer: the wires, then what is laid over them; both in an order that never changes
      const c0 = cur[0], g0 = geo[0];
      for (let i = 0; i < wireOrder.length; i++) {
        const e = wireOrder[i], o = (e * 2) * STROKE;
        if (c0[o + 3] >= 0.012) line(ctx, c0, o, g0[e * 4], g0[e * 4 + 1], g0[e * 4 + 2], g0[e * 4 + 3]);
      }
      for (let e = 0; e < nEdges[0]; e++) {
        const o = (e * 2 + 1) * STROKE;
        if (c0[o + 3] >= 0.012) line(ctx, c0, o, g0[e * 4], g0[e * 4 + 1], g0[e * 4 + 2], g0[e * 4 + 3]);
      }
      // small layers: per weight the wire and the two lanes, all on the same line
      for (let l = 1; l <= 2; l++) {
        const c = cur[l], g = geo[l];
        for (let e = 0; e < nEdges[l]; e++) {
          const first = laneFirst[l][e];
          for (let k = 0; k < 3; k++) {
            const s = k === 0 ? 0 : k === 1 ? first : 3 - first;
            const index = e * 3 + s, o = index * STROKE;
            if (c[o + 3] < 0.012) continue;
            ctx.setLineDash(laneDash[l][index] ? DASH : []);
            ctx.lineDashOffset = laneShift[l][index];
            line(ctx, c, o, g[e * 4], g[e * 4 + 1], g[e * 4 + 2], g[e * 4 + 3]);
          }
        }
      }
      ctx.setLineDash([]);
      ctx.lineDashOffset = 0;
    }

    // Every stream moves at the same speed with the same spacing, so the dots read as one flow;
    // they fade in and out near the ends of a weight, and a stream fades in or out with its view.
    function drawStreams(ctx, list, fade) {
      if (fade <= 0) return;
      const shift = (clock / 1000) * FLOW_SPEED;
      for (let i = 0; i < list.length; i++) {
        const s = list[i];
        for (let d = (shift + s.phase) % FLOW_GAP; d < s.len; d += FLOW_GAP) {
          const u = d / s.len;
          const env = Math.min(1, u / 0.1, (1 - u) / 0.1);
          if (env <= 0) continue;
          const at = s.back ? 1 - u : u;
          ctx.fillStyle = rgba(s.rgb[0], s.rgb[1], s.rgb[2], 0.85 * s.alpha * env * fade);
          ctx.beginPath();
          ctx.arc(s.x0 + (s.x1 - s.x0) * at, s.y0 + (s.y1 - s.y0) * at, s.size, 0, 2 * Math.PI);
          ctx.fill();
        }
      }
    }

    function drawParticles(ctx) {
      drawStreams(ctx, oldStreams, 1 - streamAge / 250);
      drawStreams(ctx, streams, Math.min(1, streamAge / 400));
    }

    function drawGrid(ctx) {
      const size = GRID.cell * GRID.n;
      ctx.fillStyle = rgba(P.cell[0], P.cell[1], P.cell[2], 1);
      ctx.fillRect(GRID.x, GRID.y, size, size);
      for (let p = 0; p < M.npx; p++) {
        const r = gridCur[p * 3], g = gridCur[p * 3 + 1], b = gridCur[p * 3 + 2];
        if (Math.abs(r - P.cell[0]) + Math.abs(g - P.cell[1]) + Math.abs(b - P.cell[2]) < 3) continue;
        ctx.fillStyle = rgba(r, g, b, 1);
        ctx.fillRect(GRID.x + (p % GRID.n) * GRID.cell, GRID.y + Math.floor(p / GRID.n) * GRID.cell,
          GRID.cell + 0.4, GRID.cell + 0.4);
      }
      ctx.strokeStyle = rgba(P.line[0], P.line[1], P.line[2], 1);
      ctx.lineWidth = 1;
      ctx.strokeRect(GRID.x - 0.5, GRID.y - 0.5, size + 1, size + 1);
    }

    function drawUnits(ctx) {
      for (let l = 1; l <= 3; l++) {
        const c = unitCur[l], r = UNIT_R[l];
        for (let u = 0; u < sizes[l]; u++) {
          const o = u * UNIT, x = pos[l][u].x, y = pos[l][u].y;
          ctx.fillStyle = rgba(P.bg[0], P.bg[1], P.bg[2], 1);
          ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.fill();
          // Two fills. Where two factors meet in a unit each has one half (the first the left
          // one); a fill that is alone has the whole unit. A fill gives up the other half as
          // the other fill comes in, so the change from whole to half is a fade as well: it is
          // drawn as a whole disc that thins out plus its own half that makes up the rest.
          for (let k = 0; k < 2; k++) {
            const q = o + k * 4, a = c[q + 3], other = c[o + (1 - k) * 4 + 3];
            if (a <= 0.02) continue;
            const whole = a * (1 - Math.min(1, other / 0.2));
            const half = 1 - (1 - a) / (1 - Math.min(whole, 0.999));
            if (whole > 0.004) {
              ctx.fillStyle = rgba(c[q], c[q + 1], c[q + 2], whole);
              ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.fill();
            }
            if (half > 0.004) {
              const from = k === 0 ? Math.PI / 2 : -Math.PI / 2;
              ctx.fillStyle = rgba(c[q], c[q + 1], c[q + 2], half);
              ctx.beginPath(); ctx.arc(x, y, r, from, from + Math.PI); ctx.fill();
            }
          }
          ctx.strokeStyle = rgba(c[o + 8], c[o + 9], c[o + 10], c[o + 11]);
          ctx.lineWidth = 1.5;
          ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.stroke();
        }
      }
    }

    function text(ctx, s, x, y, rgb, size, align, weight) {
      ctx.font = (weight || 500) + " " + size + "px " + P.font;
      ctx.textAlign = align || "center";
      ctx.textBaseline = "middle";
      ctx.fillStyle = rgba(rgb[0], rgb[1], rgb[2], 1);
      ctx.fillText(s, x, y);
    }

    // scale: canvas pixels per layout unit, so that small canvases keep readable labels
    function drawLabels(ctx, scale) {
      const fs = Math.min(22, Math.max(12, 10.5 / (scale || 1)));
      const gridMid = GRID.x + (GRID.cell * GRID.n) / 2;
      text(ctx, "input", gridMid, 22, P.muted, fs);
      text(ctx, "output", COL_X[3], 22, P.muted, fs);

      // the two outputs, with the network's answer when an image is sent through
      for (let u = 0; u < 2; u++) {
        const p = pos[3][u];
        const rgb = u === 0 ? P.even : P.odd;
        const below = u === 0 ? -1 : 1;
        text(ctx, M.outputs[u], p.x, p.y + below * (UNIT_R[3] + 6 + fs / 2), rgb, fs, "center", 650);
        if (state.result) {
          const pct = Math.round(100 * state.result.probs[u]) + "%";
          text(ctx, pct, p.x, p.y + below * (UNIT_R[3] + 8 + 1.55 * fs), P.muted, fs * 0.9);
        }
      }

      // the share of the first layer's connections that is removed
      if (state.labels.removed) {
        const share = Number(((100 * state.labels.removed) / nEdges[0]).toFixed(1));
        const mid0 = (GRID.x + GRID.cell * GRID.n + COL_X[1]) / 2;
        text(ctx, share + "% of these connections removed", mid0, H - 16, P.cut, fs, "center", 600);
      }
    }

    function drawTop(ctx, scale) {
      drawParticles(ctx);
      drawGrid(ctx);
      drawUnits(ctx);
      drawLabels(ctx, scale);
    }

    function draw(ctx, scale) {
      drawEdges(ctx);
      drawTop(ctx, scale);
      state.edgesDirty = false;
    }

    /* ── images for the panels ────────────────────────────────────────────── */

    // Pixels an input-layer factor listens to: its claimed weights summed over the 8 units, 0..1.
    function leafPixels(branch, k) {
      const claim = M.leaves[branch][k].claim, nIn = sizes[0];
      const px = new Float32Array(nIn);
      for (let e = 0; e < claim.length; e++) px[e % nIn] += claim[e];
      const top = maxOf(px) || 1;
      for (let p = 0; p < nIn; p++) px[p] = Math.pow(px[p] / top, 0.55);
      return px;
    }

    return {
      W: W, H: H, model: M, state: state,
      setView: setView, tick: tick, draw: draw, drawEdges: drawEdges, drawTop: drawTop,
      poolImage: poolImage, leafPixels: leafPixels, maskFor: maskFor,
      run: function (index, mask) { return forward(M, inputOf(index), mask || null); },
      view: function () { return view; },
    };
  }

  return { create: create, decode: decode, forward: forward, W: W, H: H };
});
