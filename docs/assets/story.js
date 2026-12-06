/* The story page: the canvas of the network figure, the scroll steps, and the panel under
 * the figure. What is drawn inside the figure is decided in net.js; this file turns the
 * reader's position and clicks into a view and hands it over. */
(function () {
  "use strict";

  const DATA_URL = "models/mlp_even_odd/walkthrough.json";
  const $ = function (sel, root) { return (root || document).querySelector(sel); };
  const reduced = !!(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);

  function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  }

  /* ── colors: the CSS variables are the single source ────────────────────── */

  function cssRgb(name) {
    const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    const h = v.replace("#", "");
    return [0, 2, 4].map(function (i) { return parseInt(h.slice(i, i + 2), 16); });
  }

  function palette() {
    return {
      bg: cssRgb("--bg"), cell: cssRgb("--bg-2"), line: cssRgb("--border-2"),
      text: cssRgb("--text"), muted: cssRgb("--muted"), faint: cssRgb("--faint"),
      wire: cssRgb("--wire"), even: cssRgb("--even"), odd: cssRgb("--odd"),
      zero: cssRgb("--zero"), four: cssRgb("--four"), cut: cssRgb("--cut"),
      font: getComputedStyle(document.body).fontFamily || "sans-serif",
    };
  }

  /* ── a canvas that shows the network ────────────────────────────────────── */

  function Figure(canvas, data) {
    const R = BFTNet.create(data, palette(), { still: reduced });
    const ctx = canvas.getContext("2d");
    const edges = document.createElement("canvas");   // the weights, redrawn only when they change
    const ectx = edges.getContext("2d");
    let raf = 0, last = 0, visible = true, cssWidth = 0;

    function render() {
      if (!canvas.width) return;
      const k = canvas.width / R.W;
      if (R.state.edgesDirty) {
        ectx.setTransform(1, 0, 0, 1, 0, 0);
        ectx.clearRect(0, 0, edges.width, edges.height);
        ectx.setTransform(k, 0, 0, k, 0, 0);
        R.drawEdges(ectx);
        R.state.edgesDirty = false;
      }
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(edges, 0, 0);
      ctx.setTransform(k, 0, 0, k, 0, 0);
      R.drawTop(ctx, cssWidth / R.W);
    }

    function resize() {
      const w = canvas.clientWidth;
      if (!w) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const pw = Math.round(w * dpr), ph = Math.round((pw * R.H) / R.W);
      if (canvas.width !== pw || canvas.height !== ph) {
        canvas.width = pw; canvas.height = ph;
        edges.width = pw; edges.height = ph;
        R.state.edgesDirty = true;
      }
      cssWidth = w;
      render();
    }

    function frame(now) {
      raf = 0;
      const dt = Math.min(60, Math.max(0, now - last));
      last = now;
      const moving = R.tick(dt);
      render();
      if (moving && visible) raf = requestAnimationFrame(frame);
    }

    function kick() {
      if (reduced) { render(); return; }
      if (!raf && visible) { last = performance.now(); raf = requestAnimationFrame(frame); }
    }

    if ("ResizeObserver" in window) new ResizeObserver(resize).observe(canvas);
    else window.addEventListener("resize", resize);
    if ("IntersectionObserver" in window) {
      new IntersectionObserver(function (entries) {
        visible = entries[0].isIntersecting;
        if (visible) kick();
      }).observe(canvas);
    }
    resize();

    return {
      R: R,
      isVisible: function () { return visible; },
      setView: function (view, instant) { R.setView(view, instant); kick(); },
    };
  }

  /* ── small images ───────────────────────────────────────────────────────── */

  // A 28 x 28 canvas of values (bytes, or floats in 0..1) in one color on black.
  function tile(values, rgb) {
    const side = Math.round(Math.sqrt(values.length));
    const c = document.createElement("canvas");
    c.width = side; c.height = side;
    const g = c.getContext("2d");
    const img = g.createImageData(side, side);
    const isBytes = values instanceof Uint8Array;
    for (let p = 0; p < values.length; p++) {
      const v = isBytes ? values[p] / 255 : values[p];
      img.data[p * 4] = rgb[0] * v;
      img.data[p * 4 + 1] = rgb[1] * v;
      img.data[p * 4 + 2] = rgb[2] * v;
      img.data[p * 4 + 3] = 255;
    }
    g.putImageData(img, 0, 0);
    return c;
  }

  const WHITE = [236, 238, 244];

  /* ── numbers in the text come from the data ─────────────────────────────── */

  function nearest(values, x) {
    let best = 0;
    for (let i = 1; i < values.length; i++) if (Math.abs(values[i] - x) < Math.abs(values[best] - x)) best = i;
    return best;
  }

  function fillNumbers(D, at) {
    const P = D.pruning;
    const pct = function (x) { return (100 * x).toFixed(0); };
    const values = {
      "cutpct": pct(P.fractions[at]),
    };
    document.querySelectorAll("[data-n]").forEach(function (node) {
      const v = values[node.getAttribute("data-n")];
      if (v != null) node.textContent = v;
    });
  }

  /* ── the walkthrough ────────────────────────────────────────────────────── */

  function walkthrough(D) {
    const fig = Figure($("#net"), D);
    const R = fig.R, M = R.model, P = D.pruning;
    const pal = palette();
    const colorOf = { even: pal.even, odd: pal.odd, zero: pal.zero, four: pal.four };
    const cssOf = { even: "var(--even)", odd: "var(--odd)", zero: "var(--zero)", four: "var(--four)", random: "var(--wire)" };
    const digitCss = { "0": "var(--zero)", "4": "var(--four)", "1": "var(--odd)", "3": "#f39aa6" };
    const digitKeys = D.digits.map(String);
    const at5 = nearest(P.fractions, 0.05);

    const S = {
      step: "run",
      example: M.examples[digitKeys[0]][0],
      auto: true,            // the digits play by themselves until one is clicked
      autoAt: 0,
      focusFactors: null,
      focusSplit: null,
      branch: "zero", leaf: 0, hold: false, pin: null,
      cut: { name: "zero", i: at5 },
      cutWhere: true,        // the figure shows where the removed connections start, until a digit is sent
    };

    function viewFor() {
      const cut = { name: S.cut.name, n: P.counts[S.cut.i], reveal: S.cutWhere };
      switch (S.step) {
        case "run": return { mode: "run", example: S.example };
        case "factors": return { mode: "factors", focus: S.focusFactors, example: S.example };
        case "split": return { mode: "split", focus: S.focusSplit };
        case "input": return { mode: "input", branch: S.branch, leaf: S.leaf };
        default: return { mode: "cut", example: S.example, cut: cut };
      }
    }

    function apply(instant) {
      fig.setView(viewFor(), instant);
      update();
    }

    /* panes, built once */
    const panel = $("#panel");
    panel.textContent = "";
    const panes = {};
    function pane(name) {
      const p = el("div", "pane");
      panes[name] = p;
      panel.appendChild(p);
      return p;
    }
    function title(parent, text, note) {
      const t = el("div", "pane-title", text);
      if (note) t.appendChild(el("b", null, note));
      parent.appendChild(t);
      return t;
    }

    // digits the reader can send through; returns a function that marks the chosen one
    function thumbs(parent, perDigit, small) {
      const box = el("div", "thumbs" + (small ? " small" : ""));
      const buttons = [];
      digitKeys.forEach(function (d) {
        const group = el("div", "group");
        M.examples[d].slice(0, perDigit).forEach(function (index) {
          const b = el("button", "thumb");
          b.type = "button";
          b.setAttribute("aria-label", "Send this " + d + " through the network");
          b.appendChild(tile(R.poolImage(index), WHITE));
          b.addEventListener("click", function () {
            S.auto = false;
            S.example = index;
            S.cutWhere = false;
            apply();
          });
          buttons.push([index, b]);
          group.appendChild(b);
        });
        box.appendChild(group);
      });
      parent.appendChild(box);
      return function mark() {
        buttons.forEach(function (pair) { pair[1].classList.toggle("on", pair[0] === S.example); });
      };
    }

    function verdictHtml(mask) {
      const res = R.run(S.example, mask);
      const said = res.probs[0] >= res.probs[1] ? 0 : 1;
      const digit = M.poolDigits[S.example];
      const right = said === digit % 2;
      return "This <b>" + digit + "</b> &rarr; the network says <b>" + M.outputs[said] + "</b> (" +
        Math.round(100 * res.probs[said]) + "%) <span class=\"" + (right ? "ok" : "bad") + "\">" +
        (right ? "correct" : "wrong") + "</span>";
    }

    // 1. run
    const paneRun = pane("run");
    title(paneRun, "Send a digit through", "images the network has not seen in training");
    const markRun = thumbs(paneRun, 6, false);
    const verdictRun = el("div", "verdict");
    paneRun.appendChild(verdictRun);

    // 2. and 3. factor cards
    function factorCard(parent, name, label, sub, onFocus) {
      const f = M.factors[name];
      const card = el("button", "fcard");
      card.type = "button";
      card.style.setProperty("--c", cssOf[name]);
      const head = el("div", "fcard-head");
      head.appendChild(el("span", "fcard-name", label));
      head.appendChild(el("span", "fcard-sub", sub));
      card.appendChild(head);
      const tiles = el("div", "tiles");
      f.sample.forEach(function (index) { tiles.appendChild(tile(R.poolImage(index), WHITE)); });
      card.appendChild(tiles);
      const prof = el("div", "profile");
      D.digits.forEach(function (d, i) {
        const cell = el("div", null, d + " · " + Math.round(100 * f.profile[i]) + "%");
        const bar = el("i");
        bar.style.setProperty("--v", Math.round(100 * f.profile[i]) + "%");
        bar.style.setProperty("--c", cssOf[name]);
        cell.appendChild(bar);
        prof.appendChild(cell);
      });
      card.appendChild(prof);
      card.addEventListener("mouseenter", function () { onFocus(name, false); });
      card.addEventListener("focus", function () { onFocus(name, false); });
      card.addEventListener("click", function () { onFocus(name, true); });
      parent.appendChild(card);
      return card;
    }

    function cardPane(name, heading, note, items, key) {
      const p = pane(name);
      title(p, heading, note);
      const box = el("div", "fcards");
      let pinned = null;
      const cards = {};
      items.forEach(function (item) {
        cards[item[0]] = factorCard(box, item[0], item[1], item[2], function (factor, click) {
          if (click) pinned = pinned === factor ? null : factor;
          S[key] = click ? pinned : factor;
          apply();
        });
      });
      box.addEventListener("mouseleave", function () { S[key] = pinned; apply(); });
      p.appendChild(box);
      return function mark() {
        box.classList.toggle("focused", !!S[key]);
        Object.keys(cards).forEach(function (n) { cards[n].classList.toggle("on", S[key] === n); });
      };
    }

    function mostly(name) {
      const f = M.factors[name];
      const parts = [];
      D.digits.forEach(function (d, i) { if (f.profile[i] > 0.2) parts.push(d + "s"); });
      return "its images: " + parts.join(" and ");
    }

    const markFactors = cardPane("factors", "The two factors at the output", "connections + the images that use them",
      [["even", "Factor A", mostly("even")], ["odd", "Factor B", mostly("odd")]], "focusFactors");
    const markSplit = cardPane("split", "The even factor, one layer back", "it splits in two",
      [["zero", "The 0 factor", mostly("zero")], ["four", "The 4 factor", mostly("four")]], "focusSplit");

    // 4. input-layer factors
    const paneInput = pane("input");
    title(paneInput, "The factors at the input", "the pixels each one listens to");
    const branches = el("div", "branches");
    const leafButtons = [];
    const branchButtons = {};
    [["zero", "0 branch"], ["four", "4 branch"]].forEach(function (item) {
      const name = item[0];
      const row = el("div", "branch");
      row.style.setProperty("--c", cssOf[name]);
      const head = el("button", "branch-name", item[1]);
      head.type = "button";
      head.title = "Show the whole branch";
      head.addEventListener("click", function () {
        const key = name + ":all";
        S.pin = S.pin === key ? null : key;
        S.hold = S.pin != null;
        S.branch = name; S.leaf = null;
        apply();
      });
      branchButtons[name] = head;
      row.appendChild(head);
      const leaves = el("div", "leaves");
      M.leaves[name].forEach(function (leaf, k) {
        const b = el("button", "leaf");
        b.type = "button";
        b.setAttribute("aria-label", "Input-layer factor " + (k + 1) + " of the " + item[1]);
        b.appendChild(tile(R.leafPixels(name, k), colorOf[name]));
        const choose = function () { S.hold = true; S.branch = name; S.leaf = k; apply(); };
        b.addEventListener("mouseenter", choose);
        b.addEventListener("focus", choose);
        b.addEventListener("click", function () {
          const key = name + ":" + k;
          S.pin = S.pin === key ? null : key;
          choose();
        });
        leafButtons.push([name, k, b]);
        leaves.appendChild(b);
      });
      row.appendChild(leaves);
      branches.appendChild(row);
    });
    branches.addEventListener("mouseleave", function () { if (S.pin == null) S.hold = false; });
    paneInput.appendChild(branches);
    const leafInfo = el("div", "leaf-info");
    paneInput.appendChild(leafInfo);

    // 5. deleting a circuit
    const paneCut = pane("cut");
    const controls = el("div", "cut-controls");
    const seg = el("div", "seg");
    const segButtons = {};
    [["zero", "0 circuit"], ["four", "4 circuit"], ["random", "random connections"]].forEach(function (item) {
      const b = el("button", null, item[1]);
      b.type = "button";
      b.style.setProperty("--c", item[0] === "random" ? "var(--wire)" : cssOf[item[0]]);
      b.addEventListener("click", function () {
        S.cut.name = item[0];
        S.cutWhere = true;
        S.example = tellingExample();
        apply();
      });
      segButtons[item[0]] = b;
      seg.appendChild(b);
    });
    controls.appendChild(seg);
    const slider = el("label", "slider");
    slider.appendChild(el("span", null, "removed"));
    const range = el("input");
    range.type = "range"; range.min = "0"; range.max = String(P.counts.length - 1); range.step = "1";
    range.value = String(S.cut.i);
    range.setAttribute("aria-label", "Share of the connections removed");
    range.addEventListener("input", function () { S.cut.i = Number(range.value); S.cutWhere = true; apply(); });
    slider.appendChild(range);
    const readout = el("output");
    slider.appendChild(readout);
    controls.appendChild(slider);
    paneCut.appendChild(controls);

    const body = el("div", "cut-body");
    const bars = el("div", "bars");
    const barRows = {};
    digitKeys.forEach(function (d) {
      const row = el("div", "bar-row");
      row.style.setProperty("--c", digitCss[d]);
      row.appendChild(el("span", "bar-digit", d));
      const track = el("div", "bar-track");
      const fill = el("i", "bar-fill");
      const base = el("b", "bar-base");
      base.style.left = "calc(" + (100 * P.baseline[d]).toFixed(2) + "% - 1px)";
      base.title = "before: " + (100 * P.baseline[d]).toFixed(1) + "%";
      track.appendChild(fill); track.appendChild(base);
      row.appendChild(track);
      const val = el("span", "bar-val");
      row.appendChild(val);
      barRows[d] = { fill: fill, val: val };
      bars.appendChild(row);
    });
    const barsNote = el("div", "bars-note", "share of each digit the network still gets right; the tick marks the intact network");
    bars.appendChild(barsNote);
    body.appendChild(bars);
    const side = el("div", "cut-side");
    title(side, "Send a digit through");
    const markCut = thumbs(side, 4, true);
    const verdictCut = el("div", "verdict");
    side.appendChild(verdictCut);
    body.appendChild(side);
    paneCut.appendChild(body);

    /* what changes when the state does */
    function update() {
      Object.keys(panes).forEach(function (n) { panes[n].classList.toggle("on", n === S.step); });
      $("#legend").classList.toggle("on", S.step === "factors" || S.step === "split" || S.step === "input");

      if (S.step === "run") {
        markRun();
        verdictRun.innerHTML = verdictHtml(null);
      } else if (S.step === "factors") {
        markFactors();
      } else if (S.step === "split") {
        markSplit();
      } else if (S.step === "input") {
        leafButtons.forEach(function (item) {
          item[2].classList.toggle("on", item[0] === S.branch && item[1] === S.leaf);
        });
        Object.keys(branchButtons).forEach(function (n) {
          branchButtons[n].classList.toggle("on", S.branch === n && S.leaf == null);
        });
        leafInfo.textContent = "";
        if (S.leaf != null) {
          const leaf = M.leaves[S.branch][S.leaf];
          leafInfo.appendChild(el("span", null, "images that use it"));
          const tiles = el("div", "tiles");
          leaf.sample.forEach(function (index) { tiles.appendChild(tile(R.poolImage(index), WHITE)); });
          leafInfo.appendChild(tiles);
        } else {
          leafInfo.appendChild(el("span", null, "All " + M.leaves[S.branch].length +
            " factors of the branch together: only their strongest connections are drawn."));
        }
      } else {
        Object.keys(segButtons).forEach(function (n) { segButtons[n].classList.toggle("on", n === S.cut.name); });
        range.value = String(S.cut.i);
        readout.textContent = Number((100 * P.fractions[S.cut.i]).toFixed(1)) + "%";
        digitKeys.forEach(function (d) {
          const before = P.baseline[d];
          const after = P.accuracy[S.cut.name][d][S.cut.i];
          const lost = 100 * (before - after);
          barRows[d].fill.style.width = (100 * after).toFixed(1) + "%";
          barRows[d].val.innerHTML = (100 * after).toFixed(1) + "% <em" + (lost >= 5 ? " class=\"hit\"" : "") + ">" +
            (lost >= 0.05 ? "−" : "+") + Math.abs(lost).toFixed(1) + "</em>";
        });
        markCut();
        verdictCut.innerHTML = verdictHtml(R.maskFor(S.cut.name, P.counts[S.cut.i]));
      }
    }

    /* steps */
    const steps = Array.prototype.slice.call(document.querySelectorAll("#steps .step"));
    const narrow = window.matchMedia("(max-width: 940px)");

    // An example of the removed circuit's digit that the damaged network now gets wrong, if any.
    function tellingExample() {
      const digit = S.cut.name === "four" ? "4" : "0";
      const mask = R.maskFor(S.cut.name, P.counts[S.cut.i]);
      const shown = M.examples[digit].slice(0, 4);
      for (let i = 0; i < shown.length; i++) {
        const res = R.run(shown[i], mask);
        if (res.probs[1] > res.probs[0]) return shown[i];
      }
      return shown[0];
    }

    function setStep(name, instant) {
      if (name === S.step && !instant) return;
      const before = S.step;
      S.step = name;
      steps.forEach(function (s) { s.classList.toggle("active", s.dataset.step === name); });
      if (name === "cut" && before !== "cut") {
        S.example = tellingExample();
        S.cutWhere = true;
      }
      apply(instant);
    }

    let ticking = false;
    function onScroll() {
      if (ticking) return;
      ticking = true;
      requestAnimationFrame(function () {
        ticking = false;
        const line = window.innerHeight * (narrow.matches ? 0.8 : 0.58);
        let active = steps[0];
        steps.forEach(function (s) { if (s.getBoundingClientRect().top < line) active = s; });
        setStep(active.dataset.step);
      });
    }
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("resize", onScroll);

    /* things that move by themselves until the reader takes over */
    const playlist = [];
    for (let k = 0; k < 6; k++) digitKeys.forEach(function (d) { playlist.push(M.examples[d][k]); });
    setInterval(function () {
      if (reduced || document.hidden || !fig.isVisible()) return;
      if (S.step === "run" && S.auto) {
        S.autoAt = (S.autoAt + 1) % playlist.length;
        S.example = playlist[S.autoAt];
        apply();
      } else if (S.step === "input" && !S.hold) {
        const n = M.leaves[S.branch].length;
        if (S.leaf == null) S.leaf = 0;
        else if (S.leaf + 1 < n) S.leaf += 1;
        else { S.branch = S.branch === "zero" ? "four" : "zero"; S.leaf = 0; }
        apply();
      }
    }, 1900);

    setStep("run", true);
    onScroll();
  }

  /* ── the hero: the same figure, playing the whole story in a loop ───────── */

  function hero(D) {
    const canvas = $("#heroNet");
    if (!canvas) return;
    const fig = Figure(canvas, D);
    const caption = $("#heroCaption");
    const R = fig.R, ex = R.model.examples;
    const cutN = D.pruning.counts[nearest(D.pruning.fractions, 0.05)];
    // the last scene sends through a 0 that the network gets wrong once the 0 circuit is removed
    const cutMask = R.maskFor("zero", cutN);
    const broken = ex["0"].find(function (index) {
      const res = R.run(index, cutMask);
      return res.probs[1] > res.probs[0];
    });
    const scenes = [
      [{ mode: "run", example: ex["0"][0] }, "A digit goes in, a decision comes out."],
      [{ mode: "run", example: ex["4"][0] }, "A digit goes in, a decision comes out."],
      [{ mode: "factors", focus: null, example: ex["4"][0] }, "Which connections made the decision?"],
      [{ mode: "split", focus: null }, "Traced one layer back, the even side splits in two."],
      [{ mode: "input", branch: "zero", leaf: 0 }, "One part listens to 0s…"],
      [{ mode: "input", branch: "four", leaf: 3 }, "…the other to 4s."],
      [{ mode: "cut", example: broken != null ? broken : ex["0"][0], cut: { name: "zero", n: cutN, reveal: true } },
        "Delete one part, and only its digit breaks."],
    ];
    let at = 0;
    function show(instant) {
      fig.setView(scenes[at][0], instant);
      caption.textContent = scenes[at][1];
    }
    show(true);
    if (reduced) return;
    setInterval(function () {
      if (document.hidden || !fig.isVisible()) return;
      at = (at + 1) % scenes.length;
      show(false);
    }, 2800);
  }

  /* ── the BibTeX entry: copy ─────────────────────────────────────────────── */

  const bibCopy = $("#bibCopy");
  if (bibCopy) {
    bibCopy.addEventListener("click", function () {
      const text = $("#bibtex").textContent;
      const done = function () {
        bibCopy.textContent = "Copied";
        setTimeout(function () { bibCopy.textContent = "Copy"; }, 1600);
      };
      if (navigator.clipboard && window.isSecureContext) navigator.clipboard.writeText(text).then(done);
      else {
        const range = document.createRange();
        range.selectNodeContents($("#bibtex"));
        const sel = window.getSelection();
        sel.removeAllRanges(); sel.addRange(range);
        if (document.execCommand && document.execCommand("copy")) done();
      }
    });
  }

  /* ── start ──────────────────────────────────────────────────────────────── */

  fetch(DATA_URL)
    .then(function (response) {
      if (!response.ok) throw new Error(response.status + " " + response.statusText);
      return response.json();
    })
    .then(function (D) {
      fillNumbers(D, nearest(D.pruning.fractions, 0.05));
      hero(D);
      walkthrough(D);
    })
    .catch(function (err) {
      const panel = $("#panel");
      panel.textContent = "";
      panel.appendChild(el("p", "loading",
        "The network could not be loaded (" + err.message + "). Open this page through a web server " +
        "(python -m http.server --directory docs), not as a file."));
      if (window.console) console.error(err);
    });
})();
