"use strict";

/* Backward Factor Tracing: the circuit explorer.
 * A static page: reads models/index.json and one manifest.json per model, and crops factor
 * tiles out of one sprite sheet per tree node. A model appears here as soon as
 * docs/build_data.py has written its folder and listed it in the index.
 * The address keeps the place: explorer.html#<model>/<path>, e.g. #mlp_even_odd/1,0; a link
 * can point at one factor of that node with @<k>, e.g. #cnn_cifar/10@1. */

const state = {
  index: null,        // { models: [...] }
  model: null,        // the current manifest
  nodeById: null,     // id -> node
  pathMap: null,      // "0,1,.." -> node
  nodeIdx: null,      // the current node's id
  spot: null,         // a factor of the current node to point at, from a link (#model/path@k)
  sprites: new Map(), // url -> Promise<Image>
};

const $ = (sel) => document.querySelector(sel);
const el = (tag, cls, txt) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (txt != null) e.textContent = txt;
  return e;
};
const pathKey = (p) => (p || []).join(",");
const ACCENT = [79, 209, 197];

/* ── sprites and tiles ─────────────────────────────────────────────────── */

function loadSprite(node) {
  const url = `models/${state.model.id}/${node.sprite}`;
  if (!state.sprites.has(url)) {
    state.sprites.set(url, new Promise((res, rej) => {
      const im = new Image();
      im.onload = () => res(im);
      im.onerror = () => rej(new Error("sprite " + url));
      im.src = url;
    }));
  }
  return state.sprites.get(url);
}

function blank(w, h) {
  const dpr = window.devicePixelRatio || 1;
  const cv = document.createElement("canvas");
  cv.width = Math.round(w * dpr);
  cv.height = Math.round(h * dpr);
  cv.style.width = w + "px";
  cv.style.height = h + "px";
  const ctx = cv.getContext("2d");
  ctx.scale(dpr, dpr);
  return [cv, ctx];
}

// A sprite tile: column 0 is the weighted average, then the top stimuli, then (if the node
// has one) the pixels the factor listens to, which is tinted.
function makeTile(img, node, row, col, size, smooth, tint) {
  const [cv, ctx] = blank(size, size);
  if (!smooth) cv.classList.add("crisp");
  ctx.imageSmoothingEnabled = smooth;
  const t = node.tile;
  ctx.drawImage(img, col * t, row * t, t, t, 0, 0, size, size);
  if (tint) {
    ctx.globalCompositeOperation = "multiply";
    ctx.fillStyle = `rgb(${tint[0]},${tint[1]},${tint[2]})`;
    ctx.fillRect(0, 0, size, size);
    ctx.globalCompositeOperation = "source-over";
  }
  return cv;
}

// A factor's connections on a small layer: input units on the left, output units on the right.
function makeGraph(conn, w, h) {
  const [cv, ctx] = blank(w, h);
  const nOut = conn.length, nIn = conn[0].length;
  const pad = 7, xIn = pad, xOut = w - pad;
  const y = (i, n) => (n === 1 ? h / 2 : pad + (i * (h - 2 * pad)) / (n - 1));
  const inMass = new Array(nIn).fill(0), outMass = new Array(nOut).fill(0);
  let top = 0;
  conn.forEach((row) => row.forEach((v) => { if (v > top) top = v; }));
  top = top || 1;
  ctx.lineCap = "round";
  for (let i = 0; i < nOut; i++) {
    for (let j = 0; j < nIn; j++) {
      const v = conn[i][j] / top;
      inMass[j] += v; outMass[i] += v;
      if (v < 0.03) continue;
      ctx.strokeStyle = `rgba(${ACCENT[0]},${ACCENT[1]},${ACCENT[2]},${(0.15 + 0.85 * v).toFixed(3)})`;
      ctx.lineWidth = 0.5 + 2.2 * v;
      ctx.beginPath(); ctx.moveTo(xIn, y(j, nIn)); ctx.lineTo(xOut, y(i, nOut)); ctx.stroke();
    }
  }
  const r = Math.max(1.2, Math.min(3.2, (h - 2 * pad) / (2.4 * Math.max(nIn, nOut))));
  const dots = (mass, n, x) => {
    const m = Math.max.apply(null, mass) || 1;
    for (let i = 0; i < n; i++) {
      const v = mass[i] / m;
      ctx.fillStyle = v > 0.05
        ? `rgba(${ACCENT[0]},${ACCENT[1]},${ACCENT[2]},${(0.35 + 0.65 * v).toFixed(3)})`
        : "rgba(120,128,146,.55)";
      ctx.beginPath(); ctx.arc(x, y(i, n), r, 0, 2 * Math.PI); ctx.fill();
    }
  };
  dots(inMass, nIn, xIn);
  dots(outMass, nOut, xOut);
  return cv;
}

// The picture of a factor's connections, or null when the bundle stores none for this layer.
function connectionView(img, node, factor, size) {
  if (node.arbor_col != null) {
    return { canvas: makeTile(img, node, factor.k, node.arbor_col, size, false, ACCENT), caption: "pixels it reads" };
  }
  if (factor.conn) {
    return { canvas: makeGraph(factor.conn, Math.round(size * 1.6), size), caption: "connections" };
  }
  return null;
}

const isSmooth = () => state.model.image_kind === "rgb";

/* ── the tree ──────────────────────────────────────────────────────────── */

function chainTo(node) {           // [root, ..., node]
  const out = [];
  for (let d = 0; d <= node.path.length; d++) {
    const n = state.pathMap.get(pathKey(node.path.slice(0, d)));
    if (n) out.push(n);
  }
  return out;
}

const layerOfNode = (node) => state.model.layers.find((l) => l.idx === node.layer_idx);
const isInputLayer = (node) => node.layer_idx === state.model.layers[0].idx;

function layerLabel(layer) {
  if (layer.label) return layer.label;
  const layers = state.model.layers;
  if (layer.idx === layers[layers.length - 1].idx) return "output layer";
  if (layer.idx === layers[0].idx) return "first layer";
  return "layer " + (layers.indexOf(layer) + 1);
}

/* ── models and the address ────────────────────────────────────────────── */

function readHash() {
  const raw = decodeURIComponent(window.location.hash.replace(/^#/, ""));
  const [id, rest] = raw.split("/");
  const [path, k] = (rest || "").split("@");
  return { id: id || null, path: path || "", spot: k != null && k !== "" ? Number(k) : null };
}

function writeHash() {
  const node = state.nodeById.get(state.nodeIdx);
  const hash = "#" + state.model.id + (node.path.length ? "/" + pathKey(node.path) : "");
  if (window.location.hash !== hash) window.history.replaceState(null, "", hash);
}

async function loadIndex() {
  state.index = await (await fetch("models/index.json")).json();
  const nav = $("#modelNav");
  nav.innerHTML = "";
  if (state.index.models.length < 2) return;   // one model needs no switch
  state.index.models.forEach((m) => {
    const b = el("button", null, m.title);
    b.dataset.id = m.id;
    b.title = m.subtitle;
    b.onclick = () => selectModel(m.id);
    nav.appendChild(b);
  });
}

// The model's intro and the places worth opening first.
function renderIntro(manifest) {
  const box = $("#modelIntro");
  box.innerHTML = "";
  if (manifest.intro) box.appendChild(el("p", null, manifest.intro));
  if (manifest.start && manifest.start.length) {
    const list = el("div", "x-start");
    list.appendChild(el("span", "x-start-label", "Start here"));
    manifest.start.forEach((s) => {
      const a = el("a", null, s.text);
      a.href = "#" + manifest.id + "/" + pathKey(s.path) + (s.factor != null ? "@" + s.factor : "");
      list.appendChild(a);
    });
    box.appendChild(list);
  }
}

async function selectModel(id, path, spot) {
  const entry = state.index.models.find((m) => m.id === id) || state.index.models[0];
  const manifest = await (await fetch(entry.file)).json();
  state.model = manifest;
  state.nodeById = new Map(manifest.nodes.map((n) => [n.id, n]));
  state.pathMap = new Map(manifest.nodes.map((n) => [pathKey(n.path), n]));
  document.querySelectorAll("#modelNav button").forEach((b) =>
    b.classList.toggle("active", b.dataset.id === manifest.id));
  $("#modelTitle").textContent = manifest.title;
  $("#modelSub").textContent = manifest.subtitle + (manifest.meta.test_acc != null
    ? ` · ${(manifest.meta.test_acc * 100).toFixed(1)}% ${manifest.meta.acc_note || "test accuracy"}` : "");
  renderIntro(manifest);
  const story = $("#storyLink");
  story.classList.toggle("hidden", !manifest.story);
  if (manifest.story) story.href = manifest.story;
  $("#footMeta").textContent =
    `${manifest.meta.n_layers} layers · ${manifest.meta.n_nodes} traced nodes · ` +
    `${manifest.meta.n_stimuli.toLocaleString("en-US")} traced stimuli`;
  $("#layout").hidden = false;
  const start = path != null ? state.pathMap.get(path) : null;
  goTo(start ? start.id : manifest.root, true, start ? spot : null);
}

function goTo(nodeId, keepScroll, spot) {
  state.nodeIdx = nodeId;
  state.spot = spot != null ? spot : null;
  writeHash();
  render();
  if (!keepScroll && state.spot == null) window.scrollTo({ top: 0, behavior: "smooth" });
}

/* ── the network panel ─────────────────────────────────────────────────── */

async function renderNetwork() {
  const cur = state.nodeById.get(state.nodeIdx);
  const chain = chainTo(cur);
  const visited = new Map(chain.map((n) => [n.layer_idx, n]));
  const images = new Map();
  await Promise.all(chain.map(async (n) => images.set(n.id, await loadSprite(n))));
  if (state.nodeIdx !== cur.id) return;   // the reader moved on while the sprites loaded

  const stack = $("#netStack");
  stack.innerHTML = "";
  const layers = state.model.layers.slice().sort((a, b) => b.idx - a.idx); // output first
  layers.forEach((L, i) => {
    const node = visited.get(L.idx);
    const box = el("div", "layer " + (node ? "visited" : "dim"));
    if (node && node.id === cur.id) box.classList.add("current");
    box.appendChild(el("span", "layer-name", layerLabel(L)));
    box.appendChild(el("span", "layer-meta", `${L.type} · ${L.n_in} → ${L.size} units`));
    box.title = L.name;   // the module's name in the model
    if (node) { box.onclick = () => goTo(node.id); box.style.cursor = "pointer"; }
    stack.appendChild(box);

    // the connector to the layer below carries the factor that was followed
    if (i < layers.length - 1 && node) {
      const below = visited.get(layers[i + 1].idx);
      const conn = el("div", "connector");
      if (below) {
        conn.classList.add("active");
        const k = below.path[below.path.length - 1];
        conn.appendChild(makeTile(images.get(node.id), node, k, 0, 30, isSmooth()));
        const f = node.factors[k];
        conn.appendChild(el("span", "edge-label", f ? f.label : `factor ${k}`));
        conn.appendChild(el("span", "arrow", "↓"));
      }
      stack.appendChild(conn);
    }
  });

  const inp = el("div", "layer input dim");
  inp.appendChild(el("span", "layer-name", "input image"));
  inp.appendChild(el("span", "layer-meta", state.model.image_kind === "rgb" ? "3 channels" : "1 channel"));
  stack.appendChild(inp);
}

/* ── breadcrumb and node header ────────────────────────────────────────── */

function renderCrumbs() {
  const box = $("#crumbs");
  box.innerHTML = "";
  const cur = state.nodeById.get(state.nodeIdx);
  const chain = chainTo(cur);
  chain.forEach((n, i) => {
    if (i > 0) box.appendChild(el("span", "sep", "›"));
    let label = "output";
    if (i > 0) {
      const k = n.path[n.path.length - 1];
      const f = chain[i - 1].factors[k];
      label = f ? f.label : `factor ${k}`;
    }
    const c = el("span", "crumb" + (n.id === cur.id ? " here" : ""), label);
    if (n.id !== cur.id) c.onclick = () => goTo(n.id);
    box.appendChild(c);
  });
}

function renderNodeHead() {
  const head = $("#nodeHead");
  head.innerHTML = "";
  const cur = state.nodeById.get(state.nodeIdx);
  const L = layerOfNode(cur);
  const title = el("div");
  title.appendChild(el("div", "nh-title",
    `${cur.n_factors} factor${cur.n_factors > 1 ? "s" : ""} · ${layerLabel(L)}`));
  const where = cur.depth === 0
    ? "the factors of the network's output: pick one to trace it back"
    : `what the factor above splits into, one layer back · depth ${cur.depth} of ${state.model.depth}`;
  title.appendChild(el("div", "nh-sub", where));
  head.appendChild(title);
  head.appendChild(el("span", "tag", L.type));
  if (cur.depth === 0) head.appendChild(el("span", "tag gray", "root"));
}

/* ── factor cards ──────────────────────────────────────────────────────── */

function profileEl(factor) {
  const wrap = el("div", "profile");
  const labels = state.model.profile_labels;
  if (!factor.profile || !labels) return wrap;
  const total = factor.profile.reduce((a, b) => a + b, 0) || 1;
  factor.profile.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).slice(0, 4).forEach(([v, i]) => {
    if (v <= 0) return;
    const share = Math.round((v / total) * 100);
    const row = el("div", "row");
    row.appendChild(el("span", "plabel", labels[i]));
    const track = el("div", "ptrack");
    const fill = el("i"); fill.style.width = share + "%";
    track.appendChild(fill); row.appendChild(track);
    row.appendChild(el("span", "pval", share + "%"));
    wrap.appendChild(row);
  });
  return wrap;
}

function captioned(canvas, caption, cls) {
  const wrap = el("div", "thumb-wrap" + (cls ? " " + cls : ""));
  wrap.appendChild(canvas);
  wrap.appendChild(el("div", "thumb-cap", caption));
  return wrap;
}

async function renderFactors() {
  const cur = state.nodeById.get(state.nodeIdx);
  const img = await loadSprite(cur);
  if (state.nodeIdx !== cur.id) return;
  const grid = $("#factorGrid");
  grid.innerHTML = "";
  const smooth = isSmooth();

  cur.factors.forEach((f) => {
    const expandable = f.child != null;
    const card = el("div", "card " + (expandable ? "expandable" : "terminal"));
    if (state.spot === f.k) card.classList.add("spot");
    card.tabIndex = 0;

    const top = el("div", "card-top");
    top.appendChild(captioned(makeTile(img, cur, f.k, 0, 46, smooth), "weighted avg"));
    const view = connectionView(img, cur, f, 46);
    if (view) top.appendChild(captioned(view.canvas, view.caption, "conn"));

    const info = el("div", "card-info");
    info.appendChild(el("div", "flabel", f.label));
    const imp = el("div", "imp");
    imp.appendChild(el("span", null, "share"));
    const bar = el("div", "bar"); const bi = el("i");
    bi.style.width = Math.round(f.lam * 100) + "%"; bar.appendChild(bi);
    imp.appendChild(bar);
    imp.appendChild(el("span", null, Math.round(f.lam * 100) + "%"));
    info.appendChild(imp);
    info.appendChild(profileEl(f));
    top.appendChild(info);
    card.appendChild(top);

    // the images that load most on this factor
    const exWrap = el("div", "examples");
    const exHead = el("div", "ex-head");
    exHead.appendChild(el("div", "ex-label", "top stimuli"));
    const inspect = el("button", "ex-inspect", "⤢ inspect");
    inspect.title = "Look at this factor in detail";
    inspect.onclick = (ev) => { ev.stopPropagation(); openModal(cur, f); };
    exHead.appendChild(inspect);
    exWrap.appendChild(exHead);
    const exRow = el("div", "ex-row");
    for (let t = 0; t < Math.min(f.n_ex, 6); t++) exRow.appendChild(makeTile(img, cur, f.k, 1 + t, 62, smooth));
    exWrap.appendChild(exRow);
    card.appendChild(exWrap);

    const foot = el("div", "card-foot");
    const act = expandable ? () => goTo(f.child) : () => openModal(cur, f);
    if (expandable) {
      const child = state.nodeById.get(f.child);
      foot.appendChild(el("span", null,
        child.n_factors > 1 ? `splits into ${child.n_factors} factors` : "continues as 1 factor"));
      foot.appendChild(el("span", "go", `trace back to ${layerLabel(layerOfNode(child))} →`));
    } else {
      foot.appendChild(el("span", "leaf", isInputLayer(cur) ? "reads the input" : "not traced further"));
      foot.appendChild(el("span", "leaf", "◾ leaf"));
    }
    card.onclick = act;
    card.onkeydown = (ev) => { if (ev.key === "Enter") act(); };
    card.appendChild(foot);
    grid.appendChild(card);
  });
  const spotted = grid.querySelector(".card.spot");
  if (spotted) spotted.scrollIntoView({ behavior: "smooth", block: "center" });
}

function render() {
  renderCrumbs();
  renderNodeHead();
  renderNetwork();
  renderFactors();
}

/* ── modal ─────────────────────────────────────────────────────────────── */

async function openModal(node, factor) {
  const card = $("#modalCard");
  const img = await loadSprite(node);
  card.innerHTML = "";
  const smooth = isSmooth();

  const close = el("button", "m-close", "×");
  close.setAttribute("aria-label", "Close");
  close.onclick = closeModal; card.appendChild(close);

  card.appendChild(el("h3", null, factor.label));
  const L = layerOfNode(node);
  card.appendChild(el("div", "m-sub",
    `${layerLabel(L)} (${L.type}) · share ${Math.round(factor.lam * 100)}%` +
    (factor.child != null ? "" : (isInputLayer(node) ? " · reads the input" : " · not traced further"))));

  card.appendChild(el("div", "m-section-label", "top stimuli"));
  const exs = el("div", "m-examples");
  for (let t = 0; t < factor.n_ex; t++) exs.appendChild(makeTile(img, node, factor.k, 1 + t, 104, smooth));
  card.appendChild(exs);

  const body = el("div", "m-body");
  const left = el("div");
  left.appendChild(el("div", "m-section-label", "weighted average"));
  left.appendChild(makeTile(img, node, factor.k, 0, 116, smooth));
  body.appendChild(left);
  const view = connectionView(img, node, factor, 116);
  if (view) {
    const mid = el("div");
    mid.appendChild(el("div", "m-section-label", view.caption));
    mid.appendChild(view.canvas);
    body.appendChild(mid);
  }
  const right = el("div", "m-profile");
  right.appendChild(el("div", "m-section-label", "class profile"));
  right.appendChild(profileEl(factor));
  body.appendChild(right);
  card.appendChild(body);

  if (factor.child != null) {
    const child = state.nodeById.get(factor.child);
    const go = el("button", "m-go", `Trace back to ${layerLabel(layerOfNode(child))} →`);
    go.onclick = () => { closeModal(); goTo(factor.child); };
    card.appendChild(go);
  }
  $("#modal").classList.remove("hidden");
}
function closeModal() { $("#modal").classList.add("hidden"); }

/* ── wiring ────────────────────────────────────────────────────────────── */

function goUp() {
  const cur = state.nodeById.get(state.nodeIdx);
  if (cur.path.length === 0) return;
  const parent = state.pathMap.get(pathKey(cur.path.slice(0, -1)));
  if (parent) goTo(parent.id);
}

function wire() {
  $("#helpBtn").onclick = () => $("#help").classList.remove("hidden");
  $("#helpClose").onclick = () => $("#help").classList.add("hidden");
  $("#help").onclick = (e) => { if (e.target.id === "help") $("#help").classList.add("hidden"); };
  $("#modalBackdrop").onclick = closeModal;
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") { closeModal(); $("#help").classList.add("hidden"); }
    if (e.key === "Backspace" && $("#modal").classList.contains("hidden") && state.model) {
      e.preventDefault(); goUp();
    }
  });
  window.addEventListener("hashchange", () => {
    const h = readHash();
    if (!state.model || !h.id) return;
    if (h.id !== state.model.id) { selectModel(h.id, h.path, h.spot); return; }
    const node = state.pathMap.get(h.path);
    if (node && (node.id !== state.nodeIdx || h.spot != null)) goTo(node.id, false, h.spot);
  });
}

async function main() {
  wire();
  try {
    await loadIndex();
    const h = readHash();
    await selectModel(h.id || state.index.models[0].id, h.path, h.spot);
    $("#splash").classList.add("hidden");
  } catch (err) {
    const splash = $("#splash");
    splash.innerHTML = "";
    splash.appendChild(el("p", null,
      "The explorer's data could not be loaded (" + err.message + "). Open this page through a web " +
      "server (python -m http.server --directory docs), not as a file."));
    console.error(err);
  }
}
main();
