# Website

The project site: a story page that introduces Backward Factor Tracing for a general audience and walks through one circuit of the even/odd MLP, and the circuit explorer. It is a static site (plain HTML, CSS and JavaScript, no build step, no dependencies, no external requests), served from this folder by GitHub Pages ("deploy from a branch", folder `/docs`). The story page links to the explorer, which shows the circuit trees of all five models of the paper.

```
docs/
├── index.html             the story: intro, the idea, the scroll-driven walkthrough
├── explorer.html          the circuit explorer
├── assets/
│   ├── site.css           tokens and chrome shared by both pages
│   ├── favicon.svg, favicon-32.png, apple-touch-icon.png, preview.png   icons and the link preview
│   ├── net.js             the network figure (every weight, factors, removed weights); no DOM
│   ├── story.js, .css     scroll steps, the panel under the figure, the hero
│   └── explorer.js, .css  the factor tree
├── models/
│   ├── index.json         the models the explorer lists
│   └── <model>/           manifest.json + sprites/ (explorer), walkthrough.json (story)
├── build_data.py          explorer data, from the circuits bundles
└── build_walkthrough.py   walkthrough data, from the model and its cached tree
```

## Links and placeholders

The site is served at <https://johannesbertram.github.io/Backward-Factor-Tracing/> (GitHub Pages, from the `docs/` folder of the main branch); the link preview (`og:image`, `twitter:image`) carries that address. One placeholder is left, marked `TODO` in `index.html`: the arXiv link (the "Paper on arXiv" button near the top, and the paper title and button of the "Paper and code" section; they are shown but do nothing until the paper is online).

`assets/preview.png` (1200 × 630: title, paper, authors and the network figure at the split step) and the PNG icons were drawn once from `net.js` and the logo; redraw them if the figure or the logo changes.

## Viewing it locally

The pages fetch JSON, so they need a web server, not `file://`:

```bash
python -m http.server 8000 --directory docs
# then open http://localhost:8000/
```

On a remote machine, forward the port first (`ssh -L 8000:localhost:8000 <host>`, or the Ports tab of VS Code).

Browsers keep scripts and style sheets from this server for hours and a plain reload does not fetch them again, so an edit can seem to have no effect. The pages therefore load them with a version (`assets/net.js?v=4`): raise the number in `index.html` and `explorer.html` when a script or style sheet changes, or reload with the cache bypassed (Ctrl+Shift+R).

## The walkthrough

`index.html` follows one path of the 784-8-4-2 even/odd MLP: the two output factors, the even factor traced back into a 0 and a 4 factor, their input-layer factors, and what removing one sub-circuit's first-layer weights does to each digit. The page runs the network itself (the weights are in `walkthrough.json`), so the digit sent through and the answer of the damaged network are computed live; the per-digit accuracies are computed on the test set by `build_walkthrough.py`.

```bash
python docs/build_walkthrough.py
```

This needs the trained model (`data/models/`), the cached tree of the even/odd MLP (`data/cache/`, written by `python scripts/run_experiment.py mlp_even_odd --stages model,collect,trace`) and MNIST, so it runs where the experiments run. The script takes the cached tree that the committed circuits bundle was exported from, so the story page and the explorer show the same factors. A sub-circuit's first-layer weights are ranked as in `scripts/appendix/subcircuit_prune_mlp.py` ("factor_own": the arbor mass that the factors labeled with the digit reconstruct on each weight, excitatory and inhibitory); the script prints its accuracy drops next to the stored results of that experiment, which it reproduces.

## The explorer

```bash
python docs/build_data.py              # every model in SHOWN, and models/index.json
python docs/build_data.py cnn_cifar    # one model only, without rewriting the index
```

Only the committed bundles in `figures/figdata/` are needed. The explorer lists the models of `SHOWN` in `build_data.py` (all five experiments, described in `MODELS`) and shows a model switch for them. `MODELS` also gives each model a readable name per traced layer, a short intro, a few "start here" links into its tree (a node's path and optionally one of its factors, which the page outlines: `explorer.html#cnn_cifar/10@1`), and the accuracy where the bundle stores none (the seed-0 test accuracies of the digit MLP, the ViT and the CNN, measured once on their full test sets, and the paper's ImageNet top-1 of the pretrained SqueezeNet). Per factor the explorer shows the weighted-average image, the top stimuli, the class profile, and its connections where the bundle stores them: a graph for a small fully connected layer, the pixels it reads for a layer on the image. A page address keeps the place in the tree (`explorer.html#mlp_even_odd/1,0`).

A walkthrough for another model would be its own `build_walkthrough` output and its own steps in `story.js`; `net.js` draws fully connected networks of this size only.
