"""Collecting a model's layer weights and inputs for a set of stimuli.

collect() is the only code that touches the torch model on the way to a trace: it runs a loader
through the model once and returns, per traced layer, the weight and the input that layer
received.

Paper: the weights W^l and layer inputs a^{l-1}_s of Sec. 2.1, for the stimulus population of
App. C.3 (correctly classified stimuli). Biases are not collected: they are not weight-activation
products (Sec. 2.1, footnote). An attention module gives the value projection W_V with the
head-averaged attention row of the read-out token (App. B.7), and its output projection W_O as an
fc record (the TinyViT layers of App. C.2). BFT assumes a sequential chain of layers (App. C.2,
SqueezeNet): the chain check enforces it.
"""

import warnings

import torch
import torch.nn as nn

from ..types import Activations, LayerRecord

_TRACED = (nn.Linear, nn.Conv2d, nn.MultiheadAttention)


def collect(
    model,
    loader,
    *,
    layers=None,
    only_correct=True,
    label_transform=None,
    token=0,
    device=None,
    store_outputs=False,
    check_chain=True,
):
    """Run the loader through the model once; return each traced layer's weight and input.

    Parameters
    ----------
    model : nn.Module, a classifier returning (B, C) class scores or a tuple starting with them
    loader : iterable of (x, y) batches, in a fixed order
    layers : None, list of str, or callable(name, module) -> bool
        Which modules are traced. None: every Linear, Conv2d and MultiheadAttention that runs.
        A list names the modules, in execution order.
    only_correct : bool, keep only stimuli whose predicted class equals the target
    label_transform : callable or None, maps the loader's labels to the model's targets
    token : int, for a module input of shape (B, T, d) the token row that is traced
    device : torch device, default the device of the model's first parameter
    store_outputs : bool, also store each record's output
    check_chain : bool, verify on the first two stimuli that the traced layers form a chain

    Returns
    -------
    Activations
        One record per Linear and Conv2d, two per MultiheadAttention ('<name>:V' of kind attn,
        '<name>:O' of kind fc), in execution order, for the N kept stimuli.

    Assumes
    -------
    The loader yields the same batches in the same order on every pass; the traced path is a
    chain of the three supported module types (only checked when check_chain is on).

    Notes
    -----
    Everything is held in memory: every record's input for every kept stimulus.
    """
    # 1. the modules to trace, each with hooks that capture its input and output
    if device is None:
        device = next(model.parameters()).device
    modules, explicit = _resolve_layers(model, layers)
    call_order = []
    taps = [_Tap(name, mod, token, store_outputs, call_order) for name, mod in modules.items()]
    kept = {"images": [], "targets": [], "labels_raw": [], "confidences": [], "index": []}
    n_seen = 0
    was_training = model.training
    model.eval()

    # 2. run the loader; per batch keep the rows that pass the correctness check
    try:
        for tap in taps:
            tap.attach()
        with torch.no_grad():
            for x, y_raw in loader:
                x, y_raw = x.to(device), y_raw.to(device)
                if check_chain and n_seen == 0:
                    _check_chain(model, modules, x)
                for tap in taps:
                    tap.reset()
                out = model(x)
                y = label_transform(y_raw) if label_transform is not None else y_raw
                confidence, predicted = _confidence(out)
                ok = torch.arange(len(y), device=y.device)
                # App. C.3: activations are collected from correctly classified samples
                if only_correct:
                    ok = (predicted == y).nonzero(as_tuple=True)[0]
                first = n_seen
                n_seen += len(y)
                if len(ok) == 0:
                    continue
                kept["images"].append(x[ok].cpu())
                kept["targets"].append(y[ok].cpu())
                kept["labels_raw"].append(y_raw[ok].cpu())
                kept["confidences"].append(confidence[ok].cpu())
                kept["index"].append((first + ok).cpu())
                for tap in taps:
                    tap.keep(ok)
    finally:
        for tap in taps:
            tap.detach()
        model.train(was_training)

    # 3. the traced modules in execution order
    if not kept["index"]:
        raise ValueError("no stimulus was kept; with only_correct=True none is classified right")
    ran = _execution_order(list(modules), call_order, explicit)
    by_name = {tap.name: tap for tap in taps}

    # 4. the records and the stimuli they are aligned to
    records = []
    for name in ran:
        records += by_name[name].records()
    return Activations(
        layers=records,
        images=torch.cat(kept["images"]).numpy(),
        targets=torch.cat(kept["targets"]).numpy(),
        labels_raw=torch.cat(kept["labels_raw"]).numpy(),
        confidences=torch.cat(kept["confidences"]).numpy(),
        index=torch.cat(kept["index"]).numpy(),
    )


# ── which modules ─────────────────────────────────────────────────────────────


def _resolve_layers(model, layers):
    """The modules to trace by name, and whether the caller named them explicitly.

    Parameters
    ----------
    model : nn.Module
    layers : None, list of str, or callable(name, module) -> bool

    Returns
    -------
    modules : dict name -> module, in registration order (None, callable) or the given order
    explicit : bool, True when layers was a list of names
    """
    named = dict(model.named_modules())
    explicit = not (layers is None or callable(layers))
    if explicit:
        modules = {}
        for name in layers:
            if name not in named:
                raise ValueError(f"layer {name!r} is not a module of the model")
            modules[name] = named[name]
    else:
        # an attention module applies its output projection functionally, so that Linear
        # never runs as a module; it is traced through its parent instead
        inside_attention = tuple(
            name + "." for name, mod in named.items() if isinstance(mod, nn.MultiheadAttention)
        )
        modules = {}
        for name, mod in named.items():
            if not isinstance(mod, _TRACED) or name.startswith(inside_attention):
                continue
            if layers is None or layers(name, mod):
                modules[name] = mod
    for name, mod in modules.items():
        _check_supported(name, mod)
    return modules, explicit


def _check_supported(name, mod):
    """Raise ValueError when a module cannot be traced, naming it."""
    if not isinstance(mod, _TRACED):
        raise ValueError(
            f"layer {name!r} is a {type(mod).__name__}; only Linear, Conv2d and "
            "MultiheadAttention are traced"
        )
    if isinstance(mod, nn.Conv2d):
        if mod.groups != 1:
            raise ValueError(f"layer {name!r}: grouped convolutions are not traced")
        if mod.padding_mode != "zeros":
            raise ValueError(f"layer {name!r}: padding_mode {mod.padding_mode!r} is not traced")
    if isinstance(mod, nn.MultiheadAttention):
        if not mod.batch_first:
            raise ValueError(f"layer {name!r}: only batch_first attention is traced")
        if mod.in_proj_weight is None:
            raise ValueError(f"layer {name!r}: separate query/key/value widths are not traced")


def _execution_order(names, call_order, explicit):
    """The traced module names in the order they first ran.

    Parameters
    ----------
    names : list of str, the modules that were hooked
    call_order : list of str, the names in order of their first call
    explicit : bool, whether the caller named the modules

    Returns
    -------
    list of str; modules that never ran are dropped unless they were named explicitly.
    """
    if not explicit:
        return list(call_order)
    never = [name for name in names if name not in call_order]
    if never:
        raise ValueError(f"layers {never} were never called in the forward pass")
    if names != call_order:
        raise ValueError(
            f"layers must be named in execution order: got {names}, they run as {call_order}"
        )
    return names


def _conv_geometry(mod):
    """Stride, padding and dilation of a Conv2d as integer pairs."""
    padding = mod.padding
    if padding == "valid":
        padding = (0, 0)
    if padding == "same":
        total = [d * (k - 1) for d, k in zip(mod.dilation, mod.kernel_size)]
        if any(t % 2 for t in total):
            raise ValueError("'same' padding with an even kernel pads unevenly; not traced")
        padding = tuple(t // 2 for t in total)
    return {
        "stride": tuple(int(s) for s in mod.stride),
        "padding": tuple(int(p) for p in padding),
        "dilation": tuple(int(d) for d in mod.dilation),
    }


# ── what one module contributes ───────────────────────────────────────────────


class _Tap:
    """Forward hooks on one traced module: what it received and returned, kept over batches."""

    def __init__(self, name, module, token, store_outputs, call_order):
        self.name = name
        self.module = module
        self.token = token
        self.store_outputs = store_outputs
        self.call_order = call_order  # shared: names in order of their first call
        self.calls = 0  # calls in the current forward pass
        self.batch = None  # tensors captured in the current forward pass
        self.token_row = None  # the token row a Linear input was cut to, if any
        self.parts = {}  # key -> list of kept rows, one entry per batch
        self._handles = []

    def attach(self):
        """Register the hooks."""
        if isinstance(self.module, nn.MultiheadAttention):
            pre = self.module.register_forward_pre_hook(_force_attention_weights, with_kwargs=True)
            self._handles.append(pre)
        self._handles.append(self.module.register_forward_hook(self._capture, with_kwargs=True))

    def detach(self):
        """Remove the hooks."""
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def reset(self):
        """Forget the previous forward pass."""
        self.calls = 0
        self.batch = None

    def _capture(self, module, args, kwargs, out):
        """Forward hook: store this call's input, output and, for attention, the token's row."""
        self.calls += 1
        if self.calls > 1:
            raise ValueError(f"layer {self.name!r} was called more than once in one forward pass")
        if self.name not in self.call_order:
            self.call_order.append(self.name)
        if isinstance(module, nn.MultiheadAttention):
            self.batch = _capture_attention(self.name, args, kwargs, out, self.token)
            return
        x = args[0].detach()
        out = out.detach()
        # App. C.2 (TinyViT): an fc layer inside the block is traced on the CLS-token activation
        if isinstance(module, nn.Linear) and x.ndim == 3:
            self.token_row = self.token
            x = x[:, self.token]
            out = out[:, self.token]
        elif x.ndim != (4 if isinstance(module, nn.Conv2d) else 2):
            raise ValueError(f"layer {self.name!r}: unsupported input shape {tuple(x.shape)}")
        self.batch = {"input": x, "output": out}

    def keep(self, ok):
        """Append rows ok of the current capture to what is kept."""
        if self.batch is None:  # the module did not run in this pass
            if self.parts:
                raise ValueError(f"layer {self.name!r} ran for some batches only")
            return
        for key, value in self.batch.items():
            if key == "output" and not self._needs_output():
                continue
            self.parts.setdefault(key, []).append(value[ok].cpu())

    def _needs_output(self):
        # the '<name>:O' record of an attention module is built from the module output
        return self.store_outputs or isinstance(self.module, nn.MultiheadAttention)

    def records(self):
        """The layer records of this module, from the rows kept over all batches."""
        mod, name = self.module, self.name
        parts = {key: torch.cat(rows).numpy() for key, rows in self.parts.items()}
        output = parts["output"] if self.store_outputs else None
        if isinstance(mod, nn.MultiheadAttention):
            d = mod.embed_dim
            w_value = mod.in_proj_weight[2 * d : 3 * d].detach().cpu().numpy()
            w_out = mod.out_proj.weight.detach().cpu().numpy()
            value = LayerRecord(
                f"{name}:V", name, "attn", w_value, parts["input"], parts["attn_weights"]
            )
            # the output projection's record takes the module's output at the token row
            out_proj = LayerRecord(
                f"{name}:O", name, "fc", w_out, parts["output"], token=self.token, output=output
            )
            return [value, out_proj]
        weight = mod.weight.detach().cpu().numpy()
        if isinstance(mod, nn.Conv2d):
            geometry = _conv_geometry(mod)
            return [
                LayerRecord(
                    name, name, "conv", weight, parts["input"], geometry=geometry, output=output
                )
            ]
        return [
            LayerRecord(
                name, name, "fc", weight, parts["input"], token=self.token_row, output=output
            )
        ]


def _force_attention_weights(module, args, kwargs):
    """Forward pre-hook: make an attention module return its per-head weights."""
    if len(args) > 4:
        raise ValueError("pass need_weights to the attention module by keyword to trace it")
    kwargs = dict(kwargs, need_weights=True, average_attn_weights=False)
    return args, kwargs


def _capture_attention(name, args, kwargs, out, token):
    """Input tokens, head-averaged attention row and output row of one self-attention call.

    Parameters
    ----------
    name : str, the module's name, for error messages
    args, kwargs : the call's arguments (query, key, value first)
    out : (attn_out (B, T, d), attn_weights (B, H, T, T))
    token : int, the traced token row

    Returns
    -------
    dict with input (B, T, d), attn_weights (B, T), output (B, d)
    """
    query = args[0] if len(args) > 0 else kwargs.get("query")
    key = args[1] if len(args) > 1 else kwargs.get("key")
    value = args[2] if len(args) > 2 else kwargs.get("value")
    if not (query is key and key is value):
        raise ValueError(f"layer {name!r}: only self-attention is traced")
    if query.ndim != 3:
        raise ValueError(f"layer {name!r}: unsupported input shape {tuple(query.shape)}")
    attn_out, attn_weights = out
    # App. B.7: alpha_{s,t}, the softmax scores from the read-out (CLS) token, averaged over heads
    row = attn_weights.detach().mean(1)[:, token]  # head average, then the token's row
    return {"input": query.detach(), "attn_weights": row, "output": attn_out.detach()[:, token]}


def _confidence(out):
    """Confidence and predicted class for a batch of class scores.

    Parameters
    ----------
    out : Tensor, shape (B, C), or a tuple whose first element is

    Returns
    -------
    confidence : Tensor, shape (B,)
    predicted : Tensor, shape (B,), argmax class
    """
    if isinstance(out, tuple):
        out = out[0]
    if out.ndim != 2:
        raise ValueError(f"the model must return (B, C) class scores, got {tuple(out.shape)}")
    # a batch with a negative score is read as log-probabilities and exponentiated
    probs = out.exp() if out.min() < 0 else out
    return probs.max(1).values, probs.argmax(1)


# ── chain check ───────────────────────────────────────────────────────────────


def _check_chain(model, modules, x):
    """Raise unless each traced module's output feeds the next traced module's input.

    Runs the first two stimuli through the model with gradients enabled and walks the autograd
    graph between consecutive traced modules, in the order they ran.

    Parameters
    ----------
    model : nn.Module
    modules : dict name -> module, the traced modules
    x : Tensor, shape (B, ...), a batch of stimuli on the model's device
    """
    if not x.is_floating_point():
        warnings.warn("chain check skipped: the input cannot carry gradients")
        return
    seen = {}  # name -> (input, output) of the first call, in call order

    def tap(name):
        def hook(mod, args, kwargs, out):
            first = args[0] if args else kwargs.get("query", kwargs.get("input"))
            seen.setdefault(name, (first, out[0] if isinstance(out, tuple) else out))

        return hook

    handles = [m.register_forward_hook(tap(n), with_kwargs=True) for n, m in modules.items()]
    try:
        with torch.enable_grad():
            model(x[:2].clone().requires_grad_(True))
    except RuntimeError as err:
        warnings.warn(f"chain check skipped: the model does not run with gradients ({err})")
        return
    finally:
        for handle in handles:
            handle.remove()

    names = list(seen)
    for earlier, later in zip(names, names[1:]):
        source = seen[earlier][1].grad_fn
        target = seen[later][0].grad_fn
        if source is None:
            warnings.warn(f"chain check skipped at {earlier!r}: its output has no autograd graph")
            continue
        if target is None or not _feeds(source, target):
            raise ValueError(
                f"layers {earlier!r} and {later!r} do not form a chain: the output of "
                f"{earlier!r} does not reach the input of {later!r}. Name the chain with layers=."
            )


def _feeds(source, target):
    """Whether autograd node source is target or one of its ancestors."""
    stack, visited = [target], set()
    while stack:
        fn = stack.pop()
        if fn is source:
            return True
        if fn in visited:
            continue
        visited.add(fn)
        stack.extend(parent for parent, _ in fn.next_functions if parent is not None)
    return False
