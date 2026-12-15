"""Residual-stream capture at selected token positions (plain PyTorch hooks)."""

from __future__ import annotations

from typing import Any, Sequence


def decoder_layers(model: Any) -> Any:
    """The text decoder's layer list, across Gemma 3 wrapper layouts."""
    for path in ("model.language_model.layers", "language_model.model.layers", "model.layers"):
        obj = model
        try:
            for attr in path.split("."):
                obj = getattr(obj, attr)
        except AttributeError:
            continue
        return obj
    raise AttributeError("could not find decoder layers on model")


def render_prompt(runner: Any, messages: Sequence[dict],
                  template_overrides: dict | None = None) -> dict:
    """Chat-templated prompt text, token ids and per-token character offsets.

    `template_overrides` (e.g. {"enable_thinking": True}) is applied on top of the
    runner's own template settings, exactly as in `runner.prepare_inputs`.
    Raises if re-tokenizing the rendered text does not reproduce the exact ids
    the model receives through `runner.prepare_inputs`.
    """
    kwargs = {**getattr(runner, "template_kwargs", {}), **(template_overrides or {})}
    text = runner.processor.apply_chat_template(
        list(messages), add_generation_prompt=True, tokenize=False, **kwargs
    )
    encoded = runner.processor.tokenizer(
        text, add_special_tokens=False, return_offsets_mapping=True
    )
    reference = runner.prepare_inputs(messages, template_overrides)["input_ids"][0].tolist()
    if encoded["input_ids"] != reference:
        raise ValueError("offset tokenization does not match model input ids")
    return {
        "text": text,
        "input_ids": encoded["input_ids"],
        "offsets": [tuple(o) for o in encoded["offset_mapping"]],
    }


def char_to_token(offsets: Sequence[tuple[int, int]], char_index: int) -> int:
    """Index of the token whose character span contains `char_index`."""
    for index, (start, end) in enumerate(offsets):
        if start <= char_index < end:
            return index
    raise ValueError(f"no token covers character {char_index}")


def char_span_tokens(offsets: Sequence[tuple[int, int]], start: int, end: int) -> list[int]:
    """Indices of all tokens overlapping the character span [start, end)."""
    return [i for i, (s, e) in enumerate(offsets) if s < end and e > start and e > s]


class steer:
    """Context manager: add vectors to one decoder layer's output at given positions.

    `edits` maps token position -> vector (torch tensor, d_model). The edit is
    applied only on forward passes whose sequence covers all edited positions
    (the prompt prefill or a full teacher-forced pass), never on single-token
    decode steps, so generated tokens are not steered directly.
    """

    def __init__(self, runner: Any, layer: int, edits: dict[int, Any]):
        self.runner, self.layer, self.edits = runner, layer, edits
        self.handle = None
        self.applied = 0

    def __enter__(self):
        import torch

        if not self.edits:
            return self
        positions = sorted(self.edits)
        device = self.runner.model.device
        index = torch.tensor(positions, device=device)
        delta = torch.stack([self.edits[p] for p in positions]).to(device)
        max_pos = positions[-1]

        def hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            if hidden.shape[1] <= max_pos:
                return output
            hidden = hidden.clone()
            hidden[:, index] += delta.to(hidden.dtype)
            self.applied += 1
            return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

        self.handle = decoder_layers(self.runner.model)[self.layer].register_forward_hook(hook)
        return self

    def __exit__(self, *exc):
        if self.handle is not None:
            self.handle.remove()
        return False


class patch_residuals:
    """Context manager: overwrite decoder-layer outputs at given positions.

    `patches` maps layer index -> {token position: vector (d_model)}. Like `steer`,
    applied only on passes that cover every patched position (prefill / scoring),
    so generated tokens see the patched states through the KV cache.
    """

    def __init__(self, runner: Any, patches: dict[int, dict[int, Any]]):
        self.runner, self.patches = runner, patches
        self.handles: list[Any] = []
        self.applied = 0

    def __enter__(self):
        import torch

        layers = decoder_layers(self.runner.model)
        device = self.runner.model.device
        for layer, edits in self.patches.items():
            if not edits:
                continue
            positions = sorted(edits)
            index = torch.tensor(positions, device=device)
            values = torch.stack([edits[p] for p in positions]).to(device)
            max_pos = positions[-1]

            def hook(_module, _inputs, output, index=index, values=values, max_pos=max_pos):
                hidden = output[0] if isinstance(output, tuple) else output
                if hidden.shape[1] <= max_pos:
                    return output
                hidden = hidden.clone()
                hidden[:, index] = values.to(hidden.dtype)
                self.applied += 1
                return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

            self.handles.append(layers[layer].register_forward_hook(hook))
        return self

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()
        return False


def capture_residuals(
    runner: Any, input_ids: Sequence[int], positions: Sequence[int],
    layer_indices: Sequence[int] | None = None,
) -> Any:
    """Output of decoder layers at `positions` (all layers, or `layer_indices`).

    Returns a CPU bfloat16 tensor of shape [n_captured_layers, n_positions, d_model].
    Layer i's output is the residual stream after block i.
    """
    import torch

    all_layers = decoder_layers(runner.model)
    keep = list(range(len(all_layers))) if layer_indices is None else list(layer_indices)
    layers = [all_layers[i] for i in keep]
    device = runner.model.device
    index = torch.tensor(list(positions), device=device)
    captured: list[Any] = [None] * len(layers)

    def make_hook(i: int):
        def hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            captured[i] = hidden[0].index_select(0, index).detach().to("cpu")
        return hook

    handles = [layer.register_forward_hook(make_hook(i)) for i, layer in enumerate(layers)]
    try:
        ids = torch.tensor([list(input_ids)], device=device)
        with torch.inference_mode():
            runner.model(input_ids=ids, attention_mask=torch.ones_like(ids), logits_to_keep=1)
    finally:
        for handle in handles:
            handle.remove()
    return torch.stack(captured)
