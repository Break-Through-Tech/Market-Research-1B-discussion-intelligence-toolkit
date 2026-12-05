"""Gated context discourse classifier (October Task #3).

Extracted from `notebooks/09_gated_context_discourse_classifier.ipynb` so the
model can be imported, tested and reused instead of living only in a Colab
session. Mirrors how `discourse_transformer.py` relates to
`08_discourse_transformer_colab.ipynb`.

The idea: #21 showed parent context raises macro F1 (0.4996 -> 0.5766), but
context is not equally useful for every comment — a self-contained question
needs none, "Yeah, exactly" needs all of it. Rather than always concatenating
the parent, this model encodes the comment alone and the comment-with-parent
separately, then *learns a gate* that decides how much of the context-aware
prediction to use for each example.

    logits = gate * context_logits + (1 - gate) * child_logits

The gate sees both representations plus a flag for whether a parent exists, so
it can learn to close entirely on root comments.

The forward pass is unchanged from the notebook. The only additions here are an
injectable encoder (so tests need no model download) and an explicit `device`
argument in place of the notebook's hardcoded `"cuda"`.

Imports follow the repository's artifacts-on-PYTHONPATH convention.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

DEFAULT_MODEL_NAME = "distilbert/distilbert-base-uncased"
DEFAULT_MAX_LENGTH = 256


def _torch():
    """Import torch on demand.

    torch is an optional dependency (`[transformers]` extra), so importing it at
    module scope would break a plain install for everyone who never trains.
    """
    import torch

    return torch


def build_model(
    model_name: str = DEFAULT_MODEL_NAME,
    *,
    num_labels: int,
    encoder: Any | None = None,
):
    """Construct a `GatedDiscourseModel`.

    Args:
        model_name: HuggingFace encoder to load when `encoder` is not given.
        num_labels: Number of discourse classes.
        encoder: Pre-built encoder, mainly for tests. Must expose
            `.config.hidden_size` and return an object with `last_hidden_state`.
    """
    return GatedDiscourseModel(model_name, num_labels=num_labels, encoder=encoder)


def _nn():
    from torch import nn

    return nn


class _GatedDiscourseModelMeta(type):
    """Defers subclassing `nn.Module` until the class is first used.

    Without this, importing this module would import torch, which the optional
    dependency split is specifically trying to avoid.
    """

    _real: type | None = None

    def _build(cls):
        if cls._real is not None:
            return cls._real

        torch = _torch()
        nn = _nn()

        class _GatedDiscourseModel(nn.Module):
            def __init__(self, model_name=DEFAULT_MODEL_NAME, num_labels=None, encoder=None):
                super().__init__()
                if num_labels is None:
                    raise TypeError("num_labels is required")

                if encoder is None:
                    from transformers import AutoModel

                    encoder = AutoModel.from_pretrained(model_name)
                self.encoder = encoder
                hidden_size = self.encoder.config.hidden_size

                self.child_head = nn.Linear(hidden_size, num_labels)
                self.context_head = nn.Linear(hidden_size, num_labels)
                self.gate = nn.Linear(2 * hidden_size + 1, 1)

            def forward(self, child_inputs, context_inputs, has_parent):
                # Unchanged from the notebook.
                child_hidden = self.encoder(**child_inputs).last_hidden_state[:, 0]
                context_hidden = self.encoder(**context_inputs).last_hidden_state[:, 0]

                child_logits = self.child_head(child_hidden)
                context_logits = self.context_head(context_hidden)

                gate_input = torch.cat(
                    [child_hidden, context_hidden, has_parent.reshape(-1, 1)],
                    dim=1,
                )
                gate_value = torch.sigmoid(self.gate(gate_input))

                logits = gate_value * context_logits + (1 - gate_value) * child_logits
                return logits, gate_value

        cls._real = _GatedDiscourseModel
        return cls._real

    def __call__(cls, *args, **kwargs):
        return cls._build()(*args, **kwargs)

    def __instancecheck__(cls, instance):
        return isinstance(instance, cls._build())


class GatedDiscourseModel(metaclass=_GatedDiscourseModelMeta):
    """Discourse classifier that learns how much parent context to use.

    Constructed as `GatedDiscourseModel(model_name, num_labels=N)`. Returns
    `(logits, gate_value)` from `forward`; `gate_value` is in [0, 1] per
    example and is worth logging — its mean says how much the model relies on
    context overall.
    """


def make_batch(
    examples: Sequence[Any],
    tokenizer: Any,
    label_to_id: Mapping[str, int],
    *,
    device: str = "cpu",
    max_length: int = DEFAULT_MAX_LENGTH,
):
    """Collate `ClassificationExample`s into model inputs.

    The notebook closed over `tokenizer`, `label_to_id` and a hardcoded
    `"cuda"`; all three are arguments here so the function can run on CPU in a
    test.

    Returns:
        `(child_inputs, context_inputs, has_parent, targets)`.
        `child_inputs` encodes the comment alone; `context_inputs` encodes
        parent and comment as a pair, truncating the longest first so a long
        parent cannot crowd out the comment; `has_parent` is 1.0 where a
        non-blank parent text exists.
    """
    torch = _torch()

    children = [ex.text for ex in examples]
    parents = [ex.metadata.get("parent_text", "") for ex in examples]

    child_inputs = tokenizer(
        children,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    ).to(device)

    context_inputs = tokenizer(
        parents,
        children,
        padding=True,
        truncation="longest_first",
        max_length=max_length,
        return_tensors="pt",
    ).to(device)

    has_parent = torch.tensor(
        [bool(parent.strip()) for parent in parents],
        dtype=torch.float32,
        device=device,
    )

    targets = torch.tensor(
        [label_to_id[ex.label] for ex in examples],
        dtype=torch.long,
        device=device,
    )

    return child_inputs, context_inputs, has_parent, targets


def label_mapping(labels: Sequence[str]) -> dict[str, int]:
    """Stable label -> index map. Order comes from the splits, not from a set."""
    return {label: index for index, label in enumerate(labels)}


def evaluate(
    model: Any,
    batches: Sequence[Sequence[Any]],
    tokenizer: Any,
    label_to_id: Mapping[str, int],
    *,
    device: str = "cpu",
    max_length: int = DEFAULT_MAX_LENGTH,
) -> dict[str, Any]:
    """Run the model over pre-grouped batches and return predictions and gates.

    Metrics are deliberately left to `evaluation.classification_metrics`, so
    this reports the same numbers as every other model in the project.
    """
    torch = _torch()

    expected = getattr(getattr(model, "child_head", None), "out_features", None)
    if expected is not None and expected != len(label_to_id):
        raise ValueError(
            f"model predicts {expected} classes but label_to_id has "
            f"{len(label_to_id)}; they must describe the same label set."
        )

    model.eval()
    predictions: list[int] = []
    gold: list[int] = []
    gates: list[float] = []

    with torch.inference_mode():
        for examples in batches:
            child_inputs, context_inputs, has_parent, targets = make_batch(
                examples, tokenizer, label_to_id, device=device, max_length=max_length
            )
            logits, gate_value = model(child_inputs, context_inputs, has_parent)
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            gold.extend(targets.cpu().tolist())
            gates.extend(gate_value.squeeze(1).float().cpu().tolist())

    id_to_label = {index: label for label, index in label_to_id.items()}
    return {
        "predictions": [id_to_label[i] for i in predictions],
        "gold": [id_to_label[i] for i in gold],
        "gates": gates,
        "mean_gate": sum(gates) / len(gates) if gates else 0.0,
    }
