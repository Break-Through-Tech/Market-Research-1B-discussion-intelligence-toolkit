"""Tests for the gated context discourse model extracted from notebook 09.

No model download and no GPU: the encoder is a stub with the same interface as
a HuggingFace encoder, and everything runs on CPU. The point is to pin the
gating arithmetic and the batching contract, which is what the extraction could
plausibly have broken.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="torch is an optional [transformers] extra")

from gated_discourse import (  # noqa: E402
    DEFAULT_MAX_LENGTH,
    GatedDiscourseModel,
    evaluate,
    label_mapping,
    make_batch,
)

HIDDEN = 8
NUM_LABELS = 3


class StubEncoder(torch.nn.Module):
    """Minimal stand-in for AutoModel: returns a fixed hidden state per call."""

    class Config:
        hidden_size = HIDDEN

    def __init__(self, value: float = 1.0):
        super().__init__()
        self.config = self.Config()
        self.value = value
        self.calls = 0

    def forward(self, **inputs):
        self.calls += 1
        batch = next(iter(inputs.values())).shape[0]
        hidden = torch.full((batch, 1, HIDDEN), self.value)
        return type("Output", (), {"last_hidden_state": hidden})()


class StubExample:
    def __init__(self, text, label, parent_text=None):
        self.text = text
        self.label = label
        self.metadata = {} if parent_text is None else {"parent_text": parent_text}


class StubTokenizer:
    """Returns token ids shaped like a real tokenizer would, on the right device."""

    def __call__(self, first, second=None, **kwargs):
        n = len(first)
        width = 4
        data = {
            "input_ids": torch.ones((n, width), dtype=torch.long),
            "attention_mask": torch.ones((n, width), dtype=torch.long),
        }
        return type(
            "Encoded",
            (),
            {"to": lambda self, device: data, **{"data": data}},
        )()


@pytest.fixture
def model():
    return GatedDiscourseModel(num_labels=NUM_LABELS, encoder=StubEncoder())


# --- construction ---------------------------------------------------------


def test_model_builds_without_downloading_anything(model):
    assert isinstance(model, GatedDiscourseModel)
    assert model.child_head.out_features == NUM_LABELS
    assert model.context_head.out_features == NUM_LABELS


def test_gate_input_width_is_both_hiddens_plus_the_parent_flag(model):
    assert model.gate.in_features == 2 * HIDDEN + 1


def test_num_labels_is_required():
    with pytest.raises(TypeError):
        GatedDiscourseModel(encoder=StubEncoder())


# --- the gating arithmetic (unchanged from the notebook) ------------------


def test_forward_returns_logits_and_a_gate_per_example(model):
    inputs = {"input_ids": torch.ones((5, 4), dtype=torch.long)}
    has_parent = torch.ones(5)

    logits, gate = model(inputs, inputs, has_parent)

    assert logits.shape == (5, NUM_LABELS)
    assert gate.shape == (5, 1)


def test_gate_is_a_probability(model):
    inputs = {"input_ids": torch.ones((4, 4), dtype=torch.long)}
    _, gate = model(inputs, inputs, torch.tensor([1.0, 0.0, 1.0, 0.0]))
    assert torch.all(gate >= 0) and torch.all(gate <= 1)


def test_logits_are_the_gated_blend_of_both_heads(model):
    """logits == gate * context_logits + (1 - gate) * child_logits."""
    inputs = {"input_ids": torch.ones((3, 4), dtype=torch.long)}
    has_parent = torch.ones(3)

    logits, gate = model(inputs, inputs, has_parent)

    hidden = torch.full((3, HIDDEN), 1.0)
    expected = gate * model.context_head(hidden) + (1 - gate) * model.child_head(hidden)
    torch.testing.assert_close(logits, expected)


def test_both_encodings_are_passed_through_the_encoder(model):
    """Child and context must be encoded separately — that is the whole design."""
    inputs = {"input_ids": torch.ones((2, 4), dtype=torch.long)}
    model(inputs, inputs, torch.ones(2))
    assert model.encoder.calls == 2


def test_has_parent_changes_the_gate(model):
    """The flag feeds the gate, so a root comment can be treated differently."""
    inputs = {"input_ids": torch.ones((1, 4), dtype=torch.long)}
    _, with_parent = model(inputs, inputs, torch.tensor([1.0]))
    _, without = model(inputs, inputs, torch.tensor([0.0]))
    assert not torch.allclose(with_parent, without)


# --- batching -------------------------------------------------------------


def test_make_batch_flags_present_and_missing_parents():
    examples = [
        StubExample("a", "question", parent_text="hello"),
        StubExample("b", "answer"),
        StubExample("c", "answer", parent_text="   "),
    ]
    label_to_id = label_mapping(["question", "answer"])

    _, _, has_parent, targets = make_batch(examples, StubTokenizer(), label_to_id)

    # Blank-only parent text counts as absent.
    assert has_parent.tolist() == [1.0, 0.0, 0.0]
    assert targets.tolist() == [0, 1, 1]


def test_make_batch_raises_on_an_unknown_label():
    examples = [StubExample("a", "humour")]
    with pytest.raises(KeyError):
        make_batch(examples, StubTokenizer(), label_mapping(["question"]))


def test_label_mapping_follows_the_given_order():
    assert label_mapping(["b", "a", "c"]) == {"b": 0, "a": 1, "c": 2}


def test_default_max_length_matches_the_notebook():
    assert DEFAULT_MAX_LENGTH == 256


# --- evaluate -------------------------------------------------------------


def test_evaluate_returns_labels_not_indices():
    label_to_id = label_mapping(["question", "answer"])
    model = GatedDiscourseModel(num_labels=len(label_to_id), encoder=StubEncoder())
    batches = [[StubExample("a", "question", "p"), StubExample("b", "answer")]]

    result = evaluate(model, batches, StubTokenizer(), label_to_id)

    assert result["gold"] == ["question", "answer"]
    assert set(result["predictions"]) <= {"question", "answer"}
    assert 0.0 <= result["mean_gate"] <= 1.0
    assert len(result["gates"]) == 2


def test_evaluate_rejects_a_label_set_that_does_not_match_the_model(model):
    """A 3-class model with 2 labels would otherwise fail with a bare KeyError."""
    batches = [[StubExample("a", "question", "p")]]
    with pytest.raises(ValueError, match="same label set"):
        evaluate(model, batches, StubTokenizer(), label_mapping(["question", "answer"]))


def test_notebook_call_signature_still_works():
    """Notebook 09 constructs it positionally: GatedDiscourseModel(name, num_labels=N).

    Pinning this so the extraction cannot silently break the notebook.
    """
    model = GatedDiscourseModel(
        "distilbert/distilbert-base-uncased",
        num_labels=NUM_LABELS,
        encoder=StubEncoder(),
    )
    assert model.child_head.out_features == NUM_LABELS

    # ...and the notebook's collate call shape.
    examples = [StubExample("a", "question", "p")]
    label_to_id = label_mapping(["question", "answer", "elaboration"])
    batch = make_batch(examples, StubTokenizer(), label_to_id, device="cpu", max_length=256)
    assert len(batch) == 4
