"""Model settings are read from the repository, never guessed silently."""

import pytest

from onnx2oracle.hub import detect, oracle_name_for
from onnx2oracle.presets import EmbeddingSpec, RerankerSpec
from onnx2oracle.tokenization import UnsupportedModelError

from ._models import COMMIT, DIMS, FakeHub, wordpiece_tokenizer


@pytest.fixture
def hub(tmp_path, monkeypatch):
    return FakeHub(tmp_path).install(monkeypatch)


@pytest.mark.parametrize(("mode", "pooling"), [("mean_tokens", "mean"), ("cls_token", "cls")])
@pytest.mark.parametrize("normalize", [True, False])
def test_embedding_settings_come_from_the_sentence_transformers_files(hub, mode, pooling, normalize):
    hub.add("org/model-v1.5", wordpiece_tokenizer(), pooling=mode, normalize=normalize, max_length=20)
    spec = detect("org/model-v1.5").spec
    assert spec == EmbeddingSpec(
        hf_repo="org/model-v1.5",
        dims=DIMS,
        pooling=pooling,
        normalize=normalize,
        oracle_name="MODEL_V1_5",
        max_length=20,
        revision=COMMIT,
    )


def test_a_sequence_classifier_with_one_label_is_a_reranker(hub):
    hub.add("org/cross-encoder", wordpiece_tokenizer(), reranker=True, max_length=64)
    spec = detect("org/cross-encoder").spec
    assert spec == RerankerSpec("org/cross-encoder", "CROSS_ENCODER", max_length=64, revision=COMMIT)


def test_a_classifier_with_several_labels_is_refused(hub):
    labels = {"architectures": ["BertForSequenceClassification"], "id2label": {"0": "a", "1": "b", "2": "c"}}
    hub.add("org/nli", wordpiece_tokenizer(), reranker=True, files={"config.json": labels})
    with pytest.raises(UnsupportedModelError, match="3 output labels"):
        detect("org/nli")


def test_unsupported_pooling_is_refused(hub):
    hub.add("org/max", wordpiece_tokenizer(), pooling="max_tokens")
    with pytest.raises(UnsupportedModelError, match="max_tokens pooling"):
        detect("org/max")


def test_modules_after_pooling_are_refused_rather_than_dropped(hub):
    modules = [{"type": f"sentence_transformers.models.{name}"} for name in ("Transformer", "Pooling", "Dense")]
    hub.add("org/dense", wordpiece_tokenizer(), files={"modules.json": modules})
    with pytest.raises(UnsupportedModelError, match="Dense"):
        detect("org/dense")


def test_a_plain_transformer_is_accepted_with_a_note(hub):
    hub.add("org/plain", wordpiece_tokenizer(), files={"modules.json": None})
    detected = detect("org/plain")
    assert detected.spec.pooling == "mean"
    assert "assuming mean pooling" in detected.notes[0]


def test_roberta_style_position_offset_limits_the_length(hub):
    config = {
        "architectures": ["XLMRobertaModel"],
        "hidden_size": DIMS,
        "model_type": "xlm-roberta",
        "max_position_embeddings": 514,
    }
    files = {"config.json": config, "sentence_bert_config.json": None, "tokenizer_config.json": None}
    hub.add("org/xlmr", wordpiece_tokenizer(), files=files)
    assert detect("org/xlmr").spec.max_length == 512


def test_prompts_are_reported(hub):
    prompts = {"prompts": {"query": "query: ", "passage": ""}}
    hub.add("org/e5", wordpiece_tokenizer(), files={"config_sentence_transformers.json": prompts})
    assert detect("org/e5").prompts == {"query": "query: "}


def test_oracle_names_are_valid_identifiers():
    assert oracle_name_for("BAAI/bge-base-en-v1.5") == "BGE_BASE_EN_V1_5"


def test_dimensions_are_found_whatever_the_configuration_calls_them(hub):
    """DistilBERT says ``dim`` instead of ``hidden_size``; some pooling configurations say nothing."""
    distilbert = {"architectures": ["DistilBertModel"], "model_type": "distilbert", "max_position_embeddings": 512}
    hub.add("org/pooling", wordpiece_tokenizer(), files={"config.json": distilbert})
    hub.add("org/dim", wordpiece_tokenizer(), files={"config.json": {**distilbert, "dim": 8}, "modules.json": None})
    assert detect("org/pooling").spec.dims == detect("org/dim").spec.dims == 8
    hub.add("org/none", wordpiece_tokenizer(), files={"config.json": distilbert, "modules.json": None})
    hub.path("org/none", "1_Pooling/config.json").unlink()
    with pytest.raises(UnsupportedModelError, match="does not say how many dimensions"):
        detect("org/none")
