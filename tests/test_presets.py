import re

from onnx2oracle._ident import validate_oracle_name
from onnx2oracle.presets import PRESETS, PROMPTS, EmbeddingSpec


def test_presets_are_pinned_to_a_commit():
    """Results published for a preset are only reproducible if the repository cannot change under it."""
    assert all(re.fullmatch(r"[0-9a-f]{40}", spec.revision or "") for spec in PRESETS.values())


def test_oracle_names_are_valid_and_unique():
    names = [validate_oracle_name(spec.oracle_name) for spec in PRESETS.values()]
    assert len(set(names)) == len(names)


def test_prompts_belong_to_embedding_presets():
    assert all(isinstance(PRESETS[name], EmbeddingSpec) for name in PROMPTS)
    assert all(prompt.endswith(" ") for prompts in PROMPTS.values() for prompt in prompts.values())
