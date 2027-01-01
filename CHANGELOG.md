# Changelog

## 0.3.1

- New preset: `tool-output-reranker`, a 25 MB reranker that finds the lines that matter in the output of a coding agent's
  tools. Its published file is already in 8 bits, and scores in the database equal the original's.
- Fixed: with ONNX Runtime 1.27 or later, `load --precision int8` failed for some models, and `verify` reported correct
  int8 models as different. Those versions calculate int8 differently from the runtime inside Oracle, so onnx2oracle now
  installs an earlier one, and sympy, which that version needs for int8.

## 0.3.0

**Load your models again after upgrading, and re-embed your columns.** Earlier versions tokenized some text differently
from the original models, so their vectors are not compatible with the ones this version produces.

- `all-mpnet-base-v2`: every vector changes. Text was wrapped in BERT's special tokens instead of the model's own.
- Other BERT models (`all-MiniLM-*`, `bge-*`, `nomic-*`, `ms-marco-*`): vectors change for text with accents, for scripts
  outside the vocabulary, and for text longer than the model's own limit. Unaccented English text is unchanged.
- `paraphrase-multilingual-MiniLM-L12-v2` and other multilingual models work for the first time.

### Added

- Load any supported HuggingFace repository by name. Task, pooling, normalization, dimensions, sequence length and
  tokenizer are detected. `inspect` shows them without building anything.
- WordPiece tokenizers are compiled from `tokenizer.json` and are exact on databases from 23.26.3. Unigram and byte-level
  BPE tokenizers work on every release.
- Every build is compared with the original model, and stops if they differ. `verify` makes the same comparison inside
  the database.
- `--share-weights` keeps one copy of a model's weights in memory for all sessions.
- `--precision int8` for embedding models, with operators fused ahead of time because Oracle does not optimize graphs. `load`
  measures what quantization costs and warns when it is a lot.
- `list`, `drop` and `export` commands.
- The source repository, commit and settings are stored in the database with each model.
- Presets are pinned to a commit. New: `bge-base-en-v1.5`, `all-distilroberta-v1`, `multilingual-e5-small`,
  `paraphrase-multilingual-MiniLM-L12-v2`, `mxbai-rerank-xsmall-v1`.
- `benchmarks/run.py` measures retrieval quality, speed and memory.
- Connections to Autonomous Database with a wallet, through `TNS_ADMIN` and `ORACLE_WALLET_PASSWORD`.

### Changed

- `load` exits with an error when the name is taken by a model with other settings. It used to report success.
- `load --force` replaces a model only after the new one has been accepted, keeps its grants and weight sharing, and puts
  the old model back if the swap fails.
- PyTorch and Transformers are no longer installed. Only models without a published ONNX file need them, through the
  `export` extra.
- Sequence limits follow each model: 256 tokens for `all-MiniLM-L6-v2`, 128 for `all-MiniLM-L12-v2`, 384 for
  `all-mpnet-base-v2`. They were 512 for all.

### Removed

- `load --from-huggingface` and `--dims`. Give the repository name as the argument: `onnx2oracle load org/model`.

## 0.2.0

Not published. Rerankers, `preflight`, `config`, and the terminal interface.

## 0.1.1

First release on PyPI: six embedding presets.
