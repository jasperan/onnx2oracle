<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jasperan/onnx2oracle/main/docs/images/hero-dark.png">
  <img src="https://raw.githubusercontent.com/jasperan/onnx2oracle/main/docs/images/hero-light.png" alt="onnx2oracle: the same vectors, inside Oracle. One embedding drawn twice. Converted with onnxruntime-extensions, it disagrees with the original almost everywhere; with onnx2oracle the two coincide.">
</picture>

# onnx2oracle

[![CI](https://github.com/jasperan/onnx2oracle/actions/workflows/ci.yml/badge.svg)](https://github.com/jasperan/onnx2oracle/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/onnx2oracle?color=17151b)](https://pypi.org/project/onnx2oracle/)
[![Python](https://img.shields.io/pypi/pyversions/onnx2oracle?color=17151b)](https://pypi.org/project/onnx2oracle/)
[![License: MIT](https://img.shields.io/badge/license-MIT-17151b)](https://github.com/jasperan/onnx2oracle/blob/main/LICENSE)

Load HuggingFace embedding models and rerankers into **Oracle AI Database** and run them from SQL.
Zero network round trips: the model runs next to the rows, inside the same transaction, and its vectors match the
original model's.

```bash
pip install onnx2oracle

export ORACLE_DSN='user/password@host:1521/service'   # or: onnx2oracle docker up
onnx2oracle load all-MiniLM-L6-v2
onnx2oracle verify
```

```sql
SELECT body
FROM   articles
ORDER  BY VECTOR_DISTANCE(
         embedding,
         VECTOR_EMBEDDING(ALL_MINILM_L6_V2 USING :question AS DATA),
         COSINE)
FETCH  FIRST 10 ROWS ONLY;
```

![Terminal session: loading a model, verifying it, and searching a table with a SQL query](https://raw.githubusercontent.com/jasperan/onnx2oracle/main/docs/images/demo.gif)

Upgrading from 0.1? Vectors change: [read this first](https://jasperan.github.io/onnx2oracle/production.html#upgrading-from-0-1).

**[Quickstart](https://jasperan.github.io/onnx2oracle/quickstart.html)** · [Models](https://jasperan.github.io/onnx2oracle/models.html) · [SQL recipes](https://jasperan.github.io/onnx2oracle/sql.html) ·
[Production](https://jasperan.github.io/onnx2oracle/production.html) · [How it works](https://jasperan.github.io/onnx2oracle/how-it-works.html) · [Benchmarks](https://jasperan.github.io/onnx2oracle/benchmarks.html) ·
[Website](https://jasperan.github.io/onnx2oracle/)

## Is it really the same model?

A converted model can be wrong without failing. The transformer is copied byte for byte, but the tokenizer in front of it
has to be rebuilt, and a small mistake there gives you 384 plausible numbers that belong to a different sentence. English
does not show it.

This is one sentence in eleven languages, embedded in Oracle by `all-MiniLM-L12-v2` from three sources, as cosine
similarity to the original model:

<!-- generated:drift -->

|Language|onnxruntime-extensions|Oracle's prebuilt model|onnx2oracle|
|---|--:|--:|--:|
|English|1.000|1.000|1.000000|
|Spanish|0.826|1.000|1.000000|
|French|0.844|1.000|1.000000|
|Portuguese|0.826|1.000|1.000000|
|German|0.427|1.000|1.000000|
|Polish|0.929|0.937|1.000000|
|Czech|0.795|0.955|1.000000|
|Turkish|0.844|1.000|1.000000|
|Vietnamese|0.459|0.722|1.000000|
|Hindi|0.750|0.750|1.000000|
|Korean|0.227|0.227|1.000000|

<!-- /generated -->

- **onnxruntime-extensions** is the usual do-it-yourself route, `gen_processing_models` with its defaults. It turns `Café`
  into `caf [UNK]`.
- **[Oracle's prebuilt model](https://blogs.oracle.com/machinelearning/use-our-prebuilt-onnx-model-now-available-for-embedding-generation-in-oracle-database-23ai)**
  is right for English, the Western European languages and Turkish, and not for the other five.
- **onnx2oracle** compiles the model's own tokenizer and tests it on all 1,112,063 Unicode characters. Every graph is
  compared with the original before it is loaded, and `onnx2oracle verify` compares again in the database.

These are English models, so for real work in other languages load a multilingual one. The point is that you get the model
you chose. [How it works, and the few places where it differs on purpose](https://jasperan.github.io/onnx2oracle/how-it-works.html)

## Same search results

BEIR SciFact, NDCG@10: 5,183 abstracts and 300 queries, embedded and searched entirely in SQL. At full precision the ten
best documents are the same, in the same order, for every query.

<!-- generated:scores -->

|Model|sentence-transformers|In Oracle|In Oracle, int8|
|---|--:|--:|--:|
|`all-MiniLM-L6-v2`|0.6451|0.6451|0.6516|
|`bge-small-en-v1.5`|0.7127|0.7127|0.7099|
|`all-mpnet-base-v2`|0.6557|0.6557|0.6381|
|`multilingual-e5-small`|0.6770|0.6770|0.6797|

<!-- /generated -->

How fast it is, what `int8` changes and what reranking adds: [the benchmarks](https://jasperan.github.io/onnx2oracle/benchmarks.html), with the script to
repeat them.

## What you can load

<!-- generated:presets -->

|Embedding model|Dimensions|Max tokens|Size|Languages|License|
|---|--:|--:|--:|---|---|
|[`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)|384|256|91 MB|English|Apache 2.0|
|[`all-MiniLM-L12-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L12-v2)|384|128|134 MB|English|Apache 2.0|
|[`all-mpnet-base-v2`](https://huggingface.co/sentence-transformers/all-mpnet-base-v2)|768|384|436 MB|English|Apache 2.0|
|[`all-distilroberta-v1`](https://huggingface.co/sentence-transformers/all-distilroberta-v1)|768|512|327 MB|English|Apache 2.0|
|[`bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5)|384|512|134 MB|English|MIT|
|[`bge-base-en-v1.5`](https://huggingface.co/BAAI/bge-base-en-v1.5)|768|512|436 MB|English|MIT|
|[`nomic-embed-text-v1`](https://huggingface.co/nomic-ai/nomic-embed-text-v1)|768|2,048|548 MB|English|Apache 2.0|
|[`multilingual-e5-small`](https://huggingface.co/intfloat/multilingual-e5-small)|384|512|475 MB|94 languages|MIT|
|[`paraphrase-multilingual-MiniLM-L12-v2`](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)|384|128|475 MB|50+ languages|Apache 2.0|

|Reranker|Max tokens|Size|Languages|License|
|---|--:|--:|---|---|
|[`ms-marco-MiniLM-L-6-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2)|512|93 MB|English|Apache 2.0|
|[`ms-marco-MiniLM-L-12-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L12-v2)|512|135 MB|English|Apache 2.0|
|[`mxbai-rerank-xsmall-v1`](https://huggingface.co/mixedbread-ai/mxbai-rerank-xsmall-v1)|512|289 MB|English|Apache 2.0|
|[`tool-output-reranker`](https://huggingface.co/jasperan/tool-output-reranker-ONNX-int8)|512|25 MB|English|Apache 2.0|

<!-- /generated -->

Any other repository works by name if its tokenizer is supported, with everything detected from the repository:

```bash
onnx2oracle inspect BAAI/bge-m3
onnx2oracle load BAAI/bge-m3 --precision int8 --max-length 512
```

BGE-M3 is 2.3 GB as published. In `int8` it is 575 MB and runs in the free edition of the database.

## What else it does

- **Reranks in SQL.** Cross-encoders run through `PREDICTION`, so both stages of retrieval stay in the database.
  [Recipe](https://jasperan.github.io/onnx2oracle/sql.html#rerank)
- **Finds the lines that matter in tool output.** [`tool-output-reranker`](https://huggingface.co/jasperan/tool-output-reranker)
  is a 25 MB reranker for coding agents, made by the author of this project.
  [Try it in the browser](https://huggingface.co/spaces/jasperan/tool-output-reranker-demo), or `onnx2oracle load tool-output-reranker`.
- **Shares weights between sessions.** `--share-weights` keeps one copy in memory instead of one per connection, without
  access to the database server. [Details](https://jasperan.github.io/onnx2oracle/production.html#one-copy-of-the-weights)
- **Shrinks models.** `--precision int8` takes a quarter of the space and doubles the speed. `load` measures what it costs
  in accuracy and warns when that is a lot.
- **Replaces models carefully.** `--force` swaps after Oracle has accepted the new one, keeps grants, and puts the old one
  back if the swap fails.
- **Remembers where models came from.** Repository, commit and settings are stored in the database; `onnx2oracle list`
  shows them.
- **Needs no PyTorch.** It runs the ONNX file the publisher ships.

There is also an optional [terminal interface](https://github.com/jasperan/onnx2oracle/tree/main/gotui).

## Limits

- Models stop reading at their token limit, and a `CLOB` may hold at most 4,000 bytes. [Split longer documents](https://jasperan.github.io/onnx2oracle/sql.html#long-documents).
- The tokenizer for BERT-family models is exact from release 23.26.3. Older releases get a fallback that is right for
  English and Western European text only. Multilingual models do not depend on the release.
- Not supported: ModernBERT and Qwen tokenizers, max or last-token pooling, layers after pooling (LaBSE).
- It runs on the CPUs of the database: about [12 abstracts per second](https://jasperan.github.io/onnx2oracle/benchmarks.html#speed)
  with `all-MiniLM-L6-v2` on two of them.
- Oracle AI Database Free has 2 GB of memory for sessions. A 550 MB model loads; a 1.1 GB model does not.

## Alternatives

- **Oracle's prebuilt models** are a download away and supported by Oracle. If you need `all-MiniLM-L12-v2` for Western
  European languages, take that.
- **[OML4Py](https://docs.oracle.com/en/database/oracle/machine-learning/oml4py/2-23ai/mlpug/convert-pretrained-models-onnx-model-end-end-instructions.html)**
  is Oracle's Python client. It converts models too, including image models, which onnx2oracle does not.
- **An embedding service** makes sense for models that need a GPU. The database is the simpler place for the small ones.

## Development

```bash
git clone https://github.com/jasperan/onnx2oracle && cd onnx2oracle
uv sync --extra dev
uv run pytest -m "not slow and not integration"
ORACLE_DSN=... uv run pytest tests/test_integration.py --run-integration   # every preset, in a real database
uv run site/build.py --serve                                                # the website
```

Tables in this file and in `docs/` are generated. Run `uv run site/generate.py` after changing presets or benchmarks.

onnx2oracle is under the MIT license, and each model keeps its own. This is an independent project, not an Oracle
product.
