# Models

## Presets

Each preset is pinned to a commit and verified inside a live database. Models keep their own licenses.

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

Three starting points:

- **English, general purpose:** `bge-small-en-v1.5`. Small, fast, and stronger at retrieval than `all-MiniLM-L6-v2`.
- **Other languages:** `multilingual-e5-small`. The English models can encode other languages, but were not trained on
  them.
- **Better ordering of results:** add `ms-marco-MiniLM-L-6-v2`, a reranker.

For the output of a coding agent's tools, such as test logs, diffs and files, there is
[`tool-output-reranker`](https://huggingface.co/jasperan/tool-output-reranker), by the author of onnx2oracle. It scores
single lines against what the agent is looking for.

## Any other model

Give a repository name instead of a preset:

```bash
onnx2oracle inspect BAAI/bge-m3                       # what will be built
onnx2oracle load thenlper/gte-small
onnx2oracle load cross-encoder/stsb-roberta-base      # rerankers work too
```

Pooling, normalization, dimensions, sequence length and tokenizer are read from the repository. If something is not
supported, `load` says so before it touches the database.

|Supported|Not supported|
|---|---|
|WordPiece tokenizers: BERT, MPNet, BGE, GTE, Nomic|Other BPE variants, such as ModernBERT and Qwen|
|Unigram tokenizers: XLM-RoBERTa, multilingual E5, BGE-M3, DeBERTa-v3|Repositories without `tokenizer.json`|
|Byte-level BPE as in RoBERTa|Max, last-token or weighted pooling|
|Mean and CLS pooling|Extra layers after pooling, as in LaBSE|
|Cross-encoders with one output|Classifiers with several labels|

Size matters too. Oracle AI Database Free limits session memory to 2 GB: models of about 550 MB load, and one of 1.1 GB
fails with `ORA-04036`. With `--precision int8 --max-length 512`, `BAAI/bge-m3` goes from 2.3 GB to 575 MB and
fits.

Most repositories publish an ONNX file, and that file is what runs. For the rest, `pip install "onnx2oracle[export]"`
adds PyTorch so the model can be exported locally.

## Smaller and faster with int8

```bash
onnx2oracle load bge-small-en-v1.5 --precision int8
```

`int8` stores weights in 8 bits. The model shrinks to about a quarter and embeds about twice as fast.
[The benchmarks](benchmarks.md) show what that costs. For MiniLM, BGE and E5 the average quality barely moves, but individual
rankings do: almost no query returns the same ten documents in the same order. `all-mpnet-base-v2` gets clearly worse. `load` measures the distance to full precision for your model and warns when it is large. Vectors from the two precisions should not be
mixed in one column. `--precision int8` is not for rerankers, because their scores
would move by several points. `tool-output-reranker` is published in 8 bits and was checked that way by its author.
