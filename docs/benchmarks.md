# Benchmarks

Everything here comes from [`benchmarks/results.json`](https://github.com/jasperan/onnx2oracle/blob/main/benchmarks/results.json),
written by [`benchmarks/run.py`](https://github.com/jasperan/onnx2oracle/blob/main/benchmarks/run.py). To repeat it
against your database:

```bash
ORACLE_DSN=user/password@host:port/service uv run benchmarks/run.py
```

## Retrieval quality

BEIR SciFact asks for the scientific abstracts that support or refute a claim. Documents are embedded with
`VECTOR_EMBEDDING`, searched with `VECTOR_DISTANCE`, and scored with NDCG@10. The baseline is the same model in
sentence-transformers on PyTorch.

<!-- generated:retrieval -->

|Model|Precision|sentence-transformers|In Oracle|Same top 10|Mean cosine|
|---|---|--:|--:|--:|--:|
|`all-MiniLM-L6-v2`|fp32|0.6451|0.6451|100%|1.000000|
|`all-MiniLM-L6-v2`|int8|0.6451|0.6516|0.7%|0.994975|
|`bge-small-en-v1.5`|fp32|0.7127|0.7127|100%|1.000000|
|`bge-small-en-v1.5`|int8|0.7127|0.7099|2.0%|0.998656|
|`all-mpnet-base-v2`|fp32|0.6557|0.6557|100%|1.000000|
|`all-mpnet-base-v2`|int8|0.6557|0.6381|0%|0.902981|
|`multilingual-e5-small`|fp32|0.6770|0.6770|100%|1.000000|
|`multilingual-e5-small`|int8|0.6770|0.6797|0.3%|0.996782|

<!-- /generated -->

NDCG@10 is the search quality, higher is better. "Same top 10" is the share of the 300 queries that return the same ten
documents in the same order as PyTorch, and the cosine compares all 5,183 document vectors.

At `fp32`, nothing changes. At `int8`, the average quality stays within 0.01 for three of the models, although the
individual rankings do not stay the same. `all-mpnet-base-v2` does not take it well, and `load` warns about it.

## Reranking

<!-- generated:reranking -->

The first 20 results of `all-MiniLM-L6-v2`, reordered by `ms-marco-MiniLM-L-6-v2`:

||NDCG@10|
|---|--:|
|Vector search in Oracle|0.6451|
|Vector search and reranking in Oracle|0.6865|
|The same reranker in sentence-transformers|0.6865|

<!-- /generated -->

## Tokenizer drift

One sentence per language, embedded in Oracle, as cosine similarity to the original model's vector. "Extensions" is
`gen_processing_models` from onnxruntime-extensions with its defaults, and "Oracle" is the
[prebuilt file](https://blogs.oracle.com/machinelearning/use-our-prebuilt-onnx-model-now-available-for-embedding-generation-in-oracle-database-23ai)
that Oracle publishes. OML4Py was not measured. [Why they differ](how-it-works.md#the-hard-part-is-the-tokenizer).

<!-- generated:drift-all -->

|Language|all-MiniLM-L12-v2, extensions|all-MiniLM-L6-v2, extensions|bge-small-en-v1.5, extensions|all-MiniLM-L12-v2, Oracle|onnx2oracle, all three|
|---|--:|--:|--:|--:|--:|
|English|1.000|1.000|1.000|1.000|1.000000|
|Spanish|0.826|0.848|0.930|1.000|1.000000|
|French|0.844|0.872|0.928|1.000|1.000000|
|Portuguese|0.826|0.805|0.946|1.000|1.000000|
|German|0.427|0.563|0.758|1.000|1.000000|
|Polish|0.929|0.910|0.970|0.937|1.000000|
|Czech|0.795|0.785|0.899|0.955|1.000000|
|Turkish|0.844|0.830|0.901|1.000|1.000000|
|Vietnamese|0.459|0.473|0.655|0.722|1.000000|
|Hindi|0.750|0.841|0.949|0.750|1.000000|
|Korean|0.227|0.256|0.771|0.227|1.000000|

<!-- /generated -->

## Speed

<!-- generated:speed -->

One session, in a database limited to 2 CPUs, on SciFact abstracts of 336 tokens on average:

|Abstracts embedded per second|fp32|int8|
|---|--:|--:|
|`all-MiniLM-L6-v2`|11.8|23.1|
|`bge-small-en-v1.5`|4.4|8.6|
|`all-mpnet-base-v2`|1.7|4.2|
|`multilingual-e5-small`|4.2|8.3|

`ms-marco-MiniLM-L-6-v2` scores 10 abstracts per second, so reranking 20 takes about 2 seconds. Short passages are faster in proportion to their length.

To estimate a job: `all-MiniLM-L6-v2` takes about 2.4 hours for 100,000 abstracts in one session. Several sessions share the CPUs of the database, so more CPUs help and more sessions alone do not. The host was busy with other work during the measurement.

<!-- /generated -->

## Memory

<!-- generated:memory -->

|`all-MiniLM-L6-v2`|Memory per session|
|---|--:|
|Default|140.6 MB|
|`--share-weights`|0.5 MB|

<!-- /generated -->

## Environment

<!-- generated:environment -->

|Setting|Value|
|---|---|
|Database|Oracle AI Database Free 23.26.4.0.0|
|CPUs available to the database|2|
|CPU|Intel(R) Xeon(R) Platinum 8358 CPU @ 2.60GHz|
|Date|2026-12-27|

<!-- /generated -->
