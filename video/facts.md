# onnx2oracle explainer — project fact sheet

Byte/tensor measurements live in `video/facts-bytes.md` (every number reproduced by a script in
`video/build/scratch/bytes/`). This sheet holds the project/code facts. Paths are repo-relative.

## Promise
After the video the viewer understands (1) what an ONNX file is at the byte level (protobuf
ModelProto, tags, varints, raw little-endian float32 initializers), (2) how tensors flow through an
ONNX graph (nodes wired by names, opsets/domains, symbolic shapes), and (3) how onnx2oracle grafts a
tokenizer + pooling + L2 normalization onto a Hugging Face transformer so Oracle can run
`VECTOR_EMBEDDING` entirely in-database.

## Product
- Loads HF sentence-transformer and cross-encoder reranker models into Oracle AI Database via `DBMS_VECTOR.LOAD_ONNX_MODEL` — README.md:23
- Embedding query surface `VECTOR_EMBEDDING(MODEL USING :text AS DATA)`; full tokenizer, transformer, pooling, L2 run in-database — README.md:25
- Reranker surface `PREDICTION(MODEL USING :q AS DATA1, :d AS DATA2)` — README.md:26
- "No external embedding API, no sidecar serving layer, no PII leaving Oracle." — README.md:28
- Result: single graph, input `pre_text: string`, output `embedding: float32[dims]` — README.md:70
- Quick start commands: `pip install onnx2oracle`, `onnx2oracle docker up --wait`, `onnx2oracle preflight --target local`, `onnx2oracle load all-MiniLM-L6-v2 --target local`, `onnx2oracle verify --target local` — README.md:83-114
- Query example `SELECT VECTOR_EMBEDDING(ALL_MINILM_L6_V2 USING 'hello world' AS DATA) AS v FROM dual;` — README.md:120-121

## HF repo contents (MiniLM-L6, HF cache listing)
`onnx/model.onnx`, `tokenizer.json`, `vocab.txt`, `config.json`, `model.safetensors`, `1_Pooling/`, `modules.json` … (ls of ~/.cache/huggingface snapshot)

## Pipeline (src/onnx2oracle/pipeline.py)
- Stage 1 download: prefers `onnx/model.onnx` — pipeline.py:158-160; fallback PyTorch export at opset 14 — :161-182; external-data sidecars probed and downloaded — :183-190; unsafe sidecar paths (absolute, `..`) rejected — :56-60
- Stage 2 tokenizer: `gen_processing_models(tokenizer, pre_kwargs={}, opset=14)` — :78-90; fallback to `BertTokenizerFast` when unsupported (MPNet, XLM-R) — :195-212; `[UNK]` missing → `NotImplementedError` (SentencePiece/Unigram) — :213-222
- Stage 3 align: `version_converter.convert_version(core_model, 18)`, `core_model.ir_version = pre_model.ir_version`, `copy_missing_opset_domains` — :225-228
- Stage 4: rename output to `<name>_raw`, `Slice` [0:max_length] → `<name>_flat`, `Unsqueeze(axes=[0])` → original name, output shape `[1, "sequence_length"]` — :93-143, call :238; max_length default 512 — presets.py:21
- Stage 5 merge: `compose.merge_models(pre, core, io_map, prefix1="pre_", prefix2="core_")`, io_map only for names in both graphs — :240-247
- Stage 6: `clear_outputs` :249; pooling :252; L2 :255; squeeze to `embedding` float[dims] :257-265; `pin_dynamic_batch_to_one` :268; `SerializeToString()` :272
- Mean pooling: `ReduceMean(core_last_hidden_state, axes=[1], keepdims=0)` → `pooled` — graph_stages.py:54-65
- CLS pooling: `Gather(axis=1, [0])` → `Squeeze([1])` — graph_stages.py:67-83
- L2: `Pow(2.0)` → `ReduceSum(axes=[-1], keepdims=1)` → `Sqrt` → `Max(eps=1e-12)` → `Div` — graph_stages.py:88-104
- Final `Squeeze(axes=[0])` → `embedding` FLOAT [dims] — graph_stages.py:107-118; batch_size dim pinned to 1 — :135-141

## Opset facts (onnx 1.21 defs, measured)
- ReduceMean versions 1, 11, 13, 18; at opset 18 inputs are `data, axes` (axes moved from attribute to input). ReduceSum moved at 13. Unsqueeze/Squeeze axes are inputs since 13.

## Presets (src/onnx2oracle/presets.py:44-95)
| preset | dims | pooling | oracle_name | approx MB |
|---|---|---|---|---|
| all-MiniLM-L6-v2 | 384 | mean | ALL_MINILM_L6_V2 | 90 |
| all-MiniLM-L12-v2 | 384 | mean | ALL_MINILM_L12_V2 | 130 |
| all-mpnet-base-v2 | 768 | mean | ALL_MPNET_BASE_V2 | 420 |
| bge-small-en-v1.5 | 384 | cls | BGE_SMALL_EN_V1_5 | 130 |
| nomic-embed-text-v1 | 768 | mean | NOMIC_EMBED_TEXT_V1 | 540 |
| ms-marco-MiniLM-L-6-v2 (reranker) | — | — | MS_MARCO_MINILM_L_6_V2 | 90 |
| ms-marco-MiniLM-L-12-v2 (reranker) | — | — | MS_MARCO_MINILM_L_12_V2 | 130 |
- `--from-huggingface <repo> --pooling cls --normalize --dims 768 --name ...` — README.md:222-223

## Loader (src/onnx2oracle/loader.py)
- Embedding metadata `{"function": "embedding", "embeddingOutput": "embedding", "input": {"pre_text": ["DATA"]}}` — loader.py:24-29
- Reranker metadata `{"function": "regression", "regressionOutput": "logits", "input": {"pre_text_1": ["DATA1"], "pre_text_2": ["DATA2"]}}` — loader.py:30-38
- Idempotency: `SELECT COUNT(*) FROM user_mining_models WHERE model_name = :name`; exists & !force → return; force → `DBMS_VECTOR.DROP_ONNX_MODEL(model_name => :n, force => TRUE)` — loader.py:44-52, 75-114
- Upload: `DBMS_VECTOR.LOAD_ONNX_MODEL(model_name => :model_name, model_data => :model_data, metadata => JSON(:metadata))` — loader.py:118-133; bytes as BLOB bind, no filesystem staging — docs/presentation.html:1429-1449

## Identifier guard (src/onnx2oracle/_ident.py:6)
- `^[A-Z_][A-Z0-9_]{0,127}$`; model name is a SQL token, not bindable — README.md:341-342

## Preflight (src/onnx2oracle/preflight.py:43-179)
- 7 checks: connect, database version, DBMS_VECTOR package, VECTOR_EMBEDDING function, CREATE MINING MODEL privilege, EXECUTE on DBMS_VECTOR, mining model catalog
- Recorded run: all green, 234 ms — reports/reranker-verification-2026-05-21.md:215

## Verify (src/onnx2oracle/verify.py; report)
- Checks dims, L2 norm, cosine(king, queen) > cosine(king, banana) — verify.py:1-10
- Integration run (real Oracle): dims 384, norm 1.000000057900899, similarity_sane True, elapsed 630 ms — reports/reranker-verification-2026-05-21.md:535
- Local onnxruntime run of the same graph: cos(king,queen)=0.6807, cos(king,banana)=0.3950 — facts-bytes.md §5
- CONFLICT: docs/presentation.html:1669 shows "0.73 → 0.11" (unsourced). Video uses the measured ORT values.

## Reranker (pipeline.py:324-608; README.md:176-192; report)
- Two tokenizer subgraphs prefixed `q_` / `d_`; splice drops document's leading [CLS], Concat → `[CLS] q [SEP] d [SEP]`; token_type_ids zeros over q, ones over d tail — pipeline.py:381-477
- query_max_length 64 — presets.py:38
- Built 91,525,488 bytes; inputs `pre_text_1`, `pre_text_2` string[1]; output `logits` float32 scalar — report:96-99
- Scores for "How many people live in Berlin?": population doc 8.7906, Brandenburg Gate −6.8454, bananas −11.1482 — README.md:152-160
- `rerank` issues one round-trip per document; fine for top-K (K ≤ 100) — report:658-660
- Reranker refuses models not registered as reranker — README.md:343

## Limits
- SentencePiece multilingual models (e.g. intfloat/multilingual-e5-small) → NotImplementedError — README.md:229; XLM-R bge-reranker not supported — README.md:199
