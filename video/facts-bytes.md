# Byte- and tensor-level facts (machine-verified)

All commands run from `/home/ubuntu/personal/onnx2oracle` with `.venv/bin/python` (onnx 1.21.0, onnxruntime 1.26.0, onnxruntime_extensions 0.15.2), `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` (set in `video/build/scratch/bytes/common.py`). Scripts + raw outputs live in `video/build/scratch/bytes/` (`sN_*.py` → `sN_*.out`). Proto citations are inside `.venv/lib/python3.12/site-packages/onnx/`.

Protobuf field-number citations (`onnx/onnx-ml.proto`; same fields in `onnx.proto` at lines shifted by -2/-3):
- `onnx-ml.proto:451` `optional int64 ir_version = 1;`
- `onnx-ml.proto:466` `optional string producer_name = 2;`
- `onnx-ml.proto:471` `optional string producer_version = 3;`
- `onnx-ml.proto:488` `optional GraphProto graph = 7;`
- `onnx-ml.proto:461` `repeated OperatorSetIdProto opset_import = 8;`
- `onnx-ml.proto:565` GraphProto `repeated NodeProto node = 1;` · `:574` `initializer = 5` · `:583` `input = 11` · `:584` `output = 12`
- `onnx-ml.proto:606` `message TensorProto`; `:610` `FLOAT = 1;` ; `:665` `repeated int64 dims = 1;` · `:669` `optional int32 data_type = 2;` · `:748` `optional bytes raw_data = 9;`
- Wire type = low 3 bits of the tag; tag = `(field << 3) | wire_type`. Wire types: 0 varint, 2 length-delimited.

---

## 1. Raw core model — `sentence-transformers/all-MiniLM-L6-v2` `onnx/model.onnx`

Script: `s1_raw.py` → `s1_raw.out`. Path (via `hf_hub_download(..., local_files_only=True)`): `~/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/blobs/6fd5d72f…6452`.

- **File size: 90,405,214 bytes.**
  `size_bytes 90405214`
- **First 64 bytes (hex):**
  `08 07 12 07 70 79 74 6f 72 63 68 1a 05 32 2e 35 2e 30 3a c3 f2 8d 2b 0a 2b 0a 09 69 6e 70 75 74 5f 69 64 73 12 0f 2f 53 68 61 70 65 5f 6f 75 74 70 75 74 5f 30 1a 06 2f 53 68 61 70 65 22 05 53`
- **Hand-decoded top-level fields** (raw output of the script's own wire-format parser):
  ```
  offset 0:  tag byte=08 = 0x08 = (1<<3)|0 -> field 1, wire 0 (varint) value=7            # ir_version = 7
  offset 2:  tag byte=12 = 0x12 = (2<<3)|2 -> field 2, wire 2 length=7  'pytorch'          # producer_name
  offset 11: tag byte=1a = 0x1a = (3<<3)|2 -> field 3, wire 2 length=5  '2.5.0'            # producer_version
  offset 18: tag byte=3a = 0x3a = (7<<3)|2 -> field 7, wire 2 length=90405187 (len bytes end at 23)   # graph
  ```
  - The graph length is the 4-byte varint `c3 f2 8d 2b` = (0x43) + (0x72<<7) + (0x0d<<14) + (0x2b<<21) = **90405187** (confirmed by `s7_misc.py`: `varint 'c3 f2 8d 2b' decodes to 90405187`). Graph payload starts at byte 23.
  - Inside the graph, the payload begins `0a 2b 0a 09 "input_ids" 12 0f "/Shape_output_0" 1a 06 "/Shape" 22 05 "Shape"`: `0a` = (1<<3)|2 = GraphProto field 1 (`node`), length 0x2b = 43 bytes; inside that NodeProto, `0a` = field 1 `input` = "input_ids", `12` = field 2 `output`, `1a` = field 3 `name`, `22` = field 4 `op_type`. So the first thing in the graph is a `Shape` node.
  - Top-level field scan of the whole file: `{1: (1, 2), 2: (1, 9), 3: (1, 7), 7: (1, 90405192), 8: (1, 4)}` (field: (count, bytes incl. tag+len)). So the graph is 90,405,192 of 90,405,214 bytes; the whole rest of the file header is 22 bytes.
  - Last 8 bytes of the file: `03 08 80 03 42 02 10 0e` → the trailing `42 02 10 0e` = tag 0x42 = (8<<3)|2 (field 8, `opset_import`, wire 2), length 2, then tag 0x10 = (2<<3)|0 (OperatorSetIdProto.version, field 2, varint) = 0x0e = **14**. (domain field 1 is omitted = default domain.) Note the opset_import comes AFTER the graph in the file (field order on the wire ≠ field-number order).
- **ir_version 7; producer_name `'pytorch'`; producer_version `'2.5.0'`; domain `''`; model_version 0; opset_import `[('', 14)]`.**
- **Graph inputs** (all INT64, symbolic dims):
  ```
  input input_ids       INT64 ['batch_size', 'sequence_length']
  input attention_mask  INT64 ['batch_size', 'sequence_length']
  input token_type_ids  INT64 ['batch_size', 'sequence_length']
  output last_hidden_state FLOAT ['batch_size', 'sequence_length', 384]
  ```
- **Node count 780; initializer count 101; distinct op types 23.**
  Op histogram top 10: `[('Constant', 218), ('Add', 88), ('Shape', 58), ('Gather', 54), ('Unsqueeze', 54), ('MatMul', 48), ('Mul', 38), ('Sqrt', 31), ('ReduceMean', 26), ('Div', 25)]`
- **Total parameters: 22,565,376** (`total_params 22565376`, sum of prod(dims) over 101 initializers). All 101 are FLOAT, all stored in `raw_data`, 0 external (`init dtypes {'FLOAT': 101}`, `raw_data_initializers 101 external 0`).
- **Initializers vs rest:** serialized initializers = 90,265,894 bytes = **99.85%** of the file; everything else (the 780 nodes, graph I/O, header) = 139,320 bytes = **0.15%**.
  `graph_field_bytes 90405192 initializer_serialized_bytes 90265894 file_bytes 90405214` / `init share of file 99.85% rest bytes 139320 0.15%`
- Top-5 initializers by size: `embeddings.word_embeddings.weight [30522,384]`, `onnx::MatMul_988 [384,1536]`, `onnx::MatMul_989 [1536,384]`, `onnx::MatMul_1001 [384,1536]`, `onnx::MatMul_1002 [1536,384]`.

## 2. One initializer: the word-embedding matrix

Script: `s1_raw.py` (same output file).

- Name `embeddings.word_embeddings.weight`; `data_type 1` = `FLOAT` (`onnx-ml.proto:610`); `dims [30522, 384]`; stored in `raw_data` (field 9) — `raw_data? True float_data len 0`.
- Byte length: `raw len 46881792 prod*4 46881792` (30522 × 384 × 4 = 46,881,792).
- First float32: raw bytes `00 c0 a3 bc` (little-endian) → **-0.019989014** (`first float raw bytes 00 c0 a3 bc -> -0.019989014`).
  First 4 floats: `[-0.019989013671875, -0.0034027099609375, -0.014678955078125, 0.0117034912109375]`, hex `00 c0 a3 bc 00 00 5f bb 00 80 70 bc 00 c0 3f 3c`.
  (Hand check: 0xbca3c000 → sign 1, exp 0x79=121 → 2^-6, mantissa 0x23c000 → 1.28 → -0.01999.)
- **Literal location in the file:** the 46,881,792 bytes start at **file offset 138,777** and end at 47,020,569 of 90,405,214; the first 64 bytes occur exactly once; whole tensor byte-equal.
  `file offset of raw_data (first 64 bytes match): 138777 occurrences 1` / `whole-tensor match: True` / `end offset 47020569 of 90405214`.
  The embedding table alone is 46,881,792 / 90,405,214 = 51.9% of the file (derived arithmetic).

## 3. Tokenizer graph (`gen_processing_models`)

Script: `s2_tok.py` → `s2_tok.out`; call mirrors `src/onnx2oracle/pipeline.py:78-84` (`gen_processing_models(tokenizer, pre_kwargs={}, post_kwargs=None, opset=14)`).

- Tokenizer class `BertTokenizerFast`, `vocab_size 30522`.
- **Serialized tokenizer ONNX: 231,881 bytes.** `ir_version 8`, `opset_import [('ai.onnx', 18), ('ai.onnx.contrib', 1)]`, no producer.
- Input `text STRING [0]` (the printed `0` is the script's rendering of a dim with neither dim_value nor dim_param set, i.e. unspecified; onnxruntime later reports it as `[None]`). Outputs: `input_ids INT64 [0]`, `token_type_ids INT64 [0]`, `attention_mask INT64 [0]`, `offset_mapping INT64 [0, 2]` (unspecified dims).
- **Exactly one node:** `BertTokenizer_1  BertTokenizer  domain='ai.onnx.contrib'`, in `['text']`, out `['input_ids','token_type_ids','attention_mask','offset_mapping']`, attributes `do_lower_case=1`, `strip_accents=0`, `vocab_file` (a string attribute, **231,507 bytes**). No initializers.
  `node BertTokenizer_1 BertTokenizer domain= 'ai.onnx.contrib' …` / `initializers []`
- **Vocab is embedded as text inside the node attribute:** `attr vocab_file bytes 231507 lines 30522 first ['[PAD]', '[unused0]', '[unused1]', '[unused2]', '[unused3]'] [CLS] idx 101` → vocab size 30,522; line index (= token id) of `[CLS]` is 101. The vocab text is 231,507 of the 231,881 tokenizer bytes (99.8%).

## 4. Full augmented model — `build_augmented(PRESETS["all-MiniLM-L6-v2"])`

Script: `s3_aug.py` → `s3_aug_minilm.out` (also `s4_run.py` for the unprefixed histogram). Ran offline, **no failure** (≈4.3 s). Spec: `repo=sentence-transformers/all-MiniLM-L6-v2 dims=384 pooling=mean normalize=True max_length=512` (`presets.py:45-52`).

- **Total bytes: 90,714,721** (= raw 90,405,214 + 231,881 tokenizer + small glue, roughly; derived: +309,507). `total_bytes 90714721`.
- `ir_version 8`.
- `opset_import [('ai.onnx', 18), ('ai.onnx.contrib', 1), ('', 18), ('ai.onnx', 18), ('ai.onnx.contrib', 1)]` — note the **duplicates** (merge_models concatenates both models' opset lists; the default domain appears as both `ai.onnx` and `''`).
- Input: `pre_text STRING [0]` (unspecified dim; ORT reports `('pre_text', 'tensor(string)', [None])`). Output: `embedding FLOAT [384]` (ORT: `('embedding', 'tensor(float)', [384])`).
- **Node count 820**, initializers 111 (101 core + 10 added by the pipeline: 5 truncate/unsqueeze consts + `pool_axes_1`, `pow_exp`, `axes_neg1`, `eps_val`, `squeeze_axes_final` — arithmetic, 101+10=111).
- Op histogram: `Constant 244, Add 88, Shape 58, Unsqueeze 57, Gather 54, MatMul 48, Mul 38, Sqrt 32, ReduceMean 27, Div 26, Concat 25, Reshape 25, Transpose 24, Cast 15, Sub 14, Pow 14, Slice 10, Softmax 6, Erf 6, Where 2, BertTokenizer 1, ConstantOfShape 1, Equal 1, Expand 1, ReduceSum 1, Max 1, Squeeze 1`.
- **Prefix split:** `nodes pre_ 1 core_ 780 other 39`. The one `pre_` node is `pre_BertTokenizer_1` (domain `ai.onnx.contrib`; outputs `pre_input_ids_raw, pre_token_type_ids_raw, pre_attention_mask_raw, pre_offset_mapping`). The 780 `core_` nodes equal the raw model's 780 nodes. The 39 unprefixed (unnamed) nodes = `{'Slice': 3, 'Unsqueeze': 3, 'Constant': 26, 'ReduceMean': 1, 'Pow': 1, 'ReduceSum': 1, 'Sqrt': 1, 'Max': 1, 'Div': 1, 'Squeeze': 1}` (`s4_run.py`) — 3 Slice + 3 Unsqueeze (truncate + batch dim for the 3 token tensors), 7 pool/normalize/squeeze nodes, and 26 `Constant` nodes. The measured counts: raw model has 218 Constants and 26 ReduceMean; augmented has 244 Constants (= 218 + 26). [INFERENCE: the 26 extra Constants come from `version_converter` 14→18 turning each ReduceMean's `axes` attribute into an input; the counts are measured, the cause is not directly verified.]
- **Final nodes in order** (last 12 of 820, output tensor names): `Add core_last_hidden_state` → **`ReduceMean → pooled`** → **`Pow → squared`** → **`ReduceSum → sum_sq`** → **`Sqrt → l2_norm`** → **`Max → l2_safe`** → **`Div → emb_2d`** → **`Squeeze → embedding`**. Pooling/normalize node names are the tensor names above (nodes themselves are unnamed); constants: `pool_axes_1`, `pow_exp`=2.0, `axes_neg1`, `eps_val`=1e-12 (`graph_stages.py:53-104`).
- Slice/Unsqueeze truncation: `Slice(pre_input_ids_raw, starts=[0], ends=[512], axes=[0], steps=[1]) → pre_input_ids_flat; Unsqueeze(flat, axes=[0]) → pre_input_ids` (`pipeline.py:93-143`).

## 5. Running the augmented model in onnxruntime

Script: `s4_run.py` → `s4_run.out`. `SessionOptions.register_custom_ops_library(onnxruntime_extensions.get_library_path())` (`.../onnxruntime_extensions/_extensions_pydll.cpython-312-x86_64-linux-gnu.so`), CPUExecutionProvider. Input `np.array(["The quick brown fox"], dtype=object)`, shape [1].

- **Output shape `(384,)`, dtype `float32`; first 5 values:** `[0.002772666048258543, 0.03326861187815666, -0.0006846582400612533, 0.042996834963560104, 0.036145783960819244]`; **L2 norm 1.000000000**.
- **Tokens:** HF tokenizer `ids [101, 1996, 4248, 2829, 4419, 102]`, `tokens ['[CLS]', 'the', 'quick', 'brown', 'fox', '[SEP]']`, `seq_len 6`. The in-graph tokenizer produced identical ids: `HF tokenizer ids == ort pre_input_ids: True`.
- **Cosines (with the augmented model):** `cos(king,queen) 0.680713`, `cos(king,banana) 0.395008` (explicit cosine `0.6807129383087158` / `0.39500799775123596`; embeddings are unit-norm so dot = cosine). King/queen > king/banana ✔.

## 6. Tensor shapes at each stage boundary ("The quick brown fox")

Script: `s4_run.py`. Method: **intermediate tensors were exposed as extra graph outputs in an in-memory copy** (`helper.make_empty_tensor_value_info` appended to `graph.output`), then run in ORT. Raw output:

```
stage pre_input_ids_raw      (6,)        int64  [101, 1996, 4248, 2829, 4419, 102]     # tokenizer output [seq_len]
stage pre_input_ids_flat     (6,)        int64  [101, 1996, 4248, 2829, 4419, 102]     # after Slice(0:512)
stage pre_input_ids          (1, 6)      int64  [[101, 1996, 4248, 2829, 4419, 102]]   # after Unsqueeze [1, seq_len]
stage pre_attention_mask     (1, 6)      int64  [[1, 1, 1, 1, 1, 1]]
stage pre_token_type_ids     (1, 6)      int64  [[0, 0, 0, 0, 0, 0]]
stage core_last_hidden_state (1, 6, 384) float32                                       # transformer output
stage pooled                 (1, 384)    float32                                       # ReduceMean(axis=1, keepdims=0)
stage squared                (1, 384)    float32
stage sum_sq                 (1, 1)      float32 [[45.6801643371582]]
stage l2_norm                (1, 1)      float32 [[6.7587103843688965]]
stage l2_safe                (1, 1)      float32 [[6.7587103843688965]]
stage emb_2d                 (1, 384)    float32                                       # after Div (normalized)
stage embedding              (384,)      float32                                       # after final Squeeze
```
- `pooled vs mean(last_hidden) maxdiff 0.0` (pooling is exactly the mean over the sequence axis); pre-normalize norm of the pooled vector `6.758710`; dividing by that gives norm 1.0.

## 7. Other presets (`s3_aug.py` / `s5_fallback.py` / `s6_tokpath.py` / `s7_misc.py`)

**Offline `build_augmented` does NOT work for mpnet or bge as-is.** Neither repo has `onnx/model.onnx` in the HF cache. Verbatim (`s5_others.out`):
```
BUILD FAILED all-mpnet-base-v2 LocalEntryNotFoundError An error happened while trying to locate the file on the Hub and we cannot find the requested files in the local cache. …
huggingface_hub.errors.OfflineModeIsEnabled: Cannot reach https://huggingface.co/sentence-transformers/all-mpnet-base-v2/resolve/main/onnx/model.onnx: offline mode is enabled.
BUILD FAILED bge-small-en-v1.5 LocalEntryNotFoundError …
huggingface_hub.errors.OfflineModeIsEnabled: Cannot reach https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/main/onnx/model.onnx: offline mode is enabled.
```
(`pipeline.py:72-75` deliberately does not export-fallback on `LocalEntryNotFoundError`.) To still get facts, `s5_fallback.py` monkeypatches `huggingface_hub.hf_hub_download` to raise `EntryNotFoundError` for `onnx/model.onnx` (a **simulated 404**), which triggers the repo's genuine export-from-PyTorch branch (`pipeline.py:161-182`, `transformers.onnx` export at opset 14) using the cached `model.safetensors`:

- **bge-small-en-v1.5** (cls pooling, dims 384) — built via simulated-404 torch-export path: **total_bytes 134,039,621**, ir_version 8, same opset list as MiniLM, input `pre_text STRING`, output `embedding FLOAT [384]`, **node_count 1317** (1 `pre_`, 1252 `core_`, 64 other), 210 initializers. Histogram (excerpt): `Constant 395, Add 172, MatMul 96, Mul 74, Unsqueeze 69, Sqrt 62, ReduceMean 50, Div 50, … Gemm 1, Tanh 1, ReduceSum 1, Max 1, Squeeze 2`. Pooling = **CLS**: tail is `Gather(pooled_2d) → Squeeze(pooled) → Pow → ReduceSum → Sqrt → Max → Div → Squeeze(embedding)` (`Gather` axis=1 index [0] then `Squeeze`, `graph_stages.py:67-83`). The exported graph also carries the BERT pooler (`/pooler/Gather`, `Gemm`, `Tanh` in the last-12 list) which is not on the path to `embedding`. Runs in ORT: output `(384,) float32`, norm `1.0`, first 3 `[-0.08282189071178436, -0.05044085532426834, -0.0005102707073092461]`, `cos(king,queen) 0.7350`, `cos(king,banana) 0.5807`.
  Tokenizer path: `BAAI/bge-small-en-v1.5 BertTokenizerFast gen_processing_models OK outputs ['input_ids','token_type_ids','attention_mask','offset_mapping'] ops [('BertTokenizer','ai.onnx.contrib')]` — **direct, no fallback**.
- **all-mpnet-base-v2** (mean pooling, dims 768 per `presets.py:61-68`): **cannot be built at all offline**, even with the simulated 404, because the cache has no weights. Verbatim: `OSError Error no file named pytorch_model.bin, model.safetensors, tf_model.h5, model.ckpt.index or flax_model.msgpack found in directory …/models--sentence-transformers--all-mpnet-base-v2/snapshots/e8c3b32e…` (cache only holds config.json, tokenizer.json, tokenizer_config.json, special_tokens_map.json, vocab.txt). So no total_bytes/node count for mpnet. **Tokenizer path facts that were measurable** (`s6_tokpath.out`, `s7_misc.out`): `AutoTokenizer` → `MPNetTokenizerFast`; `gen_processing_models raised ValueError Unsupported processor/tokenizer: MPNetTokenizerFast` → pipeline catches `ValueError` (`pipeline.py:204`) and **falls back to `BertTokenizerFast`** on the same vocab (vocab 30,527, `'[UNK]' in vocab True`, so no NotImplementedError); resulting tokenizer ONNX = **231,909 bytes**, outputs `input_ids, token_type_ids, attention_mask, offset_mapping`.
- MiniLM-L6: `BertTokenizerFast` → `gen_processing_models OK` direct (no fallback).

Cached core `onnx/model.onnx` sizes available for comparison (`s7_misc.out`): all-MiniLM-L6-v2 90,405,214 bytes; all-MiniLM-L12-v2 133,126,567 bytes.

## 8. External data and the 2 GiB limit

Script: `s7_misc.py` → `s7_misc.out`.

- **No cached model uses external data.** Every `*.onnx` under `~/.cache/huggingface/hub/models--*/snapshots/*/onnx/` (ms-marco-MiniLM-L-6-v2 ×9 variants, all-MiniLM-L12-v2, all-MiniLM-L6-v2) was loaded with `load_external_data=False`: `external-data initializers: 0` for each. `any *.onnx_data / *_data sidecar in cache: []`. Augmented MiniLM-L6: `external initializers: 0 ; bytes 90714721 = 4.2242% of 2GiB limit 2147483648`.
- The code that handles sidecars in the repo: `pipeline.py:44-60` (`_external_data_locations`, `_external_data_repo_path`) and `pipeline.py:186-190` (probe with `load_external_data=False`, download referenced sidecars, then `onnx.load` inlines them); the comment at `pipeline.py:270-271` says the merged proto has no external refs.
- **2 GiB protobuf limit (onnx source):**
  - `onnx/checker.py:35-36`: `# Limitation of single protobuf file is 2GiB` / `MAXIMUM_PROTOBUF = 2147483648`
  - `onnx/checker.py:158-163`: `if sys.getsizeof(protobuf_string) > MAXIMUM_PROTOBUF: raise ValueError("This protobuf of onnx model is too large (>2GiB). Call check_model with model path instead.")`
  - `onnx/serialization.py:105-108`: `"The proto size is larger than the 2 GB limit. Please use save_as_external_data to save tensors separately from the model file."`
  - `onnx-ml.proto:761-764`: `EXTERNAL = 1;` — `data_location` enum (“data stored in an external location as described by external_data field”).

## Reproduce

```
cd /home/ubuntu/personal/onnx2oracle
for s in s1_raw s2_tok s4_run s6_tokpath; do .venv/bin/python video/build/scratch/bytes/$s.py; done   # s4 needs /tmp/aug_all-MiniLM-L6-v2.onnx from s3
.venv/bin/python video/build/scratch/bytes/s3_aug.py all-MiniLM-L6-v2       # writes /tmp/aug_*.onnx
.venv/bin/python video/build/scratch/bytes/s5_fallback.py all-mpnet-base-v2 bge-small-en-v1.5   # simulated-404 export path
.venv/bin/python video/build/scratch/bytes/s7_misc.py                       # needs /tmp/aug_bge-small-en-v1.5.onnx
```
