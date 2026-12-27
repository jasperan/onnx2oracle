# How it works

Oracle AI Database embeds ONNX Runtime. It can run a neural network next to the rows, if the network takes a string and
returns a vector. A model on HuggingFace does neither: tokenization happens in a library before the network, and pooling
happens in Python after it. onnx2oracle fuses all three into one graph.

```text
        input: string[1]
             │
             ▼
   ┌────────────────────┐
   │  tokenizer         │   compiled from tokenizer.json
   ├────────────────────┤
   │  transformer       │   the ONNX file the publisher ships
   ├────────────────────┤
   │  pooling, L2 norm  │   from the sentence-transformers configuration
   └────────────────────┘
             │
             ▼
   embedding: float32[384]
```

## The hard part is the tokenizer

The transformer is a file you download. Pooling is three lines of arithmetic. The tokenizer decides which numbers the
transformer sees, and when it is slightly wrong nothing fails: you get a vector of the right length and norm, for a
different text.

Oracle's runtime includes an all-in-one `BertTokenizer` operator, and the usual way to set it up is
`gen_processing_models` from onnxruntime-extensions. That leaves two problems:

1. **Accents.** BERT vocabularies have no accents, and HuggingFace strips them. A `strip_accents` setting that is absent
   means "same as lowercase"; the converter reads it as "no". `Café` becomes `caf [UNK]`.
2. **Unknown words.** When part of a word is not in the vocabulary, the whole word must become one `[UNK]`. The operator
   emits the pieces it had matched so far, and then `[UNK]`. No setting changes that.

There is a third trap for anyone who configures the operator by hand, as onnx2oracle itself did until version 0.2: MPNet
wraps text in `<s>` and `</s>`, and the operator defaults to BERT's `[CLS]` and `[SEP]`.

Plain English hides all of this, which is why a "king is closer to queen than to banana" test passes. The
[benchmarks](benchmarks.md#tokenizer-drift) measure how far each language lands from the original.

## Exact by construction

BERT's normalizer looks at one character at a time. That makes it a table, and the reference tokenizer can fill it in:
onnx2oracle asks HuggingFace's own `tokenizers` library what it does with each of the 1,112,063 Unicode characters, and
compiles the answers into string operators. No Unicode rule is reimplemented, so none can be reimplemented wrongly. The
test suite then compares all 1,112,063 again, through the compiled graph.

XLM-RoBERTa models use a unigram vocabulary. Oracle's runtime includes SentencePiece, the library these models were
trained with, so the vocabulary is repackaged as a SentencePiece model whose piece numbers equal HuggingFace's token ids.
RoBERTa's byte-level BPE maps directly to the `GPT2Tokenizer` operator.

Truncation follows the reference as well, including the way it shortens a query and a document together for rerankers.

## Where it differs on purpose

- **Special tokens in text.** `[SEP]` typed into a document is text. The reference would let that document end its own
  input early.
- **Decomposed Unicode in multilingual models.** Text can store `é` as one character or as `e` plus an accent, and Korean
  syllables as up to three parts. SentencePiece composes them; HuggingFace's port of it leaves longer sequences apart, so
  the same word gets two different vectors. onnx2oracle gives both spellings the same one. If you compare vectors across
  the two, compose the text first, with `COMPOSE(text)` in SQL. The characters `U+0085` and `U+2034`, and ties in very long
  runs of a single letter, can also differ.

## Every build is checked

Before a graph is returned, it runs next to the original: HuggingFace's tokenizer, the publisher's transformer, and
pooling in NumPy, on 21 texts in 14 writing systems. A vector counts as equal when it is within 0.1% of the original in
direction and length; correct graphs stay around 0.0001%. Otherwise the build stops and nothing is loaded.

`onnx2oracle verify` repeats that comparison with the vectors coming out of the database, and reports settings that differ
from the configuration in the repository. Models in `int8` are compared with the same quantized model outside the database,
and the distance to full precision is reported next to it.

That comparison trusts the ONNX file in the repository. The [retrieval benchmark](benchmarks.md) does not: it compares
with sentence-transformers running the PyTorch weights.

## Releases before 23.26.3

The string operators behind the exact WordPiece tokenizer arrived in 23.26.3. onnx2oracle finds out by loading a graph of
a few hundred bytes that uses them. On an older database it falls back to `BertTokenizer` with the right settings for
the model, which fixes accents and special tokens. English and Western European text matches the original, and the build
is checked on it. Text in other scripts does not match, and both `load` and `verify` say so.

Multilingual models do not use this tokenizer, so they are the same on every release. RoBERTa models are too, for text
without spaces at either end.

## Oracle does not optimize graphs

ONNX Runtime normally rewrites a graph before running it. Inside Oracle that step is off: results are bit for bit those of
a session with optimizations disabled. For `int8` models onnx2oracle applies the portable optimizations while building,
which made `all-MiniLM-L6-v2` in `int8` about a third faster in the database. For `fp32` the difference was within the noise, so the
publisher's graph stays as it is.
