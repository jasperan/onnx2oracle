# onnx2oracle

Builds a HuggingFace embedding or cross-encoder model into one self-contained ONNX graph (tokenizer, transformer, pooling) and loads it into Oracle AI Database, which runs it from SQL (`VECTOR_EMBEDDING` / `PREDICTION`). Python 3.10+ Typer CLI in `src/onnx2oracle`, Go terminal UI in `gotui/`, website in `site/` built from `docs/*.md`.

Setup: `uv sync --extra dev`
Test: `uv run pytest -m "not slow and not integration"`
Against a real database: `ORACLE_DSN=user/password@host:port/service uv run pytest tests/test_integration.py --run-integration` (use an ordinary schema, not SYSTEM)
Lint: `uv run ruff check src/ tests/ benchmarks/ site/` and `uv run pyright src/`
Generated tables in README and docs: `uv run site/generate.py` (CI runs `--check`)
Website: `uv run site/build.py --serve`; README and social images: `uv run site/images.py`
Go TUI: `(cd gotui && gofmt -l . && go vet ./... && go test ./...)`

Rules that keep the product honest:

- The vectors must match the original model. `pipeline.check_parity` runs on every build and `verify` repeats it through SQL; never loosen a threshold to make a model pass, refuse the model instead.
- Every number in README, docs and site comes from `benchmarks/results.json` or `presets.py`. Do not type one in by hand.
- The graph has to run on the ONNX Runtime inside the database: opset 18, IR 8, and only operators Oracle registers. See `graph.py` and the `Profile` type.

This is one of the OraClaw family (PicoOraClaw, IronOraClaw, ZeroOraClaw, OracLaw, TinyOraClaw): keep Oracle AI Database the headline feature and the core value "zero network round-trips, everything happens inside Oracle".
