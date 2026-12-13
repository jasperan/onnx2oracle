# onnx2oracle

Loads a HuggingFace embedding or cross-encoder repo into Oracle AI Database as one self-contained ONNX graph that Oracle runs in-database (`VECTOR_EMBEDDING` / `PREDICTION`). Python 3.10+ Typer CLI in `src/onnx2oracle`, Go terminal UI in `gotui/`.

Setup: `uv sync --extra dev`
Test: `uv run pytest tests/ -m "not slow and not integration"`
Lint: `uv run ruff check src/ tests/ scripts/` and `uv run pyright src/`
Preset tables in README and docs are generated from `presets.py`: `uv run scripts/render_preset_tables.py --check`
Go TUI: `(cd gotui && gofmt -l . && go vet ./... && go test ./...)`

This is one of the OraClaw family (PicoOraClaw, IronOraClaw, ZeroOraClaw, OracLaw, TinyOraClaw): keep Oracle AI Database the headline feature and the core value "zero network round-trips, everything happens inside Oracle".
