# onnx2oracle-tui

A terminal interface for the `onnx2oracle` command: enter a connection, pick a preset, load it and verify it. It starts
the Python command for every step, so install that first.

```bash
pip install onnx2oracle
cd gotui && go run ./cmd/onnx2oracle-tui
```

Without a terminal, or in a script:

```bash
ORACLE_DSN=user/password@host:1521/service go run ./cmd/onnx2oracle-tui -preset all-MiniLM-L6-v2 -load
```

The password reaches the subprocess through the environment and never appears in its arguments. Use `ORACLE_DSN` rather
than `-password`, which other users can see in the process list.
