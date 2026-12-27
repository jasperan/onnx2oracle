"""The ``onnx2oracle`` command line."""

from __future__ import annotations

import contextlib
import difflib
import json
import logging
import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import oracledb
import typer
from rich.markup import escape
from rich.table import Table
from rich.text import Text

from onnx2oracle import __version__, connection
from onnx2oracle._ident import validate_oracle_name
from onnx2oracle.cli_config import config_app
from onnx2oracle.cli_docker import docker_app
from onnx2oracle.connection import DSN, resolve_dsn
from onnx2oracle.presets import PRESETS, PROMPTS, EmbeddingSpec, ModelSpec, Pooling, Precision, RerankerSpec, Task
from onnx2oracle.terminal import check, console, errors, fail, inert, step

app = typer.Typer(
    name="onnx2oracle",
    help="Run HuggingFace embedding and reranker models inside Oracle AI Database.",
    no_args_is_help=True,
    rich_markup_mode=None,
    # A traceback must never print locals: they can hold a DSN with its password.
    pretty_exceptions_show_locals=False,
)
app.add_typer(docker_app, name="docker")
app.add_typer(config_app, name="config")

ModelArg = typer.Argument(
    ..., help="A preset (see `presets`) or any HuggingFace repository, e.g. BAAI/bge-base-en-v1.5."
)
NameOption = typer.Option(None, "--name", help="Model name in Oracle. Default: derived from the repository name.")
PrecisionOption = typer.Option(
    "fp32", "--precision", help="fp32 (exact) or int8 (about a quarter of the size, faster)."
)
RevisionOption = typer.Option(
    None, "--revision", help="HuggingFace branch, tag or commit. Default: the preset's pinned commit, else main."
)
CacheOption = typer.Option(None, "--cache-dir", help="HuggingFace download cache.")
TargetOption = typer.Option(None, help="'local' for the Docker database. Wins over ORACLE_DSN and config.toml.")
DsnOption = typer.Option(None, help="user/password@host:port/service, or user/password@tns_alias.")
TaskOption = typer.Option(None, "--task", help="embedding or reranker. Default: detected.")
PoolingOption = typer.Option(None, "--pooling", help="mean or cls. Default: detected.")
NormalizeOption = typer.Option(None, "--normalize/--no-normalize", help="L2-normalize. Default: detected.")
MaxLengthOption = typer.Option(None, "--max-length", min=8, help="Truncate after this many tokens. Default: detected.")
NoCacheOption = typer.Option(False, "--no-cache", help="Rebuild even if this exact graph was built before.")
RegisteredOption = typer.Option(None, "--name", help="Registered model. Default: the only one of its kind.")


# --- Helpers -----------------------------------------------------------------------------------------


def _choice(option: str, value: str, allowed: tuple[str, ...]) -> Any:
    if value not in allowed:
        fail(f"{option} must be {' or '.join(allowed)}, got {value!r}.", 2)
    return value


def _name(value: str) -> str:
    try:
        return validate_oracle_name(value)
    except ValueError as exc:
        fail(str(exc), 2)


def _registered(conn: oracledb.Connection, name: str | None, task: Task) -> str:
    from onnx2oracle.verify import only_model, require_model

    return (require_model(conn, _name(name), task) if name else only_model(conn, task)).name


def _dsn(dsn: str | None, target: str | None) -> DSN:
    if target is not None and target != "local":
        fail(f"--target must be 'local' (use --dsn for any other database), got {target!r}.", 2)
    try:
        return resolve_dsn(cli_dsn=dsn, target=target, config_path=connection.DEFAULT_CONFIG_PATH, default_local=True)
    except ValueError as exc:
        fail(str(exc), 2)


@contextmanager
def _database(dsn: DSN) -> Iterator[oracledb.Connection]:
    """A connection whose errors end the command with a message instead of a traceback."""
    from onnx2oracle.loader import SharedWeightsError
    from onnx2oracle.verify import ModelNotFoundError

    try:
        conn = dsn.connect()
    except (oracledb.Error, OSError) as exc:
        fail(f"Could not connect to {dsn.display()}: {exc}")
    try:
        yield conn
    except (ModelNotFoundError, SharedWeightsError) as exc:
        fail(str(exc.args[0]))
    except oracledb.Error as exc:
        fail(_explain(exc))
    finally:
        with contextlib.suppress(oracledb.Error):
            conn.close()


_HINTS = {
    "ORA-04036": "The model does not fit in PGA. Raise PGA_AGGREGATE_LIMIT, or use --precision int8.",
    "ORA-22835": "A CLOB or column expression may hold at most 4,000 bytes. Split long documents into chunks.",
    "ORA-01461": "A CLOB or column expression may hold at most 4,000 bytes. Split long documents into chunks.",
    "ORA-01031": "Grant CREATE MINING MODEL to this user, or run `onnx2oracle preflight` to see what is missing.",
    "ORA-29280": "--share-weights writes files through a database directory. As a DBA, run: "
    "GRANT READ, WRITE ON DIRECTORY DATA_PUMP_DIR TO <user>; or name another one with --directory.",
    "ORA-27300": "The operating system refused shared memory. In Docker, start the container with --shm-size=2g.",
    "ORA-54483": "Shared memory for models is full. Unshare another model or raise PGA_AGGREGATE_LIMIT.",
    "ORA-54484": "The model is larger than the memory reserved for shared weights. Raise PGA_AGGREGATE_LIMIT.",
}


def _explain(exc: oracledb.Error) -> str:
    # Drop the PL/SQL call stack and the help link: the first lines say what went wrong.
    lines = [line for line in str(exc).splitlines() if not line.startswith(("ORA-06512", "Help:"))]
    text = "\n".join(lines)
    hint = next((hint for code, hint in _HINTS.items() if code in text), None)
    return f"{text}\n{hint}" if hint else text


def _size(size_bytes: int) -> str:
    return f"{size_bytes / 1e6:,.0f} MB"


def _preset(model: str) -> str | None:
    """The preset called *model*, whatever its case; ``None`` for a repository name."""
    if "/" in model:
        return None
    by_lower = {name.lower(): name for name in PRESETS}
    if model.lower() in by_lower:
        return by_lower[model.lower()]
    close = difflib.get_close_matches(model.lower(), by_lower, n=1)
    hint = f"Did you mean {by_lower[close[0]]}? " if close else ""
    fail(f"Unknown preset {model!r}. {hint}See `onnx2oracle presets`, or give a repository as org/name.", 2)


def _resolve_model(
    model: str,
    name: str | None,
    precision: str,
    revision: str | None,
    cache_dir: Path | None,
    task: str | None,
    pooling: str | None,
    normalize: bool | None,
    max_length: int | None,
) -> tuple[ModelSpec, dict[str, str]]:
    """Turn a preset name or repository into a full spec and the prompts the model expects."""
    from onnx2oracle.hub import detect

    chosen_precision: Precision = _choice("--precision", precision, ("fp32", "int8"))
    chosen_task: Task | None = _choice("--task", task, ("embedding", "reranker")) if task else None
    chosen_pooling: Pooling | None = _choice("--pooling", pooling, ("mean", "cls")) if pooling else None

    preset = _preset(model)
    if preset:
        if revision or task or pooling or normalize is not None:
            fail(f"{model!r} is a preset with fixed settings; use the repository name to change them.", 2)
        spec, prompts = PRESETS[preset], PROMPTS.get(preset, {})
    else:
        try:
            detected = detect(model, revision=revision, cache_dir=cache_dir, task=chosen_task)
        except (ValueError, OSError) as exc:
            fail(str(exc))
        spec, prompts = detected.spec, detected.prompts
        for note in detected.notes:
            errors.print(Text(f"Note: {note}", style="yellow"), soft_wrap=True)
    if isinstance(spec, EmbeddingSpec):
        spec = replace(
            spec,
            pooling=chosen_pooling or spec.pooling,
            normalize=spec.normalize if normalize is None else normalize,
        )
    elif pooling or normalize is not None:
        fail("--pooling and --normalize only apply to embedding models.", 2)
    spec = replace(
        spec,
        precision=chosen_precision,
        max_length=max_length or spec.max_length,
        oracle_name=_name(name or spec.oracle_name),
    )
    return spec, prompts


def _prompt_note(prompts: dict[str, str]) -> str:
    listed = ", ".join(f"{name} {prompt!r}" for name, prompt in prompts.items())
    return f"This model expects text in front of its input: {listed}. Add it in SQL: USING 'prompt' || text AS DATA"


_COMPAT_NOTE = (
    "Databases before 23.26.3 lack the operators of the exact BERT tokenizer. English and Western European text\n"
    "  gives the same vectors as the original; other scripts do not. For those, load a multilingual model."
)


def _report_int8(cosine: float) -> None:
    """Say what int8 costs. Below about 0.95, retrieval got measurably worse in benchmarks/results.json."""
    if cosine >= 0.95:
        console.print(f"  Lowest cosine similarity to the fp32 model: {cosine:.3f}", style="dim")
    else:
        console.print(
            f"  int8 changes this model a lot: cosine similarity to the fp32 model goes down to {cosine:.3f}.\n"
            "  Search results will get worse. Consider fp32, or another model.",
            style="yellow",
        )


def _describe(spec: ModelSpec) -> str:
    shared = f"max {spec.max_length} tokens, {spec.precision}"
    if isinstance(spec, RerankerSpec):
        return f"reranker, {shared}"
    return f"{spec.dims} dims, {spec.pooling} pooling, {'' if spec.normalize else 'not '}normalized, {shared}"


def _build(spec: ModelSpec, profile: Any, cache_dir: Path | None, no_cache: bool) -> bytes:
    from onnx2oracle.pipeline import build

    started = time.perf_counter()
    try:
        with console.status(f"Building {escape(spec.hf_repo)}..."):
            built = build(spec, profile=profile, hf_cache=cache_dir, use_cache=not no_cache)
    except (ValueError, RuntimeError, OSError) as exc:
        fail(f"Could not build {spec.hf_repo}: {exc}")
    label = "Reused an earlier build, checked" if built.reused else "Built and checked"
    step(f"{label} against the original model", f"{_size(len(built.graph))}, {time.perf_counter() - started:.1f} s")
    if built.fp32_cosine is not None:
        _report_int8(built.fp32_cosine)
    if built.western_only:
        console.print(f"  {_COMPAT_NOTE}", style="yellow")
    return built.graph


# --- Commands: models on HuggingFace -------------------------------------------------------------------


def _version(value: bool) -> None:
    if value:
        typer.echo(f"onnx2oracle {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show what happens under the hood."),
    version: bool = typer.Option(False, "--version", callback=_version, is_eager=True, help="Print the version."),
) -> None:
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if not verbose:
        logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
        logging.getLogger("root").setLevel(logging.ERROR)


def _preset_record(name: str, spec: ModelSpec) -> dict[str, object]:
    embedding = spec if isinstance(spec, EmbeddingSpec) else None
    return {
        "name": name,
        "hf_repo": spec.hf_repo,
        "revision": spec.revision,
        "task": spec.task,
        "pooling": embedding.pooling if embedding else None,
        "dims": embedding.dims if embedding else None,
        "max_length": spec.max_length,
        "normalize": embedding.normalize if embedding else None,
        "oracle_name": spec.oracle_name,
        "approx_size_mb": spec.approx_size_mb,
    }


@app.command()
def presets(as_json: bool = typer.Option(False, "--json", help="Print a JSON array.")) -> None:
    """List the models that are tested against a real database."""
    if as_json:
        typer.echo(json.dumps([_preset_record(name, spec) for name, spec in PRESETS.items()], indent=2))
        return
    table = Table(box=None, pad_edge=False, header_style="dim")
    for header, justify in (
        ("Preset", "left"),
        ("Task", "left"),
        ("Dims", "right"),
        ("Tokens", "right"),
        ("Size", "right"),
    ):
        table.add_column(header, justify=justify, no_wrap=True)  # type: ignore[arg-type]
    for name, spec in PRESETS.items():
        dims = str(spec.dims) if isinstance(spec, EmbeddingSpec) else "-"
        table.add_row(f"[bold]{name}[/bold]", spec.task, dims, str(spec.max_length), f"{spec.approx_size_mb:,} MB")
    console.print(table)
    console.print(
        "\nAny other sentence-transformers or cross-encoder repository works too: onnx2oracle inspect org/name",
        style="dim",
    )


@app.command()
def inspect(
    model: str = ModelArg,
    revision: str | None = RevisionOption,
    cache_dir: Path | None = CacheOption,
) -> None:
    """Show what onnx2oracle detects about a model, without building or loading it."""
    from onnx2oracle.hub import Repo, detect
    from onnx2oracle.tokenization import tokenizer_family

    preset = _preset(model)
    try:
        if preset and not revision:
            spec, prompts, notes = PRESETS[preset], PROMPTS.get(preset, {}), ()
        else:
            detected = detect(PRESETS[preset].hf_repo if preset else model, revision=revision, cache_dir=cache_dir)
            spec, prompts, notes = detected.spec, detected.prompts, detected.notes
        family = tokenizer_family(Repo.resolve(spec.hf_repo, spec.revision, cache_dir).tokenizer())
    except (ValueError, OSError) as exc:
        fail(str(exc))
    rows = [("Repository", spec.hf_repo), ("Commit", str(spec.revision)), ("Task", spec.task), ("Tokenizer", family)]
    if isinstance(spec, EmbeddingSpec):
        rows += [
            ("Dimensions", str(spec.dims)),
            ("Pooling", spec.pooling),
            ("Normalized", "yes" if spec.normalize else "no"),
        ]
    rows += [("Max tokens", str(spec.max_length)), ("Name in Oracle", spec.oracle_name)]
    table = Table(box=None, show_header=False, pad_edge=False)
    table.add_column(style="dim", no_wrap=True)
    table.add_column()
    for label, value in rows:
        table.add_row(label, Text(value))
    console.print(table)
    if prompts:
        console.print(f"\n{escape(_prompt_note(prompts))}", style="yellow")
    for note in notes:
        console.print(f"\n{note}", style="yellow")


@app.command()
def load(
    model: str = ModelArg,
    name: str | None = NameOption,
    precision: str = PrecisionOption,
    share_weights: bool | None = typer.Option(
        None,
        "--share-weights/--no-share-weights",
        help="Keep one copy of the weights in shared memory instead of one per session (23.26.1+). "
        "Default: as the model being replaced, otherwise off.",
    ),
    directory: str = typer.Option(
        "DATA_PUMP_DIR",
        help="Database DIRECTORY that --share-weights passes files through; they are removed afterwards.",
    ),
    force: bool = typer.Option(False, "--force", help="Replace a model that is already registered."),
    revision: str | None = RevisionOption,
    task: str | None = TaskOption,
    pooling: str | None = PoolingOption,
    normalize: bool | None = NormalizeOption,
    max_length: int | None = MaxLengthOption,
    target: str | None = TargetOption,
    dsn: str | None = DsnOption,
    cache_dir: Path | None = CacheOption,
    no_cache: bool = NoCacheOption,
) -> None:
    """Build a model and register it in the database."""
    from onnx2oracle import loader

    spec, prompts = _resolve_model(model, name, precision, revision, cache_dir, task, pooling, normalize, max_length)
    where = _dsn(dsn, target)
    step(spec.hf_repo, _describe(spec))

    # Ask the database first: a skipped, refused or impossible load should not cost a build.
    with _database(where) as conn:
        existing = loader.find_model(conn, spec.oracle_name)
        if existing and not force and _already_there(existing, spec):
            return
        if share_weights is None:
            share_weights = existing is not None and existing.shared_weights
        if share_weights and not loader.supports_shared_weights(conn):
            fail("--share-weights needs Oracle AI Database 23.26.1 or later.")
        profile = loader.supported_profile(conn)
    step(f"Connected to {where.display()}", f"{profile} tokenizer")

    graph = _build(spec, profile, cache_dir, no_cache)

    with _database(where) as conn:
        started = time.perf_counter()
        # Look again: another session may have registered the name during the build.
        existing = loader.find_model(conn, spec.oracle_name)
        if existing and not force and _already_there(existing, spec):
            return
        with console.status("Loading into Oracle..."):
            loader.load_model(
                conn,
                graph,
                spec,
                profile=profile,
                replace=existing is not None,
                shared_weights=share_weights,
                directory=directory,
            )
    detail = f"{time.perf_counter() - started:.1f} s" + (", weights shared between sessions" if share_weights else "")
    step(f"Registered {spec.oracle_name}", detail)
    if prompts:
        console.print(f"  {escape(_prompt_note(prompts))}", style="yellow")
    typer.echo(f"\n{_example_sql(spec)}")


def _already_there(existing: Any, spec: ModelSpec) -> bool:
    """End quietly if the same model is registered, and with an error if a different one has the name."""
    from onnx2oracle.loader import differences

    changes = differences(existing, spec)
    if changes:
        fail(f"{spec.oracle_name} is already registered, but {'; '.join(changes)}. Use --force to replace it.")
    console.print(f"{spec.oracle_name} is already registered with these settings. Use --force to load it again.")
    return True


def _example_sql(spec: ModelSpec) -> str:
    name = validate_oracle_name(spec.oracle_name)
    if spec.task == "reranker":
        return f"SELECT PREDICTION({name} USING 'a question' AS DATA1, 'a document' AS DATA2) FROM dual;"
    return f"SELECT VECTOR_EMBEDDING({name} USING 'hello world' AS DATA) FROM dual;"


@app.command()
def export(
    model: str = ModelArg,
    output: Path = typer.Option(..., "--output", "-o", help="File to write, e.g. minilm.onnx."),
    precision: str = PrecisionOption,
    compat: bool = typer.Option(False, "--compat", help="Build for databases older than 23.26.3."),
    revision: str | None = RevisionOption,
    name: str | None = NameOption,
    task: str | None = TaskOption,
    pooling: str | None = PoolingOption,
    normalize: bool | None = NormalizeOption,
    max_length: int | None = MaxLengthOption,
    cache_dir: Path | None = CacheOption,
    no_cache: bool = NoCacheOption,
) -> None:
    """Write the ONNX file instead of loading it, for a DBA to load from a database directory."""
    from onnx2oracle.loader import build_metadata

    spec, _ = _resolve_model(model, name, precision, revision, cache_dir, task, pooling, normalize, max_length)
    profile = "compat" if compat else "exact"
    step(spec.hf_repo, _describe(spec))
    graph = _build(spec, profile, cache_dir, no_cache)
    try:
        output.write_bytes(graph)
    except OSError as exc:
        fail(f"Could not write {output}: {exc}")
    step(f"Wrote {output}")
    name = validate_oracle_name(spec.oracle_name)
    file_name, metadata = (text.replace("'", "''") for text in (output.name, json.dumps(build_metadata(spec, profile))))
    typer.echo(
        "\nBEGIN\n  DBMS_VECTOR.LOAD_ONNX_MODEL(\n    directory  => 'YOUR_DIRECTORY',\n"
        f"    file_name  => '{file_name}',\n    model_name => '{name}',\n"
        f"    metadata   => JSON('{metadata}'));\nEND;\n/"
    )


# --- Commands: models in the database ------------------------------------------------------------------


@app.command("list")
def list_command(
    as_json: bool = typer.Option(False, "--json", help="Print a JSON array."),
    target: str | None = TargetOption,
    dsn: str | None = DsnOption,
) -> None:
    """List the ONNX models registered in the database and where they came from."""
    from onnx2oracle.loader import list_models

    with _database(_dsn(dsn, target)) as conn:
        models = list_models(conn)
    if as_json:
        records = [
            {
                "name": m.name,
                "task": m.task,
                "size_bytes": m.size_bytes,
                "shared_weights": m.shared_weights,
                **{key: m.provenance.get(key) for key in ("repo", "revision", "precision", "dims", "max_length")},
            }
            for m in models
        ]
        typer.echo(json.dumps(records, indent=2))
        return
    if not models:
        console.print("No ONNX models in this schema yet. Try: onnx2oracle load all-MiniLM-L6-v2")
        return
    sharing = any(m.shared_weights for m in models)
    rows = []
    for m in models:
        origin = m.provenance
        source = f"{origin['repo']}@{origin['revision'][:7]}" if origin else "not loaded by onnx2oracle"
        weights = ["shared" if m.shared_weights else "per session"] if sharing else []
        rows.append([m.name, m.task, _size(m.size_bytes), origin.get("precision", "-"), *weights, inert(source)])
    if console.width < 100:
        for name, *details, source in rows:
            console.print(Text.assemble((name, "bold"), f"  {', '.join(details)}\n", (f"  {source}", "dim")))
        return
    table = Table(box=None, pad_edge=False, header_style="dim")
    for header in ("Name", "Task", "Size", "Precision", *(["Weights"] if sharing else []), "Source"):
        table.add_column(header, justify="right" if header == "Size" else "left", overflow="fold")
    for name, *details, source in rows:
        table.add_row(Text(name, style="bold"), *details, Text(source, style="dim"))
    console.print(table)


@app.command()
def drop(
    name: str = typer.Argument(..., help="Name of a registered model."),
    target: str | None = TargetOption,
    dsn: str | None = DsnOption,
) -> None:
    """Remove a model from the database."""
    from onnx2oracle.loader import drop_model
    from onnx2oracle.verify import require_model

    _name(name)
    with _database(_dsn(dsn, target)) as conn:
        require_model(conn, name)
        drop_model(conn, name)
    step(f"Dropped {name}")


@app.command()
def verify(
    name: str | None = typer.Option(None, "--name", help="Model to verify. Default: all that onnx2oracle loaded."),
    target: str | None = TargetOption,
    dsn: str | None = DsnOption,
    cache_dir: Path | None = CacheOption,
) -> None:
    """Prove that registered models give the same answers as the originals on HuggingFace."""
    from onnx2oracle.loader import list_models
    from onnx2oracle.verify import Verification, verify_model

    if name is not None:
        _name(name)
    where = _dsn(dsn, target)
    results: list[Verification] = []
    try:
        with _database(where) as conn:
            step(f"Connected to {where.display()}")
            names = [name] if name else [model.name for model in list_models(conn) if model.provenance]
            if not names:
                fail("There is no model to verify in this schema. Load one with `onnx2oracle load`.")
            for each in names:
                with console.status(f"Comparing {each} with the original model..."):
                    results.append(verify_model(conn, each, hf_cache=cache_dir))
                _report(results[-1])
    except typer.Exit:  # a RuntimeError too, but its message has been printed
        raise
    except (ValueError, RuntimeError) as exc:
        fail(str(exc))
    if not all(result.ok for result in results):
        raise typer.Exit(1)


def _report(result: Any) -> None:
    parity, int8 = result.parity, result.fp32_cosine is not None
    if result.model.task == "embedding":
        detail = f"worst cosine {parity.worst_cosine:.6f}"
        if not result.ok:
            detail += f", off by {parity.worst_difference:.2g}"
    else:
        detail = f"largest score difference {parity.worst_difference:.1e}"
    label = f"{'matches' if result.ok else 'does NOT match'} the original model{' in int8' if int8 else ''}"
    check(result.ok, f"{result.model.name} {label}", f"{parity.count} texts, {detail}")
    if int8:
        _report_int8(result.fp32_cosine)
    if not result.ok:
        console.print(Text.assemble(("  Worst text: ", "dim"), inert(parity.worst_text[:100])))
    if result.overrides:
        origin = result.model.provenance
        console.print(
            f"  Loaded with {', '.join(result.overrides)}, unlike the configuration of {origin['repo']}.",
            style="yellow",
        )
    if result.known_limits:
        console.print(f"  {_COMPAT_NOTE}", style="yellow")


@app.command()
def embed(
    texts: list[str] = typer.Argument(..., help="One or more texts; all are embedded in a single query."),
    name: str | None = RegisteredOption,
    as_json: bool = typer.Option(False, "--json", help="Print a JSON array of {text, dims, norm, embedding}."),
    target: str | None = TargetOption,
    dsn: str | None = DsnOption,
) -> None:
    """Embed text with a registered model."""
    from onnx2oracle.verify import embed_texts

    with _database(_dsn(dsn, target)) as conn:
        model = _registered(conn, name, "embedding")
        vectors = embed_texts(conn, model, texts)
    empty = [text for text, vector in zip(texts, vectors, strict=True) if vector is None]
    if empty:
        fail(f"Oracle returned NULL for {empty!r}; an empty string has no embedding.")
    records = [
        {"text": text, "dims": len(v), "norm": math.sqrt(float(v @ v)), "embedding": v.tolist()}
        for text, v in zip(texts, vectors, strict=True)
        if v is not None
    ]
    if as_json:
        typer.echo(json.dumps(records))
        return
    for record in records:
        head = ", ".join(f"{x:+.4f}" for x in record["embedding"][:4])
        console.print(
            Text.assemble((f"[{head}, ...]", "cyan"), f"  {record['dims']} dims  ", (inert(record["text"]), "dim"))
        )


@app.command()
def rerank(
    query: str = typer.Option(..., "--query", "-q", help="What the reader is looking for."),
    doc: list[str] = typer.Option(..., "--doc", "-d", help="A document to score; repeat for more."),
    name: str | None = RegisteredOption,
    as_json: bool = typer.Option(False, "--json", help="Print a JSON array of {document, score}, best first."),
    target: str | None = TargetOption,
    dsn: str | None = DsnOption,
) -> None:
    """Rank documents by relevance to a query with a registered reranker."""
    from onnx2oracle.verify import score_pairs

    with _database(_dsn(dsn, target)) as conn:
        model = _registered(conn, name, "reranker")
        scores = score_pairs(conn, model, query, doc)
    ranked = sorted(
        zip(scores, doc, strict=True), key=lambda pair: -math.inf if pair[0] is None else pair[0], reverse=True
    )
    if as_json:
        typer.echo(json.dumps([{"document": text, "score": score} for score, text in ranked]))
        return
    for score, text in ranked:
        shown = "    NULL" if score is None else f"{score:+8.3f}"
        console.print(Text.assemble((shown, "cyan"), "  ", inert(text)))


@app.command()
def preflight(target: str | None = TargetOption, dsn: str | None = DsnOption) -> None:
    """Check that the database can load ONNX models, and with which features."""
    from onnx2oracle.preflight import run_preflight

    where = _dsn(dsn, target)
    with _database(where) as conn:
        checks = run_preflight(conn)
    check(True, f"Connected to {where.display()}")
    for item in checks:
        check(item.ok, item.name, item.detail)
    if not all(item.ok for item in checks if item.required):
        raise typer.Exit(1)


@app.command()
def version() -> None:
    """Print the installed version."""
    typer.echo(f"onnx2oracle {__version__}")


if __name__ == "__main__":
    app()
