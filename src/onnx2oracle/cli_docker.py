"""``onnx2oracle docker``: a local Oracle AI Database Free container."""

from __future__ import annotations

import subprocess
from importlib.resources import files

import typer

from onnx2oracle.terminal import console

docker_app = typer.Typer(help="Manage a local Oracle AI Database Free container.", no_args_is_help=True)

DOCKER_COMPOSE = files("onnx2oracle") / "data" / "docker-compose.yml"
DEFAULT_DOCKER_WAIT_TIMEOUT_SECONDS = 600
DEFAULT_DOCKER_WAIT_INTERVAL_SECONDS = 5


def _compose(*args: str) -> int:
    return subprocess.call(["docker", "compose", "-f", str(DOCKER_COMPOSE), *args])


def _wait_for_oracle(timeout_seconds: int, interval_seconds: int) -> int:
    probe = f"""
set -eu
dsn="system/${{ORACLE_PWD:-onnx2oracle}}@localhost:1521/FREEPDB1"
deadline=$((SECONDS + {timeout_seconds}))
while [ "$SECONDS" -lt "$deadline" ]; do
  if echo 'select 1 from dual;' | sqlplus -L -S "$dsn" >/dev/null 2>&1; then
    echo ready
    exit 0
  fi
  sleep {interval_seconds}
done
echo "timed out after {timeout_seconds}s waiting for Oracle at localhost:1521/FREEPDB1" >&2
exit 1
""".strip()
    return _compose("exec", "-T", "oracle", "bash", "-lc", probe)


@docker_app.command("up")
def docker_up(
    wait: bool = typer.Option(True, "--wait/--no-wait", help="Wait for a SQL readiness probe to pass."),
    wait_timeout: int = typer.Option(
        DEFAULT_DOCKER_WAIT_TIMEOUT_SECONDS,
        "--wait-timeout",
        min=1,
        help="Seconds to wait before failing the SQL readiness probe.",
    ),
    wait_interval: int = typer.Option(
        DEFAULT_DOCKER_WAIT_INTERVAL_SECONDS,
        "--wait-interval",
        min=1,
        help="Seconds between SQL readiness probes.",
    ),
) -> None:
    """Start the Oracle AI Database Free container."""
    rc = _compose("up", "-d")
    if rc != 0:
        raise typer.Exit(rc)
    if wait:
        console.print(
            f"[yellow]Waiting for Oracle SQL readiness (timeout={wait_timeout}s, interval={wait_interval}s)...[/yellow]"
        )
        rc = _wait_for_oracle(timeout_seconds=wait_timeout, interval_seconds=wait_interval)
        if rc != 0:
            raise typer.Exit(rc)
    console.print("[bold green]✓ Oracle up.[/bold green]")


@docker_app.command("down")
def docker_down(volumes: bool = typer.Option(False, "--volumes", "-v", help="Remove the database volume too.")) -> None:
    """Stop the Oracle container."""
    args = ["down"]
    if volumes:
        args.append("--volumes")
    rc = _compose(*args)
    if rc != 0:
        raise typer.Exit(rc)


@docker_app.command("logs")
def docker_logs(follow: bool = typer.Option(False, "-f", "--follow")) -> None:
    """Tail Oracle container logs."""
    args = ["logs"]
    if follow:
        args.append("-f")
    rc = _compose(*args)
    if rc != 0:
        raise typer.Exit(rc)
