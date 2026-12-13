"""Local MLflow REST serving helper (`mlflow models serve`)."""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import pandas as pd
import requests

from src.registry.promote import DEFAULT_MODEL_NAME, DEFAULT_TRACKING_URI


def find_free_port() -> int:
    """Return an unused localhost TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def invoke_serving_endpoint(
    invocations_url: str,
    df: pd.DataFrame,
    timeout: int = 15,
) -> requests.Response:
    """Send rows as `dataframe_records` JSON to an MLflow `/invocations` endpoint."""
    # Convert NaN/NA cells explicitly to None so JSON serialization emits RFC 8259 nulls.
    records = [
        {k: (None if pd.isna(v) else v) for k, v in row.items()}
        for row in df.to_dict(orient="records")
    ]
    return requests.post(
        invocations_url,
        json={"dataframe_records": records},
        timeout=timeout,
    )


class MLflowModelServer:
    """Context manager that runs `mlflow models serve` on localhost and waits for `/ping`."""

    def __init__(
        self,
        model_uri: str,
        tracking_uri: str | None = None,
        port: int | None = None,
        startup_timeout_sec: int = 90,
        log_path: Path | None = None,
    ) -> None:
        self.model_uri = model_uri
        self.tracking_uri = tracking_uri
        self.port = port or find_free_port()
        self.startup_timeout_sec = startup_timeout_sec
        self.log_path = log_path
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_fh: Any = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def invocations_url(self) -> str:
        return f"{self.base_url}/invocations"

    def start(self) -> MLflowModelServer:
        env = {
            **os.environ,
            "PATH": os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", ""),
        }
        if self.tracking_uri:
            env["MLFLOW_TRACKING_URI"] = self.tracking_uri

        cmd = [
            sys.executable,
            "-m",
            "mlflow",
            "models",
            "serve",
            "-m",
            self.model_uri,
            "-h",
            "127.0.0.1",
            "-p",
            str(self.port),
            "--env-manager",
            "local",
        ]
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_fh = self.log_path.open("wb")
            stdout_target: Any = self._log_fh
        else:
            stdout_target = subprocess.DEVNULL

        self._proc = subprocess.Popen(cmd, stdout=stdout_target, stderr=subprocess.STDOUT, env=env)
        deadline = time.monotonic() + self.startup_timeout_sec
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(
                    f"mlflow models serve exited early with code {self._proc.returncode}"
                )
            try:
                resp = requests.get(f"{self.base_url}/ping", timeout=2)
                if resp.ok:
                    return self
            except requests.RequestException:
                pass
            time.sleep(0.5)

        self.stop()
        raise RuntimeError(
            f"mlflow models serve did not become healthy within {self.startup_timeout_sec}s"
        )

    def stop(self) -> None:
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            self._proc = None
        if self._log_fh is not None:
            self._log_fh.close()
            self._log_fh = None

    def __enter__(self) -> Self:
        return self.start()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve MLflow @champion model via REST /invocations.")
    parser.add_argument("--model-uri", type=str, default=f"models:/{DEFAULT_MODEL_NAME}@champion")
    parser.add_argument("--tracking-uri", type=str, default=DEFAULT_TRACKING_URI)
    parser.add_argument("--port", type=int, default=5001)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tracking = args.tracking_uri
    if tracking.startswith("sqlite:///"):
        tracking = f"sqlite:///{Path(tracking.removeprefix('sqlite:///')).resolve()}"

    server = MLflowModelServer(
        model_uri=args.model_uri,
        tracking_uri=tracking,
        port=args.port,
    )
    print(f"Starting MLflow serving for {args.model_uri} on {server.invocations_url} ...")
    server.start()
    print(f"Serving healthy at {server.invocations_url} (Ctrl+C to stop)")
    try:
        while server._proc is not None and server._proc.poll() is None:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nStopping model server...")
    finally:
        server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
