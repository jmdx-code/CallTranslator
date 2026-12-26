"""Managed local llama-server.exe lifecycle wrapper (127.0.0.1 loopback only, zero external network)."""

from __future__ import annotations

import atexit
import json
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from ..core.config import get_app_root

_ACTIVE_SERVERS_LOCK = threading.Lock()
_ACTIVE_SERVERS: set["ManagedLlamaServer"] = set()


def _cleanup_all_servers() -> None:
    with _ACTIVE_SERVERS_LOCK:
        servers = list(_ACTIVE_SERVERS)
    for srv in servers:
        try:
            srv.close()
        except Exception:
            pass


atexit.register(_cleanup_all_servers)


def resolve_llama_server_path(app_root: Path | None = None) -> Path | None:
    """Locate bundled llama-server.exe (frozen dist tools/ first, then workspace bench/tools/)."""
    root = app_root or get_app_root()
    candidates: list[Path] = [
        root / "tools" / "llama_vulkan" / "llama-server.exe",
        root / "bench" / "tools" / "llama_vulkan" / "llama-server.exe",
    ]
    if len(root.parents) >= 2:
        candidates.append(root.parents[1] / "bench" / "tools" / "llama_vulkan" / "llama-server.exe")
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class ManagedLlamaServer:
    """Thread-safe local llama-server.exe process bound strictly to 127.0.0.1 (no proxy, no console)."""

    def __init__(
        self,
        model_path: Path | str,
        *,
        mmproj_path: Path | str | None = None,
        device: str = "cuda",
        ctx_size: int = 1024,
        threads: int = 4,
        server_exe: Path | str | None = None,
        startup_timeout_s: float = 45.0,
    ):
        exe = Path(server_exe) if server_exe is not None else resolve_llama_server_path()
        if exe is None or not exe.is_file():
            raise FileNotFoundError("llama-server.exe not found under tools/llama_vulkan or bench/tools/llama_vulkan.")
        self.server_exe = exe
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"GGUF model file not found: {self.model_path}")
        self.mmproj_path = Path(mmproj_path) if mmproj_path is not None else None
        if self.mmproj_path is not None and not self.mmproj_path.is_file():
            raise FileNotFoundError(f"GGUF mmproj file not found: {self.mmproj_path}")

        self.device = str(device).lower()
        self.port = _pick_free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._lock = threading.Lock()
        self._closed = False
        # Strictly bypass any OS/VPN HTTP proxy for local 127.0.0.1 IPC
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        ngl = "99" if self.device != "cpu" else "0"
        cmd = [
            str(self.server_exe),
            "-m",
            str(self.model_path),
            "-ngl",
            ngl,
            "-c",
            str(max(512, int(ctx_size))),
            "-t",
            str(max(1, int(threads))),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--no-webui",
        ]
        if self.mmproj_path is not None:
            cmd.extend(["--mmproj", str(self.mmproj_path)])

        creationflags = 0
        if sys.platform == "win32":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

        self._proc: subprocess.Popen[bytes] | None = subprocess.Popen(
            cmd,
            cwd=str(self.server_exe.parent),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )
        with _ACTIVE_SERVERS_LOCK:
            _ACTIVE_SERVERS.add(self)

        try:
            self._wait_healthy(timeout_s=startup_timeout_s)
        except Exception:
            self.close()
            raise

    def _wait_healthy(self, timeout_s: float = 45.0) -> None:
        deadline = time.monotonic() + max(5.0, float(timeout_s))
        url = f"{self.base_url}/health"
        while time.monotonic() < deadline:
            proc = self._proc
            if proc is None or proc.poll() is not None:
                rc = proc.returncode if proc is not None else -1
                raise RuntimeError(
                    f"llama-server exited prematurely (code={rc}) for model {self.model_path.name}"
                )
            try:
                with self._opener.open(url, timeout=2.0) as resp:
                    if resp.status == 200:
                        return
            except Exception:
                pass
            time.sleep(0.25)
        raise TimeoutError(f"llama-server did not become healthy within {timeout_s:.0f}s for {self.model_path.name}")

    def chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.6,
        timeout_s: float = 45.0,
    ) -> str:
        """Send a synchronous OpenAI-compatible chat completion request to local llama-server."""
        payload = json.dumps(
            {
                "messages": messages,
                "max_tokens": max(1, int(max_tokens)),
                "temperature": float(temperature),
                "top_p": float(top_p),
                "stream": False,
            },
            ensure_ascii=False,
        ).encode("utf-8")

        with self._lock:
            if self._closed or self._proc is None or self._proc.poll() is not None:
                raise RuntimeError("ManagedLlamaServer is closed or not running.")
            req = urllib.request.Request(
                f"{self.base_url}/v1/chat/completions",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with self._opener.open(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))

        choices = data.get("choices") or []
        if not choices:
            return ""
        msg = choices[0].get("message") or {}
        return str(msg.get("content") or "").strip()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            proc = self._proc
            self._proc = None
        with _ACTIVE_SERVERS_LOCK:
            _ACTIVE_SERVERS.discard(self)
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=4.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=2.0)
            except Exception:
                pass

    def __enter__(self) -> "ManagedLlamaServer":
        return self

    def __exit__(self, *_args) -> None:
        self.close()
