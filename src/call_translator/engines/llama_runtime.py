"""Managed local llama-server.exe lifecycle wrapper (127.0.0.1 loopback only, zero external network)."""

from __future__ import annotations

import atexit
import ctypes
import json
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path
from typing import Any

from ..core.config import get_app_root

_ACTIVE_SERVERS_LOCK = threading.Lock()
_ACTIVE_SERVERS: set["ManagedLlamaServer"] = set()
_WIN_JOB_LOCK = threading.Lock()
_WIN_JOB_HANDLE: int | None = None


def _get_windows_kill_job() -> int | None:
    """Create a process-lifetime Windows Job Object with JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE.

    When the parent Python process exits (even abnormally), Windows immediately terminates
    every assigned child (`llama-server.exe`, `crispasr.exe`) so GPU VRAM is released with 0 orphans.
    Safe no-op returning None on non-Windows platforms.
    """
    global _WIN_JOB_HANDLE
    if sys.platform != "win32":
        return None
    with _WIN_JOB_LOCK:
        if _WIN_JOB_HANDLE is not None:
            return _WIN_JOB_HANDLE
        try:
            from ctypes import wintypes

            class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", wintypes.LARGE_INTEGER),
                    ("PerJobUserTimeLimit", wintypes.LARGE_INTEGER),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD),
                ]

            class _IO_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("ReadOperationCount", ctypes.c_uint64),
                    ("WriteOperationCount", ctypes.c_uint64),
                    ("OtherOperationCount", ctypes.c_uint64),
                    ("ReadTransferCount", ctypes.c_uint64),
                    ("WriteTransferCount", ctypes.c_uint64),
                    ("OtherTransferCount", ctypes.c_uint64),
                ]

            class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
                    ("IoInfo", _IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
            kernel32.CreateJobObjectW.restype = wintypes.HANDLE
            kernel32.SetInformationJobObject.argtypes = [
                wintypes.HANDLE,
                ctypes.c_int,
                wintypes.LPVOID,
                wintypes.DWORD,
            ]
            kernel32.SetInformationJobObject.restype = wintypes.BOOL

            job = kernel32.CreateJobObjectW(None, None)
            if not job:
                return None

            info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            info.BasicLimitInformation.LimitFlags = 0x00002000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            ok = kernel32.SetInformationJobObject(
                job,
                9,  # JobObjectExtendedLimitInformation
                ctypes.byref(info),
                ctypes.sizeof(info),
            )
            if not ok:
                kernel32.CloseHandle(job)
                return None
            _WIN_JOB_HANDLE = int(job)
            return _WIN_JOB_HANDLE
        except Exception:
            return None


def assign_process_to_kill_job(proc: subprocess.Popen[Any] | None) -> bool:
    """Bind a child Popen process to the shared Windows kill-on-close Job Object."""
    if proc is None or sys.platform != "win32":
        return False
    job = _get_windows_kill_job()
    if not job:
        return False
    try:
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL

        proc_handle = getattr(proc, "_handle", None)
        if proc_handle:
            return bool(kernel32.AssignProcessToJobObject(wintypes.HANDLE(job), wintypes.HANDLE(int(proc_handle))))
        return False
    except Exception:
        return False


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


def _normalize_flash_attn(val: str | bool | None) -> str | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return "on" if val else "off"
    cleaned = str(val).strip().lower()
    if cleaned in ("on", "off", "auto"):
        return cleaned
    if cleaned in ("1", "true", "yes"):
        return "on"
    if cleaned in ("0", "false", "no"):
        return "off"
    return None


class ManagedLlamaServer:
    """Thread-safe local llama-server.exe process bound strictly to 127.0.0.1 (no proxy, no console)."""

    def __init__(
        self,
        model_path: Path | str,
        *,
        mmproj_path: Path | str | None = None,
        device: str = "cuda",
        n_gpu_layers: int | None = None,
        ctx_size: int = 2048,
        threads: int = 4,
        parallel: int = 1,
        batch_size: int | None = None,
        ubatch_size: int | None = None,
        cache_type_k: str | None = None,
        cache_type_v: str | None = None,
        flash_attn: str | bool | None = None,
        reasoning_budget: int | None = None,
        no_warmup: bool = True,
        fit_off: bool = True,
        cache_ram_mib: int | None = 128,
        server_exe: Path | str | None = None,
        startup_timeout_s: float = 60.0,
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
        if self.device == "cpu":
            self.n_gpu_layers = 0
        elif n_gpu_layers is not None:
            self.n_gpu_layers = max(0, int(n_gpu_layers))
        else:
            self.n_gpu_layers = 99

        self.ctx_size = max(512, int(ctx_size))
        self.threads = max(1, int(threads))
        self.parallel = max(1, int(parallel))
        # Winning L2 Vulkan VRAM optimization for text MT models (-b 256 -ub 128 saves ~403-591 MiB peak scratch);
        # leave multimodal (mmproj) batch sizes at llama-server defaults unless explicitly overridden.
        if batch_size is not None:
            self.batch_size: int | None = max(32, int(batch_size))
        elif self.mmproj_path is None:
            self.batch_size = 256
        else:
            self.batch_size = None
        if ubatch_size is not None:
            self.ubatch_size: int | None = max(32, int(ubatch_size))
        elif self.mmproj_path is None:
            self.ubatch_size = 128
        else:
            self.ubatch_size = None
        self.cache_type_k = (cache_type_k or "").strip() or None
        self.cache_type_v = (cache_type_v or "").strip() or None
        self.flash_attn = _normalize_flash_attn(flash_attn)
        self.reasoning_budget = int(reasoning_budget) if reasoning_budget is not None else None
        self.no_warmup = bool(no_warmup)
        self.fit_off = bool(fit_off)
        self.cache_ram_mib = int(cache_ram_mib) if cache_ram_mib is not None else None

        self.port = _pick_free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        # Per-process random auth token passed ONLY via environment variable LLAMA_API_KEY
        # (never on argv so other local processes cannot read it from Win32_Process.CommandLine).
        self._api_key = secrets.token_urlsafe(32)
        self._lock = threading.Lock()
        self._closed = False
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr_tail: deque[str] = deque(maxlen=40)
        # Strictly bypass any OS/VPN HTTP proxy for local 127.0.0.1 IPC
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        with _ACTIVE_SERVERS_LOCK:
            _ACTIVE_SERVERS.add(self)

        try:
            self._launch_with_fallback(startup_timeout_s=startup_timeout_s)
        except Exception:
            self.close()
            raise

    def _build_cmd(self, *, include_optional_flags: bool = True) -> list[str]:
        cmd = [
            str(self.server_exe),
            "-m",
            str(self.model_path),
            "-ngl",
            str(self.n_gpu_layers),
            "-c",
            str(self.ctx_size),
            "-t",
            str(self.threads),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--no-webui",
        ]
        if self.mmproj_path is not None:
            cmd.extend(["--mmproj", str(self.mmproj_path)])

        if include_optional_flags:
            if self.device == "cpu" or self.n_gpu_layers == 0:
                # Strictly prevent Vulkan/GPU offload of both LLM layers and multimodal projector (0 MiB VRAM)
                cmd.extend(["-dev", "none"])
                if self.mmproj_path is not None:
                    cmd.append("--no-mmproj-offload")
            cmd.extend(["-np", str(self.parallel)])
            if self.batch_size is not None:
                cmd.extend(["-b", str(self.batch_size)])
            if self.ubatch_size is not None:
                cmd.extend(["-ub", str(self.ubatch_size)])
            if self.cache_type_k:
                cmd.extend(["-ctk", self.cache_type_k])
            if self.cache_type_v:
                cmd.extend(["-ctv", self.cache_type_v])
            if self.flash_attn is not None:
                cmd.extend(["--flash-attn", self.flash_attn])
            if self.reasoning_budget is not None:
                if self.reasoning_budget == 0:
                    cmd.extend(["--reasoning", "off"])
                cmd.extend(["--reasoning-budget", str(self.reasoning_budget)])
            if self.no_warmup:
                cmd.append("--no-warmup")
            if self.fit_off:
                cmd.extend(["-fit", "off"])
            if self.cache_ram_mib is not None:
                cmd.extend(["-cram", str(self.cache_ram_mib)])
        return cmd

    def _has_optional_flags(self) -> bool:
        return bool(
            self.device == "cpu"
            or self.n_gpu_layers == 0
            or self.parallel != 1
            or self.batch_size is not None
            or self.ubatch_size is not None
            or self.cache_type_k
            or self.cache_type_v
            or self.flash_attn is not None
            or self.reasoning_budget is not None
            or self.no_warmup
            or self.fit_off
            or self.cache_ram_mib is not None
        )

    def _drain_stderr(self, pipe: Any) -> None:
        try:
            for raw_line in iter(pipe.readline, b""):
                if not raw_line:
                    break
                self._stderr_tail.append(raw_line.decode("utf-8", errors="replace").rstrip())
        except Exception:
            pass
        finally:
            try:
                pipe.close()
            except Exception:
                pass

    def _build_child_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env["LLAMA_API_KEY"] = self._api_key
        return env

    def _spawn(self, cmd: list[str]) -> subprocess.Popen[bytes]:
        creationflags = 0
        if sys.platform == "win32":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        self._stderr_tail.clear()
        proc = subprocess.Popen(
            cmd,
            cwd=str(self.server_exe.parent),
            env=self._build_child_env(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=creationflags,
        )
        assign_process_to_kill_job(proc)
        if proc.stderr is not None:
            t = threading.Thread(target=self._drain_stderr, args=(proc.stderr,), daemon=True)
            t.start()
        return proc

    def _terminate_proc(self, proc: subprocess.Popen[bytes] | None) -> None:
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=1.0)
        except Exception:
            pass

    def _is_flag_error(self) -> bool:
        joined = "\n".join(self._stderr_tail).lower()
        return any(
            pat in joined
            for pat in (
                "invalid argument",
                "unknown argument",
                "unrecognized",
                "invalid option",
                "--no-mmproj-offload",
                "-dev",
                "--reasoning",
                "--reasoning-budget",
                "--flash-attn",
                "-ctk",
                "-ctv",
                "--no-warmup",
                "-fit",
                "-cram",
                "-ub",
            )
        )

    def _launch_with_fallback(self, *, startup_timeout_s: float) -> None:
        cmd_full = self._build_cmd(include_optional_flags=True)
        self._proc = self._spawn(cmd_full)
        try:
            self._wait_healthy(timeout_s=startup_timeout_s)
            return
        except RuntimeError:
            # If an older llama-server binary rejects newer flags (e.g. --reasoning-budget / -ctk / --flash-attn),
            # cleanly retry with the minimal universal flag set.
            if not self._has_optional_flags() and "-np" not in cmd_full:
                raise
            if not self._is_flag_error():
                raise
            self._terminate_proc(self._proc)
            self._proc = None

        cmd_safe = self._build_cmd(include_optional_flags=False)
        self._proc = self._spawn(cmd_safe)
        self._wait_healthy(timeout_s=startup_timeout_s)

    def _wait_healthy(self, timeout_s: float = 60.0) -> None:
        deadline = time.monotonic() + max(5.0, float(timeout_s))
        url = f"{self.base_url}/health"
        while time.monotonic() < deadline:
            proc = self._proc
            if proc is None or proc.poll() is not None:
                rc = proc.returncode if proc is not None else -1
                tail = " | ".join(list(self._stderr_tail)[-4:])
                raise RuntimeError(
                    f"llama-server exited prematurely (code={rc}) for model {self.model_path.name}"
                    + (f": {tail}" if tail else "")
                )
            try:
                health_req = urllib.request.Request(
                    url,
                    headers={"Authorization": f"Bearer {self._api_key}"},
                )
                with self._opener.open(health_req, timeout=2.0) as resp:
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
        repeat_penalty: float | None = None,
        timeout_s: float = 45.0,
        enable_thinking: bool | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> str:
        """Send a synchronous OpenAI-compatible chat completion request to local llama-server."""
        body: dict[str, Any] = {
            "messages": messages,
            "max_tokens": max(1, int(max_tokens)),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "stream": False,
        }
        if repeat_penalty is not None:
            body["repeat_penalty"] = float(repeat_penalty)
        if enable_thinking is not None:
            body["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}
        if extra_body:
            for k, v in extra_body.items():
                if k == "chat_template_kwargs" and isinstance(v, dict) and isinstance(body.get(k), dict):
                    body[k].update(v)
                else:
                    body[k] = v

        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")

        with self._lock:
            if self._closed or self._proc is None or self._proc.poll() is not None:
                raise RuntimeError("ManagedLlamaServer is closed or not running.")
            req = urllib.request.Request(
                f"{self.base_url}/v1/chat/completions",
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self._api_key}",
                },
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
        self._terminate_proc(proc)

    def __enter__(self) -> "ManagedLlamaServer":
        return self

    def __exit__(self, *_args) -> None:
        self.close()
