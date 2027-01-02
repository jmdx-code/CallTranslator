"""GitHub Releases / HTTP incremental hot-update, strict SHA-256 verification, and atomic swap/rollback."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .config import AppConfig, load_config
from .portable import get_app_dir, get_cache_dir, get_data_dir, get_models_dir, get_portable_root

_SEMVER_RE = re.compile(
    r"^\s*v?(\d+)\.(\d+)\.(\d+)(?:[+-][0-9A-Za-z._+-]+)?\s*$",
    re.IGNORECASE,
)
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_REPO_SLUG_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_CHUNK_SIZE = 65536
_MAX_MANIFEST_BYTES = 2 * 1024 * 1024  # 2 MiB
_MAX_EXTRACT_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB zip-bomb guard


class UpdateVerificationError(RuntimeError):
    """Raised when update manifest, checksum, byte size, or archive path safety check fails."""


@dataclass(slots=True)
class UpdateManifest:
    """Release manifest describing a delta or full app/ update package."""

    version: str
    min_base_version: str = "0.0.0"
    patch_type: str = "delta"  # "delta" | "full"
    asset_name: str = ""
    download_url: str = ""
    sha256: str = ""
    size: int = 0
    removed_files: list[str] = field(default_factory=list)
    release_notes: str = ""
    published_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "UpdateManifest":
        if not isinstance(raw, dict):
            raise UpdateVerificationError("更新清单格式无效：必须是 JSON 对象")
        version = str(raw.get("version") or "").strip()
        if not version:
            raise UpdateVerificationError("更新清单缺少 version 字段")
        parse_semver(version)

        patch_type = str(raw.get("patch_type") or "delta").strip().lower()
        if patch_type not in ("delta", "full"):
            raise UpdateVerificationError(f"不支持的补丁类型: {patch_type!r}")

        min_base = str(raw.get("min_base_version") or "0.0.0").strip()
        parse_semver(min_base)

        asset_name = str(raw.get("asset_name") or f"app-v{version.lstrip('vV')}.zip").strip()
        download_url = str(raw.get("download_url") or "").strip()
        sha256 = str(raw.get("sha256") or "").strip().lower()
        size = int(raw.get("size") or 0)
        removed_raw = raw.get("removed_files") or []
        if not isinstance(removed_raw, list):
            raise UpdateVerificationError("更新清单 removed_files 字段必须是列表")
        removed_files = [str(item) for item in removed_raw if str(item).strip()]

        return cls(
            version=version.lstrip("vV"),
            min_base_version=min_base.lstrip("vV"),
            patch_type=patch_type,
            asset_name=asset_name,
            download_url=download_url,
            sha256=sha256,
            size=max(0, size),
            removed_files=removed_files,
            release_notes=str(raw.get("release_notes") or ""),
            published_at=str(raw.get("published_at") or ""),
        )


@dataclass(slots=True)
class UpdateCheckResult:
    """Result of comparing local version against remote UpdateManifest."""

    update_available: bool
    current_version: str
    latest_version: str
    compatible: bool = True
    requires_full_download: bool = False
    manifest: UpdateManifest | None = None
    manifest_url: str = ""
    reason: str = ""


@dataclass(slots=True)
class PendingUpdateState:
    """Persisted state machine record stored in <data_dir>/update_pending.json."""

    status: str  # "staged" | "swapped" | "confirmed" | "rolled_back" | "failed"
    previous_version: str
    target_version: str
    sha256: str = ""
    patch_type: str = "delta"
    attempts: int = 0
    max_attempts: int = 1
    staged_at: str = ""
    updated_at: str = ""
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "PendingUpdateState":
        if not isinstance(raw, dict):
            raise UpdateVerificationError("update_pending.json 格式无效")
        return cls(
            status=str(raw.get("status") or "").strip(),
            previous_version=str(raw.get("previous_version") or "0.0.0").strip(),
            target_version=str(raw.get("target_version") or "0.0.0").strip(),
            sha256=str(raw.get("sha256") or "").strip().lower(),
            patch_type=str(raw.get("patch_type") or "delta").strip().lower(),
            attempts=max(0, int(raw.get("attempts") or 0)),
            max_attempts=max(1, int(raw.get("max_attempts") or 1)),
            staged_at=str(raw.get("staged_at") or ""),
            updated_at=str(raw.get("updated_at") or ""),
            error=str(raw.get("error") or ""),
        )


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_semver(version: str) -> tuple[int, int, int]:
    """Parse semantic version string like '0.2.0' or 'v1.2.3' into (major, minor, patch)."""
    m = _SEMVER_RE.match(str(version or ""))
    if not m:
        raise UpdateVerificationError(f"无效的语义化版本号: {version!r}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def compare_versions(a: str, b: str) -> int:
    """Compare two semantic versions: -1 if a < b, 0 if a == b, 1 if a > b."""
    va = parse_semver(a)
    vb = parse_semver(b)
    if va < vb:
        return -1
    if va > vb:
        return 1
    return 0


def _get_current_version() -> str:
    from .. import __version__

    return str(__version__).strip() or "0.2.0"


def _is_loopback_url(url: str) -> bool:
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").strip().lower()
    return host in ("127.0.0.1", "localhost", "::1")


def _validate_update_url(url: str) -> str:
    """Enforce HTTPS for remote update URLs (allow HTTP only on loopback for local tests)."""
    cleaned = str(url or "").strip()
    parsed = urllib.parse.urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise UpdateVerificationError(f"非法的更新地址（缺少主机名）: {url!r}")
    if scheme == "https":
        return cleaned
    if scheme == "http" and _is_loopback_url(cleaned):
        return cleaned
    raise UpdateVerificationError(f"不安全的更新地址协议（仅允许 HTTPS）: {url!r}")


class _SafeUpdateRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Validate every HTTP redirect target (block HTTPS->HTTP downgrade & non-HTTPS/SSRF redirects)."""

    def __init__(self, initial_url: str) -> None:
        super().__init__()
        self._initial_scheme = (urllib.parse.urlparse(initial_url).scheme or "").lower()

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        target = urllib.parse.urljoin(req.full_url, str(newurl))
        safe_target = _validate_update_url(target)
        target_scheme = (urllib.parse.urlparse(safe_target).scheme or "").lower()
        if self._initial_scheme == "https" and target_scheme != "https":
            raise UpdateVerificationError(f"拒绝从 HTTPS 降级重定向到非 HTTPS 地址: {target!r}")
        return super().redirect_request(req, fp, code, msg, headers, safe_target)


def _build_opener(url: str) -> urllib.request.OpenerDirector:
    redirect_handler = _SafeUpdateRedirectHandler(url)
    # Strictly bypass any system/VPN HTTP proxy for local 127.0.0.1/localhost servers
    if _is_loopback_url(url):
        return urllib.request.build_opener(urllib.request.ProxyHandler({}), redirect_handler)
    return urllib.request.build_opener(redirect_handler)


def resolve_manifest_url(cfg: AppConfig) -> str:
    """Resolve remote manifest.json URL from AppConfig."""
    direct = str(getattr(cfg, "update_manifest_url", "") or "").strip()
    if direct:
        return _validate_update_url(direct)
    repo = str(getattr(cfg, "update_repo", "") or "jmdx-code/CallTranslator").strip().strip("/")
    if not _REPO_SLUG_RE.match(repo) or ".." in repo:
        raise UpdateVerificationError(f"非法的更新仓库配置: {repo!r}")
    owner, name = repo.split("/", 1)
    if owner in (".", "..") or name in (".", ".."):
        raise UpdateVerificationError(f"非法的更新仓库配置: {repo!r}")
    return f"https://github.com/{repo}/releases/latest/download/manifest.json"


def _read_app_version(app_dir: Path) -> str:
    version_file = app_dir / "version.json"
    if version_file.is_file():
        try:
            raw = json.loads(version_file.read_text(encoding="utf-8-sig"))
            if isinstance(raw, dict):
                ver = str(raw.get("version") or "").strip()
                if ver:
                    return ver.lstrip("vV")
        except Exception:
            pass
    return _get_current_version().lstrip("vV")


def _resolve_root_dirs(portable_root: Path | None = None) -> tuple[Path, Path, Path, Path, Path]:
    """Return (root, app_dir, data_dir, models_dir, cache_dir)."""
    if portable_root is not None:
        root = Path(portable_root).expanduser().resolve()
        return root, root / "app", root / "data", root / "models", root / "cache"

    root = get_portable_root().resolve()
    app_candidate = root / "app"
    app_dir = app_candidate if app_candidate.is_dir() else get_app_dir().resolve()
    return root, app_dir, get_data_dir().resolve(), get_models_dir().resolve(), get_cache_dir().resolve()


def get_pending_update_path(portable_root: Path | None = None) -> Path:
    _, _, data_dir, _, _ = _resolve_root_dirs(portable_root)
    return data_dir / "update_pending.json"


def load_pending_update_state(portable_root: Path | None = None) -> PendingUpdateState | None:
    path = get_pending_update_path(portable_root)
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    return PendingUpdateState.from_dict(raw)


def save_pending_update_state(
    state: PendingUpdateState,
    portable_root: Path | None = None,
) -> Path:
    path = get_pending_update_path(portable_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _fetch_json(url: str, timeout_s: float = 15.0) -> dict[str, Any]:
    safe_url = _validate_update_url(url)
    opener = _build_opener(safe_url)
    req = urllib.request.Request(
        safe_url,
        headers={
            "Accept": "application/json",
            "User-Agent": f"CallTranslator/{_get_current_version()}",
        },
    )
    with opener.open(req, timeout=timeout_s) as resp:
        raw_bytes = resp.read(_MAX_MANIFEST_BYTES + 1)
    if len(raw_bytes) > _MAX_MANIFEST_BYTES:
        raise UpdateVerificationError(f"更新清单体积超出安全上限 ({_MAX_MANIFEST_BYTES} bytes): {safe_url}")
    try:
        payload = json.loads(raw_bytes.decode("utf-8-sig"))
    except Exception as exc:
        raise UpdateVerificationError(f"无法解析更新清单 JSON ({safe_url}): {exc}") from exc
    if not isinstance(payload, dict):
        raise UpdateVerificationError(f"更新清单 JSON 根节点必须是对象: {safe_url}")
    return payload


def check_for_updates(
    cfg: AppConfig | None = None,
    *,
    current_version: str | None = None,
    timeout_s: float = 15.0,
) -> UpdateCheckResult:
    """Fetch remote manifest.json and compare semantic versions + delta min_base_version."""
    config = cfg or load_config()
    cur_ver = (current_version or _get_current_version()).strip().lstrip("vV")
    parse_semver(cur_ver)

    manifest_url = resolve_manifest_url(config)
    payload = _fetch_json(manifest_url, timeout_s=timeout_s)

    # Support GitHub Releases API JSON (/repos/{owner}/{repo}/releases/latest) transparently
    if "assets" in payload and "version" not in payload and isinstance(payload["assets"], list):
        manifest_asset_url = ""
        for asset in payload["assets"]:
            if isinstance(asset, dict) and str(asset.get("name") or "").strip() == "manifest.json":
                manifest_asset_url = str(asset.get("browser_download_url") or "").strip()
                break
        if not manifest_asset_url:
            raise UpdateVerificationError("GitHub Release 未包含 manifest.json 附件")
        manifest_url = manifest_asset_url
        payload = _fetch_json(manifest_url, timeout_s=timeout_s)

    manifest = UpdateManifest.from_dict(payload)
    if not manifest.download_url:
        manifest.download_url = urllib.parse.urljoin(manifest_url, manifest.asset_name)

    cmp_latest = compare_versions(manifest.version, cur_ver)
    if cmp_latest <= 0:
        return UpdateCheckResult(
            update_available=False,
            current_version=cur_ver,
            latest_version=manifest.version,
            compatible=True,
            requires_full_download=False,
            manifest=manifest,
            manifest_url=manifest_url,
            reason=f"当前已是最新版本 v{cur_ver}",
        )

    compatible = True
    requires_full = False
    reason = f"发现新版本 v{manifest.version}"
    if manifest.patch_type == "delta" and compare_versions(cur_ver, manifest.min_base_version) < 0:
        compatible = False
        requires_full = True
        reason = (
            f"当前版本 v{cur_ver} 低于增量补丁最低基线要求 v{manifest.min_base_version}，"
            "请下载完整便携包"
        )

    return UpdateCheckResult(
        update_available=True,
        current_version=cur_ver,
        latest_version=manifest.version,
        compatible=compatible,
        requires_full_download=requires_full,
        manifest=manifest,
        manifest_url=manifest_url,
        reason=reason,
    )


def _sanitize_asset_name(asset_name: str) -> str:
    raw = str(asset_name or "").strip()
    if not raw or "/" in raw or "\\" in raw or ":" in raw or raw in (".", ".."):
        raise UpdateVerificationError(f"非法的更新包文件名: {asset_name!r}")
    return raw


def _parse_total_from_content_range(header_val: str | None) -> int:
    if not header_val:
        return 0
    # Format: "bytes 100-199/500"
    m = re.search(r"/(\d+)\s*$", header_val.strip())
    return int(m.group(1)) if m else 0


def download_update_package(
    manifest: UpdateManifest,
    cache_dir: Path | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
    *,
    timeout_s: float = 60.0,
) -> Path:
    """Download update zip to <cache_dir>/update/<asset_name>.part with HTTP Range resume."""
    if not manifest.download_url:
        raise UpdateVerificationError("更新清单缺少 download_url")
    safe_download_url = _validate_update_url(manifest.download_url)

    asset_name = _sanitize_asset_name(manifest.asset_name)
    base_cache = Path(cache_dir).expanduser().resolve() if cache_dir is not None else get_cache_dir().resolve()
    update_dir = base_cache / "update"
    update_dir.mkdir(parents=True, exist_ok=True)

    part_path = update_dir / f"{asset_name}.part"
    final_path = update_dir / asset_name

    existing_size = part_path.stat().st_size if part_path.is_file() else 0
    if manifest.size > 0 and existing_size > manifest.size:
        part_path.unlink(missing_ok=True)
        existing_size = 0

    if manifest.size > 0 and existing_size == manifest.size:
        os.replace(part_path, final_path)
        if progress_cb is not None:
            progress_cb(existing_size, manifest.size)
        return final_path

    opener = _build_opener(safe_download_url)

    def _open_stream(offset: int):
        headers = {"User-Agent": f"CallTranslator/{_get_current_version()}"}
        if offset > 0:
            headers["Range"] = f"bytes={offset}-"
        req = urllib.request.Request(safe_download_url, headers=headers)
        return opener.open(req, timeout=timeout_s)

    try:
        resp = _open_stream(existing_size)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and existing_size > 0:
            part_path.unlink(missing_ok=True)
            existing_size = 0
            resp = _open_stream(0)
        else:
            raise

    with resp:
        status = int(getattr(resp, "status", 200))
        content_len = int(resp.headers.get("Content-Length") or 0)
        range_total = _parse_total_from_content_range(resp.headers.get("Content-Range"))

        if status == 206 and existing_size > 0:
            mode = "ab"
            downloaded = existing_size
            total_bytes = range_total or manifest.size or (existing_size + content_len)
        else:
            mode = "wb"
            downloaded = 0
            total_bytes = manifest.size or content_len

        max_download_bytes = min(manifest.size, _MAX_EXTRACT_BYTES) if manifest.size > 0 else _MAX_EXTRACT_BYTES
        with part_path.open(mode) as fh:
            while True:
                chunk = resp.read(_CHUNK_SIZE)
                if not chunk:
                    break
                downloaded += len(chunk)
                if downloaded > max_download_bytes:
                    fh.close()
                    part_path.unlink(missing_ok=True)
                    raise UpdateVerificationError(
                        f"更新包下载体积超出安全上限 ({max_download_bytes} bytes)，已中止下载"
                    )
                fh.write(chunk)
                if progress_cb is not None:
                    progress_cb(downloaded, total_bytes)

    os.replace(part_path, final_path)
    return final_path


def verify_file_sha256(
    pkg_path: Path | str,
    expected_sha256: str,
    expected_size: int | None = 0,
) -> str:
    """Verify streaming SHA-256 and exact byte size; delete file immediately on mismatch."""
    path = Path(pkg_path)
    if not path.is_file():
        raise UpdateVerificationError(f"更新包文件不存在: {path}")

    norm_expected = str(expected_sha256 or "").strip().lower()
    if not _SHA256_HEX_RE.match(norm_expected):
        path.unlink(missing_ok=True)
        raise UpdateVerificationError("SHA-256 校验失败，已拒绝安装更新包")

    actual_size = path.stat().st_size
    if expected_size is not None and int(expected_size) > 0 and actual_size != int(expected_size):
        path.unlink(missing_ok=True)
        raise UpdateVerificationError("SHA-256 校验失败，已拒绝安装更新包")

    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)

    actual_hex = digest.hexdigest().lower()
    if not hmac.compare_digest(actual_hex, norm_expected):
        path.unlink(missing_ok=True)
        raise UpdateVerificationError("SHA-256 校验失败，已拒绝安装更新包")
    return actual_hex


def _resolve_safe_target(base_dir: Path, raw_rel_path: str) -> Path:
    """Resolve a zip/manifest relative path strictly inside base_dir (reject zip-slip & traversal)."""
    normalized = str(raw_rel_path or "").replace("\\", "/").strip()
    if not normalized:
        raise UpdateVerificationError(f"检测到空路径或非法路径: {raw_rel_path!r}")
    if normalized.startswith("/") or re.match(r"^[A-Za-z]:", normalized):
        raise UpdateVerificationError(f"检测到绝对路径穿越尝试: {raw_rel_path!r}")

    parts = [p for p in normalized.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        raise UpdateVerificationError(f"检测到非法路径穿越: {raw_rel_path!r}")

    base_resolved = base_dir.resolve()
    target = (base_resolved.joinpath(*parts)).resolve()
    try:
        target.relative_to(base_resolved)
    except ValueError as exc:
        raise UpdateVerificationError(f"检测到逃逸目标目录的路径: {raw_rel_path!r}") from exc
    if target == base_resolved:
        raise UpdateVerificationError(f"禁止直接覆盖根目录: {raw_rel_path!r}")
    return target


def write_apply_update_script(portable_root: Path | None = None) -> Path:
    """Write out-of-process PowerShell swap/rollback helper into <cache>/update/apply_update.ps1."""
    root, _, _, _, cache_dir = _resolve_root_dirs(portable_root)
    update_dir = cache_dir / "update"
    update_dir.mkdir(parents=True, exist_ok=True)
    script_path = update_dir / "apply_update.ps1"

    ps_body = r"""param(
    [string]$PortableRoot = "",
    [int]$WaitPid = 0,
    [switch]$Rollback,
    [switch]$Relaunch
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($PortableRoot)) {
    $PortableRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
}
$PortableRoot = (Resolve-Path $PortableRoot).Path

if ($WaitPid -gt 0) {
    $deadline = (Get-Date).AddSeconds(20)
    while ((Get-Date) -lt $deadline) {
        $p = Get-Process -Id $WaitPid -ErrorAction SilentlyContinue
        if ($null -eq $p) {
            break
        }
        Start-Sleep -Milliseconds 120
    }
    Start-Sleep -Milliseconds 200
}

$AppDir = Join-Path $PortableRoot "app"
$AppNext = Join-Path $PortableRoot "app_next"
$AppBak = Join-Path $PortableRoot "app_bak"
$PendingPath = Join-Path $PortableRoot "data\update_pending.json"
$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)

function Move-WithRetry {
    param([string]$Src, [string]$Dst)
    for ($i = 0; $i -lt 25; $i++) {
        try {
            Move-Item -LiteralPath $Src -Destination $Dst -Force
            return
        } catch {
            if ($i -eq 24) {
                throw
            }
            Start-Sleep -Milliseconds 150
        }
    }
}

function Read-PendingState {
    if (-not (Test-Path -LiteralPath $PendingPath)) {
        return $null
    }
    $txt = [System.IO.File]::ReadAllText($PendingPath, [System.Text.Encoding]::UTF8)
    return ($txt | ConvertFrom-Json)
}

function Write-PendingState {
    param($StateObj)
    $parent = Split-Path -Parent $PendingPath
    if (-not (Test-Path -LiteralPath $parent)) {
        New-Item -ItemType Directory -Path $parent -Force | Out-Null
    }
    $json = $StateObj | ConvertTo-Json -Depth 6
    [System.IO.File]::WriteAllText($PendingPath, $json, $Utf8NoBom)
}

$state = Read-PendingState
$nowIso = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")

if (-not $Rollback -and $null -ne $state) {
    if ($state.status -eq "swapped" -and [int]$state.attempts -ge [int]$state.max_attempts) {
        $Rollback = $true
    }
}

if ($Rollback) {
    if (Test-Path -LiteralPath $AppBak) {
        if (Test-Path -LiteralPath $AppDir) {
            $rawVer = if ($null -ne $state -and $state.target_version) { [string]$state.target_version } else { "unknown" }
            $targetVer = ($rawVer.Trim().TrimStart("v", "V") -replace '[^0-9A-Za-z._-]', '_').Trim('._-')
            if ([string]::IsNullOrWhiteSpace($targetVer)) { $targetVer = "unknown" }
            $failedDir = Join-Path $PortableRoot ("app_failed_v" + $targetVer)
            if (Test-Path -LiteralPath $failedDir) {
                $failedDir = Join-Path $PortableRoot ("app_failed_v" + $targetVer + "_" + (Get-Date -Format "yyyyMMddHHmmss"))
            }
            Move-WithRetry -Src $AppDir -Dst $failedDir
        }
        Move-WithRetry -Src $AppBak -Dst $AppDir
        if ($null -ne $state) {
            $state.status = "rolled_back"
            $state.updated_at = $nowIso
            Write-PendingState -StateObj $state
        }
    }
} elseif ((Test-Path -LiteralPath $AppNext) -and ($null -eq $state -or $state.status -eq "staged")) {
    if (Test-Path -LiteralPath $AppBak) {
        Remove-Item -LiteralPath $AppBak -Recurse -Force
    }
    if (Test-Path -LiteralPath $AppDir) {
        Move-WithRetry -Src $AppDir -Dst $AppBak
    }
    try {
        Move-WithRetry -Src $AppNext -Dst $AppDir
    } catch {
        if ((Test-Path -LiteralPath $AppBak) -and -not (Test-Path -LiteralPath $AppDir)) {
            Move-WithRetry -Src $AppBak -Dst $AppDir
        }
        throw
    }
    if ($null -ne $state) {
        $state.status = "swapped"
        $state.attempts = 0
        $state.updated_at = $nowIso
        Write-PendingState -StateObj $state
    }
}

if ($Relaunch) {
    $rootExe = Join-Path $PortableRoot "CallTranslator.exe"
    $appExe = Join-Path $AppDir "CallTranslator.exe"
    if (Test-Path -LiteralPath $rootExe) {
        Start-Process -FilePath $rootExe -WorkingDirectory $PortableRoot
    } elseif (Test-Path -LiteralPath $appExe) {
        Start-Process -FilePath $appExe -WorkingDirectory $AppDir
    }
}
"""
    script_path.write_text(ps_body, encoding="utf-8")
    return script_path


def stage_update(
    pkg_path: Path | str,
    manifest: UpdateManifest,
    portable_root: Path | None = None,
    *,
    previous_version: str | None = None,
) -> Path:
    """Verify pkg_path, assemble app_next/ safely (delta or full), and write update_pending.json."""
    pkg = Path(pkg_path)
    verify_file_sha256(pkg, manifest.sha256, manifest.size)

    root, app_dir, _, _, _ = _resolve_root_dirs(portable_root)
    prev_ver = (previous_version or _read_app_version(app_dir)).strip().lstrip("vV")
    app_next = root / "app_next"

    if app_next.exists():
        shutil.rmtree(app_next)

    try:
        if manifest.patch_type == "delta":
            if app_dir.is_dir():
                shutil.copytree(app_dir, app_next, symlinks=False)
            else:
                app_next.mkdir(parents=True, exist_ok=True)
            for rel in manifest.removed_files:
                target = _resolve_safe_target(app_next, rel)
                if target.is_file() or target.is_symlink():
                    target.unlink()
                elif target.is_dir():
                    shutil.rmtree(target)
        else:
            app_next.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(pkg, "r") as zf:
            infos = zf.infolist()
            # Pass 1: validate EVERY archive entry before extracting any byte
            validated: list[tuple[zipfile.ZipInfo, Path | None]] = []
            total_uncompressed = 0
            for info in infos:
                # Reject symlinks stored inside zip archives
                mode_type = (info.external_attr >> 16) & 0o170000
                if mode_type == 0o120000:
                    raise UpdateVerificationError(f"禁止更新包包含符号链接: {info.filename!r}")
                total_uncompressed += max(0, int(info.file_size))
                if total_uncompressed > _MAX_EXTRACT_BYTES:
                    raise UpdateVerificationError("更新包解压体积超出安全上限，已拒绝解压")
                norm = info.filename.replace("\\", "/").strip("/")
                if not norm:
                    validated.append((info, None))
                    continue
                target = _resolve_safe_target(app_next, info.filename)
                validated.append((info, target))

            # Pass 2: extract cleanly into app_next/ while enforcing actual decompressed byte limit
            actual_extracted = 0
            for info, target in validated:
                if target is None:
                    continue
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, target.open("wb") as dst:
                    while True:
                        chunk = src.read(_CHUNK_SIZE)
                        if not chunk:
                            break
                        actual_extracted += len(chunk)
                        if actual_extracted > _MAX_EXTRACT_BYTES:
                            raise UpdateVerificationError("更新包实际解压体积超出安全上限，已拒绝解压")
                        dst.write(chunk)
    except Exception:
        if app_next.exists():
            shutil.rmtree(app_next, ignore_errors=True)
        raise

    now_iso = _utc_now_iso()
    state = PendingUpdateState(
        status="staged",
        previous_version=prev_ver,
        target_version=manifest.version,
        sha256=manifest.sha256.lower(),
        patch_type=manifest.patch_type,
        attempts=0,
        max_attempts=1,
        staged_at=now_iso,
        updated_at=now_iso,
    )
    save_pending_update_state(state, portable_root=root)
    write_apply_update_script(portable_root=root)
    return app_next


def apply_staged_swap(portable_root: Path | None = None) -> PendingUpdateState:
    """Atomically swap app/ -> app_bak/ and app_next/ -> app/ without touching data/ or models/."""
    root, app_dir, _, _, _ = _resolve_root_dirs(portable_root)
    app_next = root / "app_next"
    app_bak = root / "app_bak"
    if not app_next.is_dir():
        raise FileNotFoundError(f"待切换更新目录不存在: {app_next}")

    state = load_pending_update_state(portable_root=root)
    if state is None:
        state = PendingUpdateState(
            status="staged",
            previous_version=_read_app_version(app_dir),
            target_version=_read_app_version(app_next),
        )

    if app_bak.exists():
        shutil.rmtree(app_bak)

    moved_old_to_bak = False
    if app_dir.is_dir():
        app_dir.rename(app_bak)
        moved_old_to_bak = True

    try:
        app_next.rename(app_dir)
    except Exception:
        if moved_old_to_bak and app_bak.is_dir() and not app_dir.exists():
            app_bak.rename(app_dir)
        raise

    state.status = "swapped"
    state.attempts = 0
    state.updated_at = _utc_now_iso()
    save_pending_update_state(state, portable_root=root)
    return state


def rollback_failed_update(
    portable_root: Path | None = None,
    *,
    error: str = "",
) -> PendingUpdateState:
    """Restore app_bak/ -> app/ and quarantine failed app/ as app_failed_vX.Y.Z/."""
    root, app_dir, _, _, _ = _resolve_root_dirs(portable_root)
    app_bak = root / "app_bak"
    if not app_bak.is_dir():
        raise FileNotFoundError(f"回滚备份目录不存在: {app_bak}")

    state = load_pending_update_state(portable_root=root)
    if state is None:
        state = PendingUpdateState(
            status="swapped",
            previous_version=_read_app_version(app_bak),
            target_version=_read_app_version(app_dir),
        )

    if app_dir.is_dir():
        raw_ver_tag = str(state.target_version or "unknown").strip().lstrip("vV")
        ver_tag = re.sub(r"[^0-9A-Za-z._-]", "_", raw_ver_tag).strip("._-") or "unknown"
        failed_dir = _resolve_safe_target(root, f"app_failed_v{ver_tag}")
        if failed_dir.exists():
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
            failed_dir = _resolve_safe_target(root, f"app_failed_v{ver_tag}_{stamp}")
        app_dir.rename(failed_dir)

    app_bak.rename(app_dir)

    state.status = "rolled_back"
    state.updated_at = _utc_now_iso()
    if error:
        state.error = error
    save_pending_update_state(state, portable_root=root)
    return state


def confirm_update_healthy(portable_root: Path | None = None) -> PendingUpdateState | None:
    """Mark an active swapped update as confirmed healthy after startup succeeds."""
    root, _, _, _, _ = _resolve_root_dirs(portable_root)
    state = load_pending_update_state(portable_root=root)
    if state is None:
        return None
    if state.status == "swapped":
        state.status = "confirmed"
        state.updated_at = _utc_now_iso()
        save_pending_update_state(state, portable_root=root)
    return state


def check_pending_rollback_on_direct_launch(
    portable_root: Path | None = None,
    *,
    spawn_helper: bool = True,
) -> bool:
    """Guard direct CallTranslator.exe launches against repeated boot crashes after an update.

    Returns True when a previous boot failed and an out-of-process PowerShell rollback
    has been triggered (caller must exit immediately so app/ can be unlocked).
    """
    root, _, _, _, _ = _resolve_root_dirs(portable_root)
    state = load_pending_update_state(portable_root=root)
    if state is None or state.status != "swapped":
        return False

    if state.attempts >= state.max_attempts:
        app_bak = root / "app_bak"
        if not app_bak.is_dir():
            return False
        script_path = write_apply_update_script(portable_root=root)
        if spawn_helper and sys.platform == "win32":
            creationflags = (
                getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
                | getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
            )
            subprocess.Popen(
                [
                    "powershell",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(script_path),
                    "-PortableRoot",
                    str(root),
                    "-Rollback",
                    "-WaitPid",
                    str(os.getpid()),
                    "-Relaunch",
                ],
                cwd=str(root),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creationflags,
            )
        return True

    state.attempts += 1
    state.updated_at = _utc_now_iso()
    save_pending_update_state(state, portable_root=root)
    return False
