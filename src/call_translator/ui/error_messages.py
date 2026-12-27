"""Human-friendly Chinese error translation & dialog helpers for CallTranslator UI."""

from __future__ import annotations

import re
from typing import Any

from PySide6.QtWidgets import QMessageBox, QWidget


_ACTION_ZH_LABELS: dict[str, str] = {
    "start": "启动实时翻译",
    "stop": "停止翻译",
    "download": "下载模型",
    "model_download": "下载模型",
    "switch_mode": "切换使用场景",
    "switch_tier": "切换模型档位",
    "switch_lang": "切换语言对",
    "update": "检查更新",
}


def resolve_action_label_zh(action: str) -> str:
    """Convert internal worker labels (e.g. 'switch_lang:zh->ja') to clean Chinese."""
    raw = (action or "").strip()
    if not raw:
        return ""
    prefix = raw.split(":", 1)[0].strip().lower()
    if prefix in _ACTION_ZH_LABELS:
        return _ACTION_ZH_LABELS[prefix]
    return raw


def format_bytes_zh(num_bytes: int | float) -> str:
    """Format byte count as human-readable KB / MB / GB."""
    val = max(0.0, float(num_bytes or 0.0))
    if val >= 1024.0 ** 3:
        return f"{val / (1024.0 ** 3):.2f} GB"
    if val >= 1024.0 ** 2:
        return f"{val / (1024.0 ** 2):.1f} MB"
    if val >= 1024.0:
        return f"{val / 1024.0:.0f} KB"
    return f"{int(val)} B"


def format_speed_zh(speed_bps: float) -> str:
    """Format transfer speed as MB/s or KB/s."""
    spd = max(0.0, float(speed_bps or 0.0))
    if spd <= 0.0:
        return "计算中..."
    if spd >= 1024.0 ** 2:
        return f"{spd / (1024.0 ** 2):.1f} MB/s"
    if spd >= 1024.0:
        return f"{spd / 1024.0:.0f} KB/s"
    return f"{int(spd)} B/s"


def format_eta_zh(eta_s: float | None) -> str:
    """Format estimated remaining seconds into calm Chinese text."""
    if eta_s is None or eta_s < 0 or eta_s > 86400 * 7:
        return "估算中..."
    secs = int(round(eta_s))
    if secs <= 1:
        return "即将完成"
    if secs < 60:
        return f"剩余约 {secs} 秒"
    mins, rem = divmod(secs, 60)
    if mins < 60:
        return f"剩余约 {mins} 分 {rem} 秒" if rem > 0 else f"剩余约 {mins} 分钟"
    hours, rem_m = divmod(mins, 60)
    return f"剩余约 {hours} 小时 {rem_m} 分"


def is_cancelled_error(exc_or_msg: BaseException | str) -> bool:
    """Return True when an exception or message represents a user cancellation."""
    if isinstance(exc_or_msg, BaseException):
        cls_name = type(exc_or_msg).__name__.lower()
        if "cancel" in cls_name:
            return True
    raw = str(exc_or_msg or "").strip().lower()
    return any(tok in raw for tok in ("已取消", "用户取消", "cancelled by user", "download cancelled", "download canceled"))


def format_user_friendly_error_zh(
    exc_or_msg: BaseException | str,
    *,
    action_zh: str = "",
) -> tuple[str, str]:
    """Translate raw Python/OS/network/audio/GPU exceptions into (friendly_zh, tech_details).

    Returns:
        (friendly_zh, tech_details):
          - friendly_zh: 100% Chinese, calm, actionable guidance (no raw stack traces).
          - tech_details: raw exception type & message for optional collapsible details.
    """
    action_label = resolve_action_label_zh(action_zh)
    prefix = f"{action_label}失败：" if action_label else ""

    if isinstance(exc_or_msg, BaseException):
        cls_name = type(exc_or_msg).__name__
        raw_msg = str(exc_or_msg).strip() or cls_name
        tech_details = f"{cls_name}: {raw_msg}" if raw_msg != cls_name else cls_name
    else:
        cls_name = ""
        raw_msg = str(exc_or_msg or "").strip()
        tech_details = raw_msg or "Unknown error"

    low = f"{cls_name} {raw_msg}".lower()

    # 1. User cancelled
    if is_cancelled_error(exc_or_msg):
        return ("已取消本次操作，未对当前配置造成影响。", tech_details)

    # 2. Disk full (WinError 112 / ENOSPC)
    if (
        isinstance(exc_or_msg, OSError) and getattr(exc_or_msg, "errno", None) == 28
    ) or any(
        tok in low
        for tok in (
            "no space left on device",
            "winerror 112",
            "errno 28",
            "enospc",
            "disk full",
            "not enough space",
            "磁盘空间不足",
            "空间不足",
        )
    ):
        return (
            f"{prefix}磁盘剩余空间不足，无法写入或解压模型文件。\n\n"
            "建议处理方式：\n"
            "• 请清理当前软件所在磁盘（建议至少预留 4–6 GB 可用空间）\n"
            "• 可在「模型中心」点击「清理未用模型」释放旧模型空间后再试",
            tech_details,
        )

    # 3. File permission / antivirus lock
    if isinstance(exc_or_msg, PermissionError) or any(
        tok in low
        for tok in (
            "permissionerror",
            "permission denied",
            "access is denied",
            "winerror 5",
            "winerror 32",
            "拒绝访问",
            "另一个程序正在使用此文件",
        )
    ):
        return (
            f"{prefix}软件目录没有写入权限，或文件正被系统/杀毒软件占用。\n\n"
            "建议处理方式：\n"
            "• 建议将软件解压到桌面或 D 盘普通文件夹（避免放在 C:\\Program Files）\n"
            "• 如杀毒软件拦截，请将软件目录加入信任区后重试",
            tech_details,
        )

    # 4. Network / timeout / DNS / SSL / proxy
    if any(
        tok in low
        for tok in (
            "connectionerror",
            "connecttimeout",
            "readtimeout",
            "timeout",
            "timed out",
            "gaierror",
            "getaddrinfo failed",
            "nameresolutionerror",
            "urlerror",
            "sslerror",
            "certificate_verify_failed",
            "proxyerror",
            "remotedisconnected",
            "httpsconnectionpool",
            "httpconnectionpool",
            "max retries exceeded",
            "winerror 10054",
            "winerror 10060",
            "winerror 11001",
            "connection reset",
            "connection aborted",
            "connection refused",
            "network is unreachable",
            "http error 429",
            "http error 502",
            "http error 503",
            "http error 504",
            "502 bad gateway",
            "503 service unavailable",
            "504 gateway",
            "huggingface",
            "offline mode",
            "hf_hub_offline",
        )
    ):
        return (
            f"{prefix}网络连接不稳定或暂时无法连接模型下载服务器。\n\n"
            "建议处理方式：\n"
            "• 请检查网络是否畅通（如使用代理/加速器，请确认可正常访问）\n"
            "• 稍后重新点击「开始」会自动续传，无需重新下载已完成的部分",
            tech_details,
        )

    # 5. Remote artifact not found / unauthorized (401/403/404)
    if any(
        tok in low
        for tok in (
            "repositorynotfound",
            "entrynotfound",
            "localentrynotfound",
            "http error 404",
            "http error 403",
            "http error 401",
            "404 client error",
            "403 client error",
        )
    ):
        return (
            f"{prefix}未能从模型仓库获取到所需文件。\n\n"
            "建议处理方式：\n"
            "• 请点击顶部「检查更新」确认当前为最新版本\n"
            "• 或在「模型中心」检查仓库地址与网络设置后重试",
            tech_details,
        )

    # 6. VRAM / GPU OOM
    if any(
        tok in low
        for tok in (
            "out of memory",
            "vk_error_out_of_device_memory",
            "cuda out of memory",
            "failed to allocate",
            "insufficient vram",
            "显存不足",
            "爆显存",
        )
    ):
        return (
            f"{prefix}显卡当前可用显存不足，已自动中止加载并释放显存。\n\n"
            "建议处理方式：\n"
            "• 请先关闭游戏、视频剪辑或占用显卡的浏览器标签页\n"
            "• 或在顶部档位下拉框切换为「省显存轻快」后再点击开始",
            tech_details,
        )

    # 7. Audio / WASAPI / PortAudio / Virtual cable errors
    if any(
        tok in low
        for tok in (
            "portaudio",
            "sounddevice",
            "wasapi",
            "loopback",
            "paerrorcode",
            "error opening inputstream",
            "error opening outputstream",
            "invalid device",
            "invalid sample rate",
            "invalid number of channels",
            "device unavailable",
            "audio stream",
            "virtual cable",
            "声卡",
            "音频设备",
            "麦克风",
            "虚拟麦",
        )
    ):
        return (
            f"{prefix}音频设备暂时无法打开，可能已断开或被其他程序独占。\n\n"
            "建议处理方式：\n"
            "• 确认耳机、麦克风或虚拟声卡已连接，并在主界面下拉框重新选择\n"
            "• 点击「一键自动配好」或打开「声卡检测」快速排查设备\n"
            "• 如仍报错，请在 Windows 声音高级设置中取消勾选「允许应用程序独占控制该设备」",
            tech_details,
        )

    # 8. Missing model file
    if isinstance(exc_or_msg, FileNotFoundError) or any(
        tok in low
        for tok in (
            "filenotfounderror",
            "缺少启动必需模型",
            "缺少必需模型",
            "模型未就绪",
            "no such file or directory",
            "cannot find the path",
            "model not found",
        )
    ):
        return (
            f"{prefix}所需离线模型文件尚未就绪（本次未占用显卡显存）。\n\n"
            "建议处理方式：\n"
            "• 重新点击「开始」将自动为您下载缺失模型\n"
            "• 也可点击「模型中心」查看缺失项、一键下载或导入已有模型",
            tech_details,
        )

    # 9. Local inference engine subprocess crash (llama-server / crispasr / DLL)
    if any(
        tok in low
        for tok in (
            "llama-server",
            "llama_server",
            "crispasr",
            "ggml_vulkan",
            "vulkan",
            "health check",
            "exited unexpectedly",
            "winerror 193",
            "dll load failed",
        )
    ):
        return (
            f"{prefix}本地离线推理引擎启动异常（已自动清理后台进程并释放显存）。\n\n"
            "建议处理方式：\n"
            "• 建议确认显卡驱动已更新至支持 Vulkan 的版本\n"
            "• 可尝试切换为「省显存轻快」档位，或点击下方「查看技术详情」排查原因",
            tech_details,
        )

    # 10. Clean Chinese fallback (if raw_msg is already clear Chinese without traceback noise, keep summary calm)
    has_cjk = bool(re.search(r"[\u4e00-\u9fff]", raw_msg))
    looks_technical = bool(
        re.search(r"traceback|exception|error:|errno|winerror|0x[0-9a-f]+|file \"", low)
    )
    if has_cjk and not looks_technical and len(raw_msg) <= 180:
        return (
            f"{prefix}{raw_msg}\n\n如问题持续，可重试或点击下方「查看技术详情」反馈给开发者。",
            tech_details,
        )

    return (
        f"{prefix}执行过程中遇到意外问题，软件已自动恢复到安全待机状态。\n\n"
        "建议处理方式：\n"
        "• 请稍后重试一次\n"
        "• 如仍未解决，可点击下方「查看技术详情」复制详细信息以便排查",
        tech_details,
    )


def build_friendly_error_box(
    parent: QWidget | None,
    title_zh: str,
    exc_or_msg: BaseException | str,
    *,
    action_zh: str = "",
) -> QMessageBox:
    """Create a 100% Chinese warning dialog with collapsible technical details."""
    friendly_zh, tech_details = format_user_friendly_error_zh(exc_or_msg, action_zh=action_zh)
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Warning)
    box.setWindowTitle(title_zh or "提示")
    box.setText(friendly_zh)
    if tech_details:
        box.setDetailedText(f"技术详情（排查问题时可复制）：\n{tech_details}")
    box.setStandardButtons(QMessageBox.StandardButton.Ok)
    ok_btn = box.button(QMessageBox.StandardButton.Ok)
    if ok_btn is not None:
        ok_btn.setText("知道了")
    # Localize Qt's built-in "Show Details..." / "Hide Details..." button to 100% Chinese
    for btn in box.buttons():
        if btn is ok_btn:
            continue
        if "detail" in btn.text().lower():
            btn.setText("查看技术详情")
            btn.clicked.connect(
                lambda _checked=False, b=btn: b.setText(
                    "隐藏技术详情" if "查看" in b.text() else "查看技术详情"
                )
            )
    return box


def show_friendly_error_dialog(
    parent: QWidget | None,
    title_zh: str,
    exc_or_msg: BaseException | str,
    *,
    action_zh: str = "",
) -> int:
    """Display a calm Chinese warning dialog with collapsible technical details."""
    box = build_friendly_error_box(parent, title_zh, exc_or_msg, action_zh=action_zh)
    return int(box.exec())


def build_friendly_status_line(exc_or_msg: BaseException | str, *, action_zh: str = "") -> str:
    """Return a concise single-line Chinese status bar message for an error."""
    friendly_zh, _ = format_user_friendly_error_zh(exc_or_msg, action_zh=action_zh)
    first_line = friendly_zh.splitlines()[0].strip()
    return first_line
