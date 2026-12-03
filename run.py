#!/usr/bin/env python3
"""
VisageWeave (映织) 统一启动脚本
参考 TestPilot-vue/run.py 模式：以 get_local_ip() 为基准启动服务端与 Web 前端。
"""

from __future__ import annotations

import argparse
import atexit
import contextlib
import datetime
import ipaddress
import os
import platform
import signal
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn

PROJECT_ROOT = Path(__file__).parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.api.app import create_app
from services.api.config import Settings

FRONTEND_DEV_PORT = 5173
MEDIA_GW_PORT = 8012
_frontend_proc: subprocess.Popen | None = None
_media_gw_proc: subprocess.Popen | None = None


def get_local_ip() -> str:
    """获取本机真实局域网 IPv4 地址（跳过 127.* / 169.254.* / 198.18.* 虚拟网卡）。"""
    def _is_lan_ip(address: str) -> bool:
        return bool(address) and not address.startswith(("127.", "169.254.", "198.18.", "198.19."))

    try:
        candidates = [
            info[4][0]
            for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)
        ]
        # Prefer RFC1918 LAN addresses (192.168.*, 172.16-31.*, 10.*)
        for ip in candidates:
            if _is_lan_ip(ip) and (
                ip.startswith(("192.168.", "10."))
                or (ip.startswith("172.") and 16 <= int(ip.split(".")[1]) <= 31)
            ):
                return ip
        for ip in candidates:
            if _is_lan_ip(ip):
                return ip
    except OSError:
        pass

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if _is_lan_ip(ip):
                return ip
    except OSError:
        pass
    return "127.0.0.1"


def _get_port_owners(port: int) -> list[int]:
    owners: list[int] = []
    if platform.system().lower() == "windows":
        try:
            res = subprocess.run(["netstat", "-ano"], capture_output=True, text=True, check=False, timeout=8.0)
            token = f":{port}"
            for line in res.stdout.splitlines():
                if token not in line:
                    continue
                parts = [p for p in line.split() if p]
                if len(parts) >= 5 and any(p.endswith(token) for p in parts) and any(p in {"LISTENING", "监听"} for p in parts):
                    try:
                        pid = int(parts[-1])
                        if pid > 0 and pid != os.getpid() and pid not in owners:
                            owners.append(pid)
                    except ValueError:
                        pass
        except (subprocess.TimeoutExpired, OSError):
            pass
        return owners
    try:
        res = subprocess.run(["lsof", "-ti", f"tcp:{port}", "-sTCP:LISTEN"], capture_output=True, text=True, check=False, timeout=8.0)
        for raw in res.stdout.split():
            try:
                pid = int(raw.strip())
                if pid > 0 and pid != os.getpid() and pid not in owners:
                    owners.append(pid)
            except ValueError:
                pass
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        pass
    return owners


def _stop_port_owner(port: int) -> None:
    is_win = platform.system().lower() == "windows"
    for pid in _get_port_owners(port):
        try:
            if is_win:
                res = subprocess.run(["taskkill.exe", "/PID", str(pid), "/F", "/T"], capture_output=True, text=True, check=False, timeout=6.0)
                if res.returncode == 0:
                    print(f"[run.py] 已释放端口 {port} (终止残留 PID {pid})")
            else:
                os.kill(pid, signal.SIGTERM)
                print(f"[run.py] 已释放端口 {port} (SIGTERM PID {pid})")
        except (OSError, subprocess.TimeoutExpired):
            pass


def reset_ports(*ports: int) -> None:
    for p in ports:
        _stop_port_owner(p)
    for _ in range(6):
        busy = [p for p in ports if _get_port_owners(p)]
        if not busy:
            return
        for p in busy:
            _stop_port_owner(p)
        time.sleep(0.4)


def _wait_for_tcp(host: str, port: int, timeout: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.25):
                return True
        except OSError:
            time.sleep(0.1)
    return False


def _get_all_lan_ips() -> list[str]:
    """收集本机所有有效局域网 IPv4 地址（用于生成多网卡 SAN 自签名证书）。"""
    ips: list[str] = []

    def _add(addr: str) -> None:
        if addr and not addr.startswith(("127.", "169.254.", "198.18.", "198.19.")) and addr not in ips:
            ips.append(addr)

    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            _add(str(info[4][0]))
    except OSError:
        pass
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            _add(str(s.getsockname()[0]))
    except OSError:
        pass
    return ips


def _ensure_self_signed_cert(cert_dir: Path, lan_ips: list[str]) -> tuple[Path, Path]:
    """生成或复用包含 localhost + 所有局域网 IP SAN 的自签名开发证书。"""
    cert_dir.mkdir(parents=True, exist_ok=True)
    cert_path = cert_dir / "dev-cert.pem"
    key_path = cert_dir / "dev-key.pem"
    san_marker = cert_dir / "san.txt"
    desired_san = ",".join(sorted(set(lan_ips)))

    if (
        cert_path.is_file()
        and key_path.is_file()
        and san_marker.is_file()
        and san_marker.read_text(encoding="utf-8").strip() == desired_san
    ):
        return cert_path, key_path

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    now = datetime.datetime.now(datetime.UTC)
    subject = issuer = x509.Name(
        [
            x509.NameAttribute(NameOID.COMMON_NAME, "VisageWeave Local Dev"),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "VisageWeave"),
        ]
    )
    san_entries: list[x509.GeneralName] = [
        x509.DNSName("localhost"),
        x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
        x509.IPAddress(ipaddress.IPv6Address("::1")),
    ]
    for ip_str in sorted(set(lan_ips)):
        with contextlib.suppress(ValueError):
            san_entries.append(x509.IPAddress(ipaddress.ip_address(ip_str)))

    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=365))
        .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )

    key_path.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    san_marker.write_text(desired_san, encoding="utf-8")
    return cert_path, key_path


def _start_web_frontend(env_extra: dict[str, str] | None = None) -> None:
    global _frontend_proc
    web_dir = PROJECT_ROOT / "apps" / "web"
    if not (web_dir / "package.json").is_file():
        return
    is_win = platform.system().lower() == "windows"
    npm_cmd = "npm.cmd" if is_win else "npm"
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    kwargs: dict = {"cwd": str(web_dir), "env": env}
    if is_win:
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    _frontend_proc = subprocess.Popen(
        [npm_cmd, "run", "dev"],
        **kwargs,
    )


def _stop_web_frontend() -> None:
    global _frontend_proc
    if _frontend_proc is not None and _frontend_proc.poll() is None:
        if platform.system().lower() == "windows":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(_frontend_proc.pid)],
                capture_output=True,
                check=False,
            )
        else:
            with contextlib.suppress(ProcessLookupError, OSError):
                os.killpg(os.getpgid(_frontend_proc.pid), signal.SIGTERM)
            try:
                _frontend_proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError, OSError):
                    os.killpg(os.getpgid(_frontend_proc.pid), signal.SIGKILL)
        _frontend_proc = None


def _stop_media_gw() -> None:
    global _media_gw_proc
    if _media_gw_proc is not None and _media_gw_proc.poll() is None:
        with contextlib.suppress(ProcessLookupError, OSError):
            _media_gw_proc.terminate()
        try:
            _media_gw_proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError, OSError):
                _media_gw_proc.kill()
        _media_gw_proc = None


def _start_media_gw() -> str | None:
    global _media_gw_proc
    gw_name = "visageweave-media-gw.exe" if platform.system().lower() == "windows" else "visageweave-media-gw"
    gw_bin = PROJECT_ROOT / "services" / "media_gw" / gw_name
    if not gw_bin.is_file():
        return None
    env = os.environ.copy()
    env["MEDIA_GW_ADDR"] = f"127.0.0.1:{MEDIA_GW_PORT}"
    _media_gw_proc = subprocess.Popen([str(gw_bin)], cwd=str(gw_bin.parent), env=env)
    if _wait_for_tcp("127.0.0.1", MEDIA_GW_PORT, timeout=8.0):
        return f"http://127.0.0.1:{MEDIA_GW_PORT}"
    _stop_media_gw()
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="VisageWeave 一键启动脚本")
    parser.add_argument("action", nargs="?", default="start", choices=["start", "stop"], help="start 启动或 stop 清理端口")
    parser.add_argument("--no-web", action="store_true", help="仅启动后端 API/WebRTC 服务端，不启动 Web 前端")
    parser.add_argument("--no-browser", action="store_true", help="启动 Web 前端但不自动打开浏览器")
    parser.add_argument("--http", action="store_true", help="Web 端降级为纯 HTTP（默认启用自签名 HTTPS 以支持局域网摄像头）")
    parser.add_argument("--https", action="store_true", help="后端 API 也启用自签名 HTTPS（默认仅 Web 启用 HTTPS，后端保持 HTTP 兼容手机/桌面端）")
    parser.add_argument("--with-media-gw", action="store_true", help="同时拉起 Go pion/webrtc/v4 媒体网关（127.0.0.1:8012）")
    parser.add_argument("--port", type=int, default=None, help="覆盖服务端端口（默认读取 VISAGEWEAVE_PORT 或 8010）")
    args = parser.parse_args()

    cfg = Settings()
    port = args.port or cfg.port
    ports_to_clean = (port,) if args.no_web else (port, FRONTEND_DEV_PORT)
    reset_ports(*ports_to_clean)
    if args.action == "stop":
        print("[run.py] 端口清理完成")
        return

    lan_ip = get_local_ip()
    all_lan_ips = _get_all_lan_ips()
    bind_host = cfg.host
    web_https = not args.http
    api_https = args.https
    api_scheme = "https" if api_https else "http"
    web_scheme = "https" if web_https else "http"
    ssl_cert: Path | None = None
    ssl_key: Path | None = None
    if web_https or api_https:
        ssl_cert, ssl_key = _ensure_self_signed_cert(PROJECT_ROOT / ".certs", all_lan_ips or [lan_ip])

    atexit.register(_stop_web_frontend)
    atexit.register(_stop_media_gw)
    if args.with_media_gw and not cfg.media_gw_url:
        gw_url = _start_media_gw()
        if gw_url:
            cfg.media_gw_url = gw_url
            print(f"Go pion 媒体网关: {gw_url}")

    print("=" * 64)
    print("VisageWeave (映织) 启动中...")
    print(f"平台           : {platform.system()} {platform.release()}")
    print(f"局域网 IP      : {', '.join(all_lan_ips) if all_lan_ips else lan_ip}")
    print(f"服务端监听     : {api_scheme}://{bind_host}:{port}")
    print(f"手机/桌面端填写 : {api_scheme}://{lan_ip}:{port}")
    if cfg.auth_token == "dev-local-token-change-me":
        print("[安全提示] 当前使用默认访问令牌，若需公网暴露请在 .env 中修改 VISAGEWEAVE_AUTH_TOKEN")
    if not args.no_web:
        print(f"Web 端入口     : {web_scheme}://{lan_ip}:{FRONTEND_DEV_PORT} (或 {web_scheme}://localhost:{FRONTEND_DEV_PORT})")
        if web_https:
            print("[HTTPS 提示] 局域网设备首次打开请点击「高级 -> 继续访问」信任自签名证书即可开启摄像头")
    print("=" * 64)

    app = create_app(settings=cfg)
    probe_host = "127.0.0.1" if bind_host == "0.0.0.0" else bind_host
    web_env: dict[str, str] = {
        "VW_API_PORT": str(port),
        "VW_API_SCHEME": api_scheme,
    }
    if web_https and ssl_cert and ssl_key:
        web_env["VW_SSL_CERT"] = str(ssl_cert)
        web_env["VW_SSL_KEY"] = str(ssl_key)

    def _start_frontend_when_ready() -> None:
        if not _wait_for_tcp(probe_host, port):
            print(f"[ERROR] 服务端未能在 30s 内监听 {probe_host}:{port}")
            return
        if not args.no_web:
            _start_web_frontend(env_extra=web_env)
            if not args.no_browser and _wait_for_tcp("127.0.0.1", FRONTEND_DEV_PORT, timeout=15.0):
                open_host = lan_ip if web_https else "localhost"
                webbrowser.open(f"{web_scheme}://{open_host}:{FRONTEND_DEV_PORT}")

    if not args.no_web:
        threading.Thread(target=_start_frontend_when_ready, daemon=True).start()

    try:
        # Run uvicorn on the main thread so Ctrl+C / SIGTERM triggers FastAPI lifespan shutdown cleanly.
        uvicorn_kwargs: dict = {"host": bind_host, "port": port, "log_level": "info"}
        if api_https and ssl_cert and ssl_key:
            uvicorn_kwargs["ssl_certfile"] = str(ssl_cert)
            uvicorn_kwargs["ssl_keyfile"] = str(ssl_key)
        uvicorn.run(app, **uvicorn_kwargs)
    except KeyboardInterrupt:
        print("\n正在停止 VisageWeave...")
    finally:
        _stop_web_frontend()
        _stop_media_gw()


if __name__ == "__main__":
    main()
