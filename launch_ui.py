# -*- coding: utf-8 -*-
"""启动 Streamlit 界面；8770 被占用时自动尝试后续端口。"""
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

HOST = "127.0.0.1"


def find_free_port(start=8770, end=8785):
    for port in range(start, end):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((HOST, port))
                return port
            except OSError:
                continue
    return None


def main():
    root = Path(__file__).resolve().parent
    app = root / "app.py"
    try:
        import streamlit  # noqa: F401
    except Exception:
        print("未安装 streamlit。请先运行：python -m pip install -r requirements.txt")
        return 1
    port = find_free_port()
    if port is None:
        print("8770–8784 端口均被占用，请关闭其他程序后重试。")
        return 1
    url = f"http://{HOST}:{port}"
    print("=" * 58)
    print("  政策文本数据生产与分析 Agent（Streamlit 界面）")
    print("  地址：" + url)
    print("  关闭本窗口或按 Ctrl+C 即停止服务")
    print("=" * 58)
    cmd = [sys.executable, "-m", "streamlit", "run", str(app),
           "--server.address", HOST, "--server.port", str(port),
           "--server.headless", "true", "--browser.gatherUsageStats", "false"]
    proc = subprocess.Popen(cmd, cwd=str(root))
    try:
        time.sleep(2.0)
        webbrowser.open(url)
        proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
