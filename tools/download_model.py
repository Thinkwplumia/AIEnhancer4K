# -*- coding: utf-8 -*-
"""
下载 Real-ESRGAN x4 模型到 models/realesrgan-x4.onnx

用法:
    python tools/download_model.py

说明:
- 优先从 HuggingFace 官方源下载，失败自动切换国内镜像 hf-mirror.com
- 模型约 64MB，来自 inpaint-web 项目内置的 RealESRGAN_x4plus ONNX 权重
  (https://github.com/lxfater/inpaint-web，底层模型 BSD-3 许可)
"""
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

MODEL_URLS = [
    "https://huggingface.co/lxfater/inpaint-web/resolve/main/realesrgan-x4.onnx",
    # 国内镜像（与官方源内容一致）
    "https://hf-mirror.com/lxfater/inpaint-web/resolve/main/realesrgan-x4.onnx",
]
DEST = Path(__file__).resolve().parent.parent / "models" / "realesrgan-x4.onnx"
MIN_SIZE = 60 * 1024 * 1024  # 完整模型约 64MB，低于此视为不完整


def progress(done: int, total) -> None:
    if total:
        pct = done * 100 // total
        sys.stdout.write(f"\r下载中 {pct:3d}%  ({done / 1e6:.1f}/{total / 1e6:.1f} MB)")
    else:
        sys.stdout.write(f"\r下载中 {done / 1e6:.1f} MB")
    sys.stdout.flush()


def fetch(url: str, tmp_path: Path) -> bool:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp_path, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0) or None
        done = 0
        while True:
            chunk = r.read(256 * 1024)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            progress(done, total)
    sys.stdout.write("\n")
    return tmp_path.stat().st_size >= MIN_SIZE


def main() -> int:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists() and DEST.stat().st_size >= MIN_SIZE:
        print(f"模型已存在: {DEST}")
        return 0

    fd, tmp_name = tempfile.mkstemp(suffix=".onnx.tmp", dir=str(DEST.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        last_err = None
        for i, url in enumerate(MODEL_URLS):
            src = "HuggingFace 官方" if i == 0 else "国内镜像 hf-mirror"
            print(f"尝试下载源 [{i + 1}/{len(MODEL_URLS)}]: {src}")
            try:
                if fetch(url, tmp_path):
                    os.replace(tmp_path, DEST)
                    print(f"模型下载完成: {DEST}  ({DEST.stat().st_size / 1e6:.1f} MB)")
                    return 0
                last_err = RuntimeError("下载内容不完整")
            except Exception as e:  # noqa: BLE001
                last_err = e
                print(f"  该源失败: {e}")
        raise last_err  # type: ignore[misc]
    finally:
        tmp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
