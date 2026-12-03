# -*- coding: utf-8 -*-
"""
AI 图片超分修复助手 (AIEnhancer4K)
- 独立 Windows 桌面应用 (PySide6)，不依赖浏览器
- AI 引擎: Real-ESRGAN x4 (ONNX Runtime, 支持 DirectML GPU 加速 / CPU 回退)
- 快速引擎: 无模型时的传统算法增强回退
"""
import sys
import os
import math
import time
import traceback
import argparse
from pathlib import Path

import numpy as np

APP_TITLE = "AI 图片超分修复助手"
APP_VERSION = "1.1.0"
SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


# ---------------------------------------------------------------- resources
def is_frozen() -> bool:
    return getattr(sys, "frozen", False)


def resource_dir() -> Path:
    """只读资源目录（模型、图标）"""
    if is_frozen():
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).resolve().parent.parent


def model_path() -> Path:
    return resource_dir() / "models" / "realesrgan-x4.onnx"


def icon_path() -> Path:
    return resource_dir() / "assets" / "app.ico"


# ---------------------------------------------------------------- engine
class JobCancelled(Exception):
    pass


class SuperResEngine:
    """Real-ESRGAN x4 ONNX 引擎（分块推理，内存友好）"""

    def __init__(self):
        self.sess = None
        self.input_name = None
        self.output_name = None
        self.fixed_tile = None          # (h, w) 固定输入尺寸；None 表示动态尺寸
        self.provider = "未加载"
        self.available = False
        self.error = None

    # ---- load ----
    def load(self, force_cpu: bool | None = None) -> bool:
        if force_cpu is None:
            force_cpu = os.environ.get("AIENHANCER_FORCE_CPU", "") == "1"
        p = model_path()
        if not p.exists():
            self.error = f"未找到模型文件: {p.name}"
            return False
        try:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.log_severity_level = 3
            avail = ort.get_available_providers()
            plans = []
            if not force_cpu and "DmlExecutionProvider" in avail:
                plans.append(["DmlExecutionProvider", "CPUExecutionProvider"])
            plans.append(["CPUExecutionProvider"])
            last_err = None
            for provs in plans:
                try:
                    sess = ort.InferenceSession(
                        str(p), sess_options=so, providers=provs
                    )
                    inp = sess.get_inputs()[0]
                    out = sess.get_outputs()[0]
                    h, w = inp.shape[2], inp.shape[3]
                    fixed = None
                    if (isinstance(h, int) and isinstance(w, int)
                            and h > 0 and w > 0):
                        fixed = (h, w)
                    # 加载冒烟自检：确认该后端可完整推理一次
                    if fixed:
                        tile = min(fixed)
                    else:
                        tile = 224 if provs[0] == "DmlExecutionProvider" else 152
                    x = np.zeros((1, 3, tile, tile), dtype=np.float32)
                    o = sess.run([out.name], {inp.name: x})[0]
                    if o.shape[2] != tile * 4 or o.shape[3] != tile * 4:
                        raise RuntimeError(f"smoke test 输出尺寸异常: {o.shape}")
                    if not np.isfinite(o).all():
                        raise RuntimeError("smoke test 输出包含非有限值")
                    self.sess = sess
                    self.provider = provs[0]
                    self.input_name = inp.name
                    self.output_name = out.name
                    self.fixed_tile = fixed
                    self.available = True
                    return True
                except Exception as e:  # noqa: BLE001
                    last_err = e
                    self.sess = None
            self.error = str(last_err)
            return False
        except Exception as e:  # noqa: BLE001
            self.error = f"{e}"
            traceback.print_exc()
            return False

    # ---- runtime CPU downgrade ----
    def downgrade_to_cpu(self) -> bool:
        """GPU 推理失败时，重建仅 CPU 会话并继续。"""
        try:
            self.sess = None
            if not self.load(force_cpu=True):
                return False
            return True
        except Exception:  # noqa: BLE001
            return False

    # ---- single tile run ----
    def _run_tile(self, tile_chw: np.ndarray) -> np.ndarray:
        out = self.sess.run([self.output_name], {self.input_name: tile_chw})[0]
        return out

    # ---- main entry ----
    def upscale_x4(
        self,
        rgb: np.ndarray,
        progress_cb=None,
        cancel_check=None,
        _retried: bool = False,
    ) -> np.ndarray:
        """rgb: uint8 HWC (0-255)。返回 x4 放大后的 float32 HWC (0-255)。"""
        if not self.available:
            raise RuntimeError("AI 引擎未加载")
        H, W = rgb.shape[:2]
        if H < 8 or W < 8:
            raise ValueError("图片尺寸过小（至少 8x8 像素）")

        try:
            return self._upscale_impl(rgb, progress_cb, cancel_check)
        except JobCancelled:
            raise
        except Exception:  # noqa: BLE001
            # GPU 推理异常时自动降级为 CPU 重试一次
            if _retried or self.provider == "CPUExecutionProvider":
                raise
            ok = self.downgrade_to_cpu()
            if not ok:
                raise
            return self._upscale_impl(
                rgb, progress_cb, cancel_check, _retried=True
            )

    def _upscale_impl(
        self,
        rgb: np.ndarray,
        progress_cb=None,
        cancel_check=None,
        _retried: bool = False,
    ) -> np.ndarray:
        H, W = rgb.shape[:2]
        # 该 ONNX 权重与参考实现 (inpaint-web) 保持一致：RGB 输入 / RGB 输出
        src = rgb

        if self.fixed_tile:
            # 固定尺寸模型（旧版 64x64）
            tile_h, tile_w = self.fixed_tile
            pad = max(2, round(min(self.fixed_tile) * 0.1))
            core = min(self.fixed_tile) - 2 * pad
        elif self.provider == "DmlExecutionProvider":
            # GPU: 大分块减少每块调度/拷贝开销
            core, pad = 192, 16
            tile_h = tile_w = core + 2 * pad
        else:
            # CPU: 均衡分块，控制内存占用
            core, pad = 128, 12
            tile_h = tile_w = core + 2 * pad

        xs = list(range(0, W, core))
        ys = list(range(0, H, core))
        total = max(1, len(xs) * len(ys))
        out = np.zeros((H * 4, W * 4, 3), dtype=np.float32)
        done = 0

        for y0 in ys:
            if cancel_check is not None and cancel_check():
                raise JobCancelled()
            for x0 in xs:
                if cancel_check is not None and cancel_check():
                    raise JobCancelled()
                cw = min(core, W - x0)
                ch = min(core, H - y0)
                ty0 = max(0, y0 - pad)
                tx0 = max(0, x0 - pad)
                ty1 = min(H, y0 + ch + pad)
                tx1 = min(W, x0 + cw + pad)
                tile = src[ty0:ty1, tx0:tx1].astype(np.float32)
                th, tw = tile.shape[:2]
                # 边缘复制填充到分块尺寸
                if th < tile_h or tw < tile_w:
                    tile = np.pad(
                        tile,
                        ((0, tile_h - th), (0, tile_w - tw), (0, 0)),
                        mode="edge",
                    )
                t = (tile / 255.0).transpose(2, 0, 1)[None].astype(np.float32)
                o = self._run_tile(t)
                o = np.clip(o[0].transpose(1, 2, 0), 0.0, 1.0) * 255.0
                oy0 = (y0 - ty0) * 4
                ox0 = (x0 - tx0) * 4
                out[y0 * 4:(y0 + ch) * 4, x0 * 4:(x0 + cw) * 4] = (
                    o[oy0:oy0 + ch * 4, ox0:ox0 + cw * 4]
                )
                done += 1
                if progress_cb is not None:
                    progress_cb(done / total)
        return out


def fast_enhance_x4(rgb: np.ndarray) -> np.ndarray:
    """无模型时的传统算法回退: Lanczos x4 + 去噪 + 锐化"""
    from PIL import Image, ImageFilter
    img = Image.fromarray(rgb)
    w, h = img.size
    img = img.resize((w * 4, h * 4), Image.LANCZOS)
    img = img.filter(ImageFilter.SMOOTH_MORE)
    img = img.filter(
        ImageFilter.UnsharpMask(radius=2.2, percent=140, threshold=2)
    )
    return np.asarray(img, dtype=np.float32)


def pre_denoise(rgb: np.ndarray, strength: str) -> np.ndarray:
    """可选预处理降噪（light / strong）"""
    import cv2
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h = 3 if strength == "light" else 10
    den = cv2.fastNlMeansDenoisingColored(
        bgr, None, h, h, 7, 21
    )
    return cv2.cvtColor(den, cv2.COLOR_BGR2RGB)


def apply_sharpen(rgb_u8: np.ndarray, amount: int) -> np.ndarray:
    """后处理锐化, amount: 0-150"""
    if amount <= 0:
        return rgb_u8
    import cv2
    blur = cv2.GaussianBlur(rgb_u8, (0, 0), 2.0)
    alpha = amount / 100.0
    sharp = cv2.addWeighted(rgb_u8, 1.0 + alpha, blur, -alpha, 0)
    return np.clip(sharp, 0, 255).astype(np.uint8)


def resize_long_side(img, target_long: int):
    """PIL 图像按长边缩放"""
    from PIL import Image
    w, h = img.size
    long_side = max(w, h)
    if long_side == target_long:
        return img
    scale = target_long / long_side
    nw = max(1, round(w * scale))
    nh = max(1, round(h * scale))
    return img.resize((nw, nh), Image.LANCZOS)


# ---------------------------------------------------------------- job
class ProcessJob:
    """单张图片处理逻辑（引擎无关，供 worker/自测共用）"""

    def __init__(self, engine: SuperResEngine, settings: dict):
        self.engine = engine
        self.s = settings

    def run(
        self,
        in_path: Path,
        out_path: Path,
        progress_cb=None,
        cancel_check=None,
    ) -> dict:
        from PIL import Image
        info = {"in": str(in_path), "out": str(out_path)}

        with Image.open(in_path) as im:
            im.load()
            has_alpha = im.mode in ("RGBA", "LA", "PA") or (
                im.mode == "P" and "transparency" in im.info
            )
            alpha = im.convert("RGBA").split()[3] if has_alpha else None
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)

        src_w, src_h = rgb.shape[1], rgb.shape[0]
        info["src"] = (src_w, src_h)
        mode = self.s["mode"]            # '4k' | 'x4' | 'x2'
        denoise = self.s.get("denoise")  # None | 'light' | 'strong'
        sharpen = int(self.s.get("sharpen", 60))

        # 预处理降噪
        if denoise:
            if progress_cb:
                progress_cb(0.0, "降噪中")
            rgb = pre_denoise(rgb, denoise)

        # 决定送入模型的输入（控制输出规模与耗时）
        long_src = max(src_w, src_h)
        work = rgb
        if mode == "4k":
            # 目标输出长边 3840 → 模型输入长边 960
            if long_src > 960:
                work = np.asarray(
                    resize_long_side(Image.fromarray(rgb), 960), np.uint8
                )
        elif mode == "x4":
            if long_src > 2048:
                work = np.asarray(
                    resize_long_side(Image.fromarray(rgb), 2048), np.uint8
                )
        elif mode == "x2":
            if long_src > 3000:
                work = np.asarray(
                    resize_long_side(Image.fromarray(rgb), 3000), np.uint8
                )

        # AI 或回退
        if self.engine.available and self.s.get("use_ai", True):
            def p(frac, *a):
                if progress_cb:
                    progress_cb(0.05 + frac * 0.9, "AI 修复中")
            arr = self.engine.upscale_x4(
                work, progress_cb=p, cancel_check=cancel_check
            )
        else:
            if progress_cb:
                progress_cb(0.2, "快速增强中")
            if cancel_check is not None and cancel_check():
                raise JobCancelled()
            arr = fast_enhance_x4(work)

        out_img = Image.fromarray(
            np.clip(arr, 0, 255).astype(np.uint8)
        )

        # 目标尺寸
        if mode == "4k":
            out_img = resize_long_side(out_img, 3840)
        elif mode == "x2":
            # 模型 x4 后缩回 x2
            tw, th = work.shape[1] * 2, work.shape[0] * 2
            out_img = out_img.resize((tw, th), Image.LANCZOS)

        out_img = out_img.convert("RGB")

        # 后处理锐化（在最终尺寸上）
        if sharpen > 0:
            if progress_cb:
                progress_cb(0.97, "锐化中")
            out_arr = apply_sharpen(
                np.asarray(out_img, np.uint8), sharpen
            )
            out_img = Image.fromarray(out_arr)

        # 透明通道保留
        if alpha is not None and out_path.suffix.lower() == ".png":
            alpha_out = alpha.resize(out_img.size, Image.LANCZOS)
            out_img = out_img.convert("RGBA")
            out_img.putalpha(alpha_out)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        # 先写临时文件再原子替换：中断/异常不会留下半截文件
        tmp = out_path.with_name(out_path.stem + ".tmp" + out_path.suffix)
        try:
            if out_path.suffix.lower() in (".jpg", ".jpeg"):
                out_img.save(str(tmp), format="JPEG", quality=95,
                             subsampling=1)
            else:
                # compress_level=1: 4K 大图保存速度提升明显，体积略增
                out_img.save(str(tmp), format="PNG", compress_level=1)
            os.replace(tmp, out_path)
        except Exception:  # noqa: BLE001
            tmp.unlink(missing_ok=True)
            raise

        info["dst"] = out_img.size
        return info


# ---------------------------------------------------------------- selftest
def _print(*a, **kw):
    """打包为无控制台程序时 sys.stdout 可能为 None"""
    try:
        if sys.stdout is not None:
            print(*a, **kw)
    except Exception:  # noqa: BLE001
        pass


def run_selftest() -> int:
    _print("=== SELFTEST START ===")
    import cv2
    eng = SuperResEngine()
    ok = eng.load()
    _print(f"model_available={ok} provider={eng.provider} "
           f"fixed_tile={eng.fixed_tile} error={eng.error}")

    # 构造模糊测试图
    base = np.zeros((240, 320, 3), np.uint8)
    cv2.circle(base, (90, 110), 55, (80, 160, 240), -1)
    cv2.rectangle(base, (190, 60), (300, 180), (60, 200, 120), -1)
    cv2.putText(base, "TEST 4K", (95, 215),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    blurry = cv2.GaussianBlur(base, (0, 0), 3.2)

    tmp = Path(os.environ.get("TEMP", ".")) / "aienhancer_selftest"
    tmp.mkdir(parents=True, exist_ok=True)
    src = tmp / "in.png"
    dst = tmp / "out.png"
    from PIL import Image
    Image.fromarray(cv2.cvtColor(blurry, cv2.COLOR_BGR2RGB)).save(src)

    s = {"mode": "x4", "denoise": None, "sharpen": 50, "use_ai": True}
    job = ProcessJob(eng, s)
    t0 = time.time()
    info = job.run(
        src, dst,
        progress_cb=lambda f, msg="": _print(f"  [{f*100:5.1f}%] {msg}"),
    )
    dt = time.time() - t0
    _print(f"engine={'AI' if ok else 'fallback'} time={dt:.1f}s "
           f"src={info['src']} dst={info['dst']}")
    out_im = Image.open(dst)
    exp = (info["src"][0] * 4, info["src"][1] * 4)
    assert out_im.size == exp, f"size mismatch {out_im.size} != {exp}"
    _print("SELFTEST OK")
    return 0


# ---------------------------------------------------------------- GUI
QSS = """
QMainWindow, QWidget#Root { background: #171a20; }
QWidget { font-family: 'Microsoft YaHei UI'; font-size: 13px; color: #e8eaed; }
QLabel#Title { font-size: 16px; font-weight: 600; }
QLabel#Muted { color: #9aa3ad; font-size: 12px; }
QFrame#Card { background: #22262e; border-radius: 12px; }
QFrame#DropArea { border: 2px dashed #3a4150; border-radius: 12px; background: #1d212a; }
QFrame#DropArea[dragOver="true"] { border-color: #4f8cff; background: #232a36; }
QListWidget { background: #1d212a; border: 1px solid #2c313c; border-radius: 10px; padding: 4px; }
QListWidget::item { padding: 7px 8px; border-radius: 7px; }
QListWidget::item:selected { background: #2f3f5c; color: #ffffff; }
QPushButton { background: #2a3039; border: 1px solid #343b47; border-radius: 8px;
              padding: 7px 14px; color: #e8eaed; }
QPushButton:hover { background: #333a45; }
QPushButton:pressed { background: #28303c; }
QPushButton:disabled { color: #6b7280; background: #23272e; border-color: #2c313c; }
QPushButton#Primary { background: #4f8cff; border: none; font-weight: 600; }
QPushButton#Primary:hover { background: #3f7bef; }
QPushButton#Primary:disabled { background: #35507e; color: #b9c4d8; }
QPushButton#Danger { background: #3a2630; border: 1px solid #5c3145; color: #ff8f8f; }
QComboBox { background: #1d212a; border: 1px solid #343b47; border-radius: 8px; padding: 6px 10px; }
QComboBox QAbstractItemView { background: #22262e; selection-background-color: #2f3f5c; }
QSlider::groove:horizontal { height: 5px; background: #2c313c; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #4f8cff; border-radius: 2px; }
QSlider::handle:horizontal { width: 14px; height: 14px; margin: -5px 0;
                             border-radius: 7px; background: #dfe5ee; }
QProgressBar { background: #1d212a; border: 1px solid #2c313c; border-radius: 8px;
               text-align: center; height: 18px; color: #dfe5ee; }
QProgressBar::chunk { background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                      stop:0 #4f8cff, stop:1 #7aa7ff); border-radius: 7px; }
QPlainTextEdit { background: #14171c; border: 1px solid #262b34; border-radius: 10px;
                 color: #9aa3ad; font-size: 11px; }
QCheckBox { spacing: 7px; }
QScrollArea { border: none; background: transparent; }
"""


def gui_main() -> int:
    from PySide6.QtCore import Qt, QThread, Signal, QMutex, QSize, QPoint
    from PySide6.QtGui import (QIcon, QPixmap, QImage, QPainter, QColor,
                               QDragEnterEvent, QDropEvent, QFont, QAction)
    from PySide6.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
        QFrame, QLabel, QListWidget, QListWidgetItem, QPushButton,
        QComboBox, QCheckBox, QSlider, QProgressBar, QPlainTextEdit,
        QFileDialog, QStackedWidget, QSizePolicy, QLineEdit, QSplitter,
    )

    # ---------------- preview widget (before / after split view) ----------
    class SplitPreview(QWidget):
        def __init__(self, parent=None):
            super().__init__(parent)
            self.orig = None      # QImage
            self.result = None    # QImage
            self.split = 0.5
            self._scale_cache = {}   # (key, w, h) -> QImage
            self.setMinimumHeight(300)
            self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        def _scaled(self, key, img):
            """缓存缩放结果，避免拖动滑杆时反复缩放大图"""
            if img is None:
                return None
            w, h = self.width(), self.height()
            ck = (key, w, h)
            hit = self._scale_cache.get(ck)
            if hit is None:
                hit = img.scaled(w, h, Qt.KeepAspectRatio,
                                 Qt.SmoothTransformation)
                self._scale_cache.clear()   # 只保留最新一组，控制内存
                self._scale_cache[ck] = hit
            return hit

        def set_images(self, orig: QImage | None, result: QImage | None):
            self.orig = orig
            self.result = result
            self._scale_cache.clear()
            self.update()

        def set_split(self, v: float):
            self.split = v
            self.update()

        def paintEvent(self, ev):  # noqa: N802
            p = QPainter(self)
            p.fillRect(self.rect(), QColor("#14171c"))
            w, h = self.width(), self.height()
            base = self.result if self.result is not None else self.orig
            img = self.orig
            if base is None:
                p.setPen(QColor("#5b6472"))
                p.drawText(self.rect(), Qt.AlignCenter,
                           "添加图片后在此预览\n(拖入图片 / 点击左下方按钮)")
                p.end()
                return

            def scaled(im):
                return self._scaled("base", im) if im is not None else None

            base_s = scaled(base)
            orig_s = self._scaled("orig", self.orig)
            if base_s is None:
                p.end()
                return
            x = (w - base_s.width()) // 2
            y = (h - base_s.height()) // 2
            p.drawImage(x, y, base_s)
            if self.result is not None and orig_s is not None:
                cut = x + int(base_s.width() * self.split)
                p.save()
                p.setClipRect(cut, y, x + base_s.width() - cut,
                              base_s.height())
                p.drawImage(x, y, orig_s)
                p.restore()
                pen = p.pen()
                pen.setColor(QColor("#4f8cff"))
                pen.setWidth(2)
                p.setPen(pen)
                p.drawLine(cut, y, cut, y + base_s.height())
                p.setPen(QColor("#c8d0da"))
                f = QFont(self.font())
                f.setPointSize(9)
                p.setFont(f)
                p.drawText(cut - 60, y + 4, 56, 18,
                           Qt.AlignRight, "原图")
                p.drawText(cut + 8, y + 4, 60, 18,
                           Qt.AlignLeft, "修复后")
            p.end()

    # ---------------- drag&drop list ----------------
    class DropList(QListWidget):
        filesDropped = Signal(list)

        def __init__(self, parent=None):
            super().__init__(parent)
            self.setAcceptDrops(True)
            self.setDragDropMode(QListWidget.InternalMove)

        def dragEnterEvent(self, e: QDragEnterEvent):
            if e.mimeData().hasUrls():
                e.acceptProposedAction()
            else:
                super().dragEnterEvent(e)

        def dragMoveEvent(self, e):
            if e.mimeData().hasUrls():
                e.acceptProposedAction()
            else:
                super().dragMoveEvent(e)

        def dropEvent(self, e: QDropEvent):
            if e.mimeData().hasUrls():
                paths = [u.toLocalFile() for u in e.mimeData().urls()]
                self.filesDropped.emit(paths)
                e.acceptProposedAction()
            else:
                super().dropEvent(e)

    # ---------------- worker ----------------
    class Worker(QThread):
        progress = Signal(int, str)          # overall 0-100, text
        item_status = Signal(int, str, str)  # row, status, detail
        done_all = Signal(bool, str)         # success, message

        def __init__(self, engine, jobs, settings, parent=None):
            super().__init__(parent)
            self.engine = engine
            self.jobs = jobs      # list[(row, in_path, out_path)]
            self.settings = settings
            self._cancel = False
            self._mutex = QMutex()

        def cancel(self):
            self._mutex.lock()
            self._cancel = True
            self._mutex.unlock()

        def _cancelled(self) -> bool:
            self._mutex.lock()
            c = self._cancel
            self._mutex.unlock()
            return c

        def run(self):
            job = ProcessJob(self.engine, self.settings)
            n = len(self.jobs)
            ok_cnt, fail_cnt = 0, 0
            for idx, (row, in_p, out_p) in enumerate(self.jobs):
                if self._cancelled():
                    self.done_all.emit(False, "已取消")
                    return
                base = idx / n

                def cb(frac, msg=""):
                    self.progress.emit(
                        int((base + frac / n) * 100),
                        f"({idx + 1}/{n}) {in_p.name} {msg}"
                        if msg else
                        f"({idx + 1}/{n}) {in_p.name}",
                    )

                self.item_status.emit(row, "processing", "")
                try:
                    info = job.run(in_p, out_p, cb, self._cancelled)
                    ok_cnt += 1
                    self.item_status.emit(
                        row, "done", f"{info['dst'][0]}x{info['dst'][1]}"
                    )
                except JobCancelled:
                    self.item_status.emit(row, "pending", "")
                    self.done_all.emit(False, "已取消")
                    return
                except Exception as e:  # noqa: BLE001
                    fail_cnt += 1
                    self.item_status.emit(row, "error", str(e)[:80])
            self.done_all.emit(
                True, f"完成：成功 {ok_cnt} 张" + (f"，失败 {fail_cnt} 张"
                                                 if fail_cnt else "")
            )

    # ---------------- main window ----------------
    class MainWindow(QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle(f"{APP_TITLE} v{APP_VERSION}")
            self.resize(1180, 760)
            self.setMinimumSize(960, 640)
            ic = icon_path()
            if ic.exists():
                self.setWindowIcon(QIcon(str(ic)))

            self.engine = SuperResEngine()
            self.worker = None
            self.engine_ready = False

            root = QWidget(objectName="Root")
            self.setCentralWidget(root)
            v = QVBoxLayout(root)
            v.setContentsMargins(14, 12, 14, 12)
            v.setSpacing(10)

            # ---- top bar ----
            top = QHBoxLayout()
            title = QLabel(f"🖼  {APP_TITLE}")
            title.setObjectName("Title")
            self.chip = QLabel("AI 引擎：加载中…")
            self.chip.setStyleSheet(
                "QLabel{background:#2a2f3a;border-radius:9px;"
                "padding:5px 12px;color:#f0c674;font-size:12px;}"
            )
            top.addWidget(title)
            top.addStretch(1)
            top.addWidget(self.chip)
            v.addLayout(top)

            # ---- body ----
            body = QHBoxLayout()
            body.setSpacing(10)
            v.addLayout(body, 1)

            # left: list + buttons
            left = QFrame(objectName="Card")
            left.setFixedWidth(300)
            lv = QVBoxLayout(left)
            lv.setContentsMargins(12, 12, 12, 12)
            lv.setSpacing(8)
            self.drop_hint = QLabel("将图片拖到这里\n支持 JPG / PNG / WebP / BMP")
            self.drop_hint.setObjectName("Muted")
            self.drop_hint.setAlignment(Qt.AlignCenter)
            lv.addWidget(self.drop_hint)
            self.list = DropList()
            self.list.filesDropped.connect(self.add_paths)
            self.list.currentRowChanged.connect(self.on_row_changed)
            lv.addWidget(self.list, 1)
            brow = QHBoxLayout()
            b_add = QPushButton("添加图片")
            b_rm = QPushButton("移除选中")
            b_clr = QPushButton("清空")
            b_add.clicked.connect(self.on_add_clicked)
            b_rm.clicked.connect(self.on_remove)
            b_clr.clicked.connect(self.on_clear)
            brow.addWidget(b_add)
            brow.addWidget(b_rm)
            brow.addWidget(b_clr)
            lv.addLayout(brow)
            body.addWidget(left)

            # right: preview + settings
            right = QFrame(objectName="Card")
            rv = QVBoxLayout(right)
            rv.setContentsMargins(12, 12, 12, 12)
            rv.setSpacing(8)

            self.preview = SplitPreview()
            rv.addWidget(self.preview, 1)
            srow = QHBoxLayout()
            self.split_slider = QSlider(Qt.Horizontal)
            self.split_slider.setRange(0, 100)
            self.split_slider.setValue(50)
            self.split_slider.valueChanged.connect(
                lambda vv: self.preview.set_split(vv / 100.0)
            )
            self.split_label = QLabel("◀ 原图 | 修复后 ▶")
            self.split_label.setObjectName("Muted")
            srow.addWidget(self.split_label)
            srow.addWidget(self.split_slider, 1)
            rv.addLayout(srow)

            # settings grid
            grid = QHBoxLayout()
            grid.setSpacing(10)
            col1 = QVBoxLayout()
            self.mode = QComboBox()
            self.mode.addItems(["输出 4K（长边 3840px）", "输出 4 倍放大", "输出 2 倍放大"])
            col1.addWidget(QLabel("输出目标"))
            col1.addWidget(self.mode)
            self.use_ai = QCheckBox("使用 AI 模型修复（推荐）")
            self.use_ai.setChecked(True)
            col1.addWidget(self.use_ai)
            self.denoise = QCheckBox("先降噪（老照片 / 噪点多时开启）")
            col1.addWidget(self.denoise)
            grid.addLayout(col1, 1)

            col2 = QVBoxLayout()
            col2.addWidget(QLabel("输出目录"))
            orow = QHBoxLayout()
            self.out_edit = QLineEdit()
            self.out_edit.setPlaceholderText("默认：图片所在目录下新建 “超分输出”")
            b_out = QPushButton("浏览…")
            b_out.setFixedWidth(70)
            b_out.clicked.connect(self.on_pick_outdir)
            orow.addWidget(self.out_edit)
            orow.addWidget(b_out)
            col2.addLayout(orow)
            col2.addWidget(QLabel("锐化强度"))
            shrow = QHBoxLayout()
            self.sharp = QSlider(Qt.Horizontal)
            self.sharp.setRange(0, 150)
            self.sharp.setValue(60)
            self.sharp_label = QLabel("60")
            self.sharp.setFixedWidth(160)
            self.sharp.valueChanged.connect(
                lambda vv: self.sharp_label.setText(str(vv))
            )
            shrow.addWidget(self.sharp)
            shrow.addWidget(self.sharp_label)
            col2.addLayout(shrow)
            grid.addLayout(col2, 1)
            rv.addLayout(grid)

            self.log = QPlainTextEdit()
            self.log.setReadOnly(True)
            self.log.setFixedHeight(92)
            self.log.setPlaceholderText("日志")
            rv.addWidget(self.log)
            body.addWidget(right, 1)

            # ---- bottom bar ----
            bottom = QHBoxLayout()
            self.bar = QProgressBar()
            self.bar.setRange(0, 100)
            self.bar.setValue(0)
            self.status = QLabel("就绪")
            self.status.setObjectName("Muted")
            self.b_open = QPushButton("打开输出目录")
            self.b_open.setEnabled(False)
            self.b_open.clicked.connect(self.on_open_outdir)
            self.b_start = QPushButton("开始处理", objectName="Primary")
            self.b_start.clicked.connect(self.on_start)
            self.b_cancel = QPushButton("取消", objectName="Danger")
            self.b_cancel.setEnabled(False)
            self.b_cancel.clicked.connect(self.on_cancel)
            bottom.addWidget(self.status, 0)
            bottom.addWidget(self.bar, 1)
            bottom.addWidget(self.b_open)
            bottom.addWidget(self.b_cancel)
            bottom.addWidget(self.b_start)
            v.addLayout(bottom)

            self.last_out_dir = None
            self._engine_load_thread = None
            self._start_engine_load()
            self.log_append(
                "欢迎！添加图片后点击「开始处理」。\n"
                "首次 AI 修复每张图需数十秒至数分钟（取决于原图大小与电脑性能）。",
            )

        # ---------- engine ----------
        def _start_engine_load(self):
            from PySide6.QtCore import QTimer

            class _Loader(QThread):
                def __init__(self, eng):
                    super().__init__()
                    self.eng = eng

                def run(self):
                    self.eng.load()

            self._engine_load_thread = _Loader(self.engine)
            self._engine_load_thread.finished.connect(self._on_engine_loaded)
            self._engine_load_thread.start()

        def _on_engine_loaded(self):
            self.engine_ready = True
            if self.engine.available:
                prov = self.engine.provider
                if prov == "DmlExecutionProvider":
                    txt, color = "AI 引擎：已就绪（GPU 加速）", "#34c37a"
                else:
                    txt, color = "AI 引擎：已就绪（CPU 模式）", "#34c37a"
                self.chip.setText(txt)
                self.chip.setStyleSheet(
                    f"QLabel{{background:#20301f;border-radius:9px;"
                    f"padding:5px 12px;color:{color};font-size:12px;}}"
                )
                self.log_append(f"AI 引擎加载成功，推理后端：{prov}")
            else:
                self.chip.setText("AI 引擎：不可用（使用快速增强）")
                self.chip.setStyleSheet(
                    "QLabel{background:#3a2630;border-radius:9px;"
                    "padding:5px 12px;color:#ff8f8f;font-size:12px;}"
                )
                self.log_append(f"AI 模型加载失败：{self.engine.error}\n"
                                "将回退为传统算法增强。")

        # ---------- file list ----------
        def add_paths(self, paths):
            added = 0
            for p in paths:
                pp = Path(p)
                if pp.is_dir():
                    files = sorted(
                        f for f in pp.iterdir()
                        if f.suffix.lower() in SUPPORTED_EXTS
                    )
                else:
                    files = [pp] if pp.suffix.lower() in SUPPORTED_EXTS else []
                for f in files:
                    if f.exists() and not self._find_row_by_path(str(f)):
                        it = QListWidgetItem(f"⏳  {f.name}")
                        it.setData(Qt.UserRole, {
                            "path": str(f), "status": "pending",
                            "detail": "", "out": None,
                        })
                        it.setToolTip(str(f))
                        self.list.addItem(it)
                        added += 1
            if added:
                self.status.setText(f"已添加 {added} 张图片")
                if self.list.currentRow() < 0:
                    self.list.setCurrentRow(0)

        def _find_row_by_path(self, path):
            for i in range(self.list.count()):
                if self.list.item(i).data(Qt.UserRole)["path"] == path:
                    return i
            return None

        def on_add_clicked(self):
            files, _ = QFileDialog.getOpenFileNames(
                self, "选择图片", "",
                "图片文件 (*.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff)",
            )
            self.add_paths(files)

        def on_remove(self):
            r = self.list.currentRow()
            if r >= 0:
                self.list.takeItem(r)

        def on_clear(self):
            if self.worker and self.worker.isRunning():
                return
            self.list.clear()
            self.preview.set_images(None, None)

        def on_pick_outdir(self):
            d = QFileDialog.getExistingDirectory(self, "选择输出目录")
            if d:
                self.out_edit.setText(d)

        def on_open_outdir(self):
            d = self.last_out_dir
            if d and Path(d).exists():
                os.startfile(d)  # noqa: S606

        # ---------- preview ----------
        def on_row_changed(self, row):
            if row < 0:
                return
            data = self.list.item(row).data(Qt.UserRole)
            from PySide6.QtCore import QThread as _T
            path = Path(data["path"])

            def load_qimg(p):
                pm = QPixmap(str(p))
                return pm.toImage() if not pm.isNull() else None

            orig = load_qimg(path)
            result = None
            if data.get("out") and Path(data["out"]).exists():
                result = load_qimg(data["out"])
            self.preview.set_images(orig, result)

        def update_item(self, row, status, detail=""):
            it = self.list.item(row)
            if not it:
                return
            data = it.data(Qt.UserRole)
            data["status"] = status
            if detail:
                data["detail"] = detail
            if status == "done" and data.get("out"):
                mark = "✅"
            elif status == "processing":
                mark = "🔄"
            elif status == "error":
                mark = "❌"
            else:
                mark = "⏳"
            it.setText(f"{mark}  {Path(data['path']).name}"
                       + (f"   ({detail})" if detail else ""))
            it.setData(Qt.UserRole, data)

        def log_append(self, text):
            self.log.appendPlainText(
                f"[{time.strftime('%H:%M:%S')}] {text}"
            )

        # ---------- process ----------
        def _settings(self):
            mode = ["4k", "x4", "x2"][self.mode.currentIndex()]
            denoise = "light" if self.denoise.isChecked() else None
            return {
                "mode": mode,
                "denoise": denoise,
                "sharpen": self.sharp.value(),
                "use_ai": self.use_ai.isChecked() and self.engine.available,
            }

        def on_start(self):
            if self.worker and self.worker.isRunning():
                return
            n = self.list.count()
            if n == 0:
                self.status.setText("请先添加图片")
                return
            jobs = []
            out_dir = None
            custom = self.out_edit.text().strip()
            if custom:
                out_dir = Path(custom)
            for r in range(n):
                data = self.list.item(r).data(Qt.UserRole)
                src = Path(data["path"])
                od = out_dir if out_dir else (src.parent / "超分输出")
                mode = ["4k", "x4", "x2"][self.mode.currentIndex()]
                suffix = {"4k": "_4K", "x4": "_x4", "x2": "_x2"}[mode]
                fmt = ".png"
                out = od / f"{src.stem}{suffix}{fmt}"
                k = 1
                while out.exists() and data.get("out") != str(out):
                    out = od / f"{src.stem}{suffix}({k}){fmt}"
                    k += 1
                self.list.item(r).setData(Qt.UserRole, {**data, "out": str(out)})
                jobs.append((r, src, out))
            self.last_out_dir = str(
                out_dir if out_dir else Path(jobs[0][2]).parent
            )
            self.bar.setValue(0)
            self.b_start.setEnabled(False)
            self.b_cancel.setEnabled(True)
            self.b_open.setEnabled(False)
            self.worker = Worker(self.engine, jobs, self._settings())
            self.worker.progress.connect(self.on_progress)
            self.worker.item_status.connect(self.update_item)
            self.worker.done_all.connect(self.on_done)
            self.worker.start()

        def on_progress(self, val, text):
            self.bar.setValue(val)
            self.status.setText(text)

        def on_done(self, ok, msg):
            self.b_start.setEnabled(True)
            self.b_cancel.setEnabled(False)
            self.status.setText(msg)
            self.bar.setValue(100 if ok else self.bar.value())
            if ok:
                self.b_open.setEnabled(True)
            self.log_append(msg)
            # 刷新当前预览
            r = self.list.currentRow()
            if r >= 0:
                self.on_row_changed(r)

        def on_cancel(self):
            if self.worker and self.worker.isRunning():
                self.worker.cancel()
                self.status.setText("正在取消…")

        def closeEvent(self, ev):  # noqa: N802
            if self.worker and self.worker.isRunning():
                self.worker.cancel()
                self.worker.wait(3000)
            super().closeEvent(ev)

    app = QApplication(sys.argv)
    app.setStyleSheet(QSS)
    win = MainWindow()
    win.show()
    return app.exec()


# ---------------------------------------------------------------- entry
def main() -> int:
    parser = argparse.ArgumentParser(description=APP_TITLE)
    parser.add_argument("--selftest", action="store_true",
                        help="运行引擎自测（无界面）")
    args, _ = parser.parse_known_args()
    if args.selftest:
        return run_selftest()
    try:
        return gui_main()
    except Exception:  # noqa: BLE001
        tb = traceback.format_exc()
        try:
            log = Path(os.environ.get("TEMP", ".")) / "AIEnhancer4K_错误日志.txt"
            log.write_text(tb, encoding="utf-8")
            import ctypes
            ctypes.windll.user32.MessageBoxW(
                None, f"程序启动失败，错误详情已保存到:\n{log}\n\n{tb[-600:]}",
                APP_TITLE, 0x10,
            )
        except Exception:  # noqa: BLE001
            pass
        return 1


if __name__ == "__main__":
    sys.exit(main())
