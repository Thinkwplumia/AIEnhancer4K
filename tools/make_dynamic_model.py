# -*- coding: utf-8 -*-
"""
将固定 64x64 输入的 realesrgan-x4.onnx 改造为动态尺寸输入。
流程:
  1. 修改图输入/输出形状为动态 (N,C,H,W)，清除中间 value_info
  2. onnx.checker 校验
  3. onnxruntime 实测多种输入尺寸 (64/128/152/224)
  4. 与原固定模型在相同 64x64 输入上做数值一致性对比 (max diff < 1e-3)
全部通过后才替换 models/realesrgan-x4.onnx，原文件备份到 backup_models/。
"""
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "models" / "realesrgan-x4.onnx"
BAK_DIR = ROOT / "backup_models"
DYN = ROOT / "models" / "realesrgan-x4-dyn.onnx"


def make_dynamic(src_path: Path, dst_path: Path) -> None:
    import onnx
    m = onnx.load(str(src_path))
    g = m.graph

    def to_dynamic(vi):
        tt = vi.type.tensor_type
        # onnx 1.23+: 字段名为 shape；旧版为 tensor_shape
        ts = tt.shape if hasattr(tt, "shape") else tt.tensor_shape
        names = ("N", "C", "H", "W")
        assert len(ts.dim) == 4, f"expect rank4, got {len(ts.dim)}"
        for i, nm in enumerate(names):
            d = ts.dim[i]
            d.ClearField("dim_value")
            d.ClearField("dim_param")
            d.dim_param = nm

    assert len(g.input) == 1 and len(g.output) == 1
    to_dynamic(g.input[0])
    to_dynamic(g.output[0])
    # 清除中间形状提示，交由 ORT 重新推导
    del g.value_info[:]
    onnx.checker.check_model(m)
    onnx.save(m, str(dst_path))
    print("dynamic model saved:", dst_path)


def bench_and_verify() -> bool:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess_fixed = ort.InferenceSession(str(SRC), sess_options=so,
                                      providers=["CPUExecutionProvider"])
    sess_dyn = ort.InferenceSession(str(DYN), sess_options=so,
                                    providers=["CPUExecutionProvider"])
    iname_f = sess_fixed.get_inputs()[0].name
    iname_d = sess_dyn.get_inputs()[0].name
    print("dyn input shape:", sess_dyn.get_inputs()[0].shape)

    rng = np.random.default_rng(0)

    # 1) 多尺寸前向
    for size in (64, 128, 152, 224):
        x = rng.random((1, 3, size, size), dtype=np.float32)
        out = sess_dyn.run(None, {iname_d: x})[0]
        ok_shape = out.shape == (1, 3, size * 4, size * 4)
        ok_finite = bool(np.isfinite(out).all())
        print(f"size {size}: out={out.shape} shape_ok={ok_shape} "
              f"finite={ok_finite}")
        if not (ok_shape and ok_finite):
            return False

    # 2) 与固定模型数值一致性 (64x64)
    x = rng.random((1, 3, 64, 64), dtype=np.float32)
    out_f = sess_fixed.run(None, {iname_f: x})[0]
    out_d = sess_dyn.run(None, {iname_d: x})[0]
    diff = float(np.abs(out_f - out_d).max())
    print(f"numeric max|diff| = {diff:.3e}")
    return diff < 1e-3


def main() -> int:
    print("=== DYNAMIC CONVERT START ===")
    make_dynamic(SRC, DYN)
    ok = bench_and_verify()
    print("VERIFY:", "PASS" if ok else "FAIL")
    if ok:
        BAK_DIR.mkdir(exist_ok=True)
        bak = BAK_DIR / "realesrgan-x4-fixed64.onnx"
        if not bak.exists():
            shutil.move(str(SRC), str(bak))
        shutil.move(str(DYN), str(SRC))
        print("replaced:", SRC)
        print("backup  :", bak)
        return 0
    DYN.unlink(missing_ok=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
