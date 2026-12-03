# AI 图片超分修复助手 (AIEnhancer4K)

一款运行在 Windows 上的独立桌面应用：把**模糊 / 低清图片修复并放大到 4K 高清**。
无需安装 Python、无需联网、不打开浏览器 —— 独立窗口，双击即用。

![引擎](https://img.shields.io/badge/AI引擎-Real--ESRGAN_x4-4f8cff) ![平台](https://img.shields.io/badge/平台-Windows_10/11-34c37a)

---

## 一、快速开始（普通用户）

1. 打开 `dist\AIEnhancer4K\` 文件夹，双击 **AIEnhancer4K.exe**
2. 把图片**拖进窗口左侧**（或点「添加图片」），支持批量
3. 选择输出目标（默认 **4K 长边 3840px**），点右下角 **「开始处理」**
4. 完成后点 **「打开输出目录」** 查看结果；选中列表项可在窗口中**拖动滑杆对比原图与修复效果**

> 输出默认保存在原图所在目录下自动新建的 `超分输出` 文件夹，也可在界面中自定义。

## 二、功能说明

| 功能 | 说明 |
| --- | --- |
| 输出目标 | 4K（长边 3840px）/ 4 倍放大 / 2 倍放大 |
| AI 模型修复 | Real-ESRGAN x4（RealESRGAN_x4plus 的 ONNX 版），擅长真实照片去模糊、去噪、细节重建 |
| 快速增强 | 无 AI 模型时的传统算法回退（Lanczos + 锐化），速度快、效果一般 |
| 先降噪 | 老照片、高 ISO 噪点图建议开启 |
| 锐化强度 | 0–150 可调，默认 60 |
| GPU 加速 | 自动检测 DirectML 兼容显卡（NVIDIA / AMD / Intel 均可）；无显卡自动用 CPU |
| 中途失败保护 | GPU 推理异常时自动降级 CPU 重试 |
| 批量处理 | 队列式逐张处理，可随时取消 |

## 三、处理速度参考

模型已优化为动态尺寸大分块推理（v1.1.0），耗时与图片面积成正比：

| 场景 | CPU（无独显） | 有独显（DirectML） |
| --- | --- | --- |
| 480p → 4K | 约 2–4 分钟 | 约 5–25 秒 |
| 720p → 4K | 约 4–8 分钟 | 约 15–60 秒 |

> 提示：追求速度可先用「2 倍放大」；有独显的电脑 v1.1.0 比 v1.0.0 明显更快（分块调度开销大幅降低）。

## 四、可靠性设计（v1.1.0）

- 引擎加载时自动进行一次冒烟推理自检，失败自动降级 CPU 后端
- GPU 推理中途异常自动重建 CPU 会话并重试当前图片
- 输出先写临时文件再原子替换，中断不会留下半截图片
- PNG 使用快速压缩级别，4K 大图保存提速明显

## 五、常见问题

- **杀毒软件报毒 / 提示未知发布者？** PyInstaller 打包的exe常见误报，添加信任即可。
- **首次启动较慢（3–10 秒）？** 正在加载 AI 模型与初始化图形加速，属正常现象。
- **为什么 AI 模式慢？** 超分是像素级重建计算。有独显的电脑会自动 GPU 加速。
- **支持哪些格式？** JPG / JPEG / PNG / WebP / BMP / TIF / TIFF；PNG 透明通道会保留。
- **输出图片太大？** 4K PNG 约 10–30MB/张，可在后续工具中转存 JPG。

## 六、开发者：从源码构建

```bat
:: 1. 安装依赖 (Python 3.10+)
pip install -r requirements.txt

:: 2. 下载 AI 模型 (~64MB，官方源失败自动切换国内镜像)
python tools\download_model.py

:: 3. 运行引擎自测（无界面）
python app\main.py --selftest

:: 4. 启动界面
python app\main.py

:: 5. 打包 exe（或直接双击 build_exe.bat）
python -m PyInstaller --noconfirm --clean --windowed --name AIEnhancer4K ^
  --icon assets\app.ico --add-data "models;models" --add-data "assets;assets" app\main.py
```

项目结构：

```
AIEnhancer4K\
├── app\main.py                 # 全部源码：超分引擎 + PySide6 界面
├── models\realesrgan-x4.onnx   # RealESRGAN_x4plus ONNX 权重 (~64MB，不入库，见上下载步骤)
├── assets\app.ico              # 应用图标
├── tools\download_model.py     # 模型下载脚本（含国内镜像回退）
├── tools\make_icon.py          # 图标生成脚本
├── tools\make_dynamic_model.py # ONNX 动态尺寸改造与数值校验工具
├── build_exe.bat               # 一键打包脚本
├── requirements.txt
└── dist\AIEnhancer4K\          # 打包产物（exe 在这里，不入库）
```

## 七、技术细节

- **推理**：ONNX Runtime（DirectML GPU EP 优先，CPU 回退）；模型已改造为**动态尺寸输入**，按推理后端自适应大分块 + 边缘填充拼接（GPU 224px / CPU 152px；兼容旧固定 64px 模型），内存占用低，任意尺寸图片均可处理
- **输入约定**：RGB、`x/255` 归一化，与该 ONNX 权重的参考实现保持一致
- **模型来源**：RealESRGAN_x4plus（[Real-ESRGAN 项目](https://github.com/xinntao/Real-ESRGAN)，BSD-3 License），ONNX 版本来自 [inpaint-web](https://github.com/lxfater/inpaint-web) 项目内置模型
- **界面**：PySide6 (Qt6)，深色主题，自绘前后对比预览组件
