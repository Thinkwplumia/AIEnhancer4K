@echo off
chcp 65001 >nul
REM ============================================================
REM  AI 图片超分修复助手 - 一键打包脚本
REM  用法: 双击运行，或在命令行执行 build_exe.bat
REM  产物: dist\AIEnhancer4K\AIEnhancer4K.exe
REM ============================================================
cd /d "%~dp0"

echo [1/3] 检查依赖...
python -m pip show pyinstaller >nul 2>&1 || python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple pyinstaller

echo [2/3] 开始打包 (约 3-8 分钟)...
python -m PyInstaller --noconfirm --clean --windowed ^
  --name AIEnhancer4K ^
  --icon assets\app.ico ^
  --add-data "models;models" ^
  --add-data "assets;assets" ^
  app\main.py

if errorlevel 1 (
  echo 打包失败，请查看上方报错信息。
  pause
  exit /b 1
)

echo [3/3] 打包完成！
echo 程序位置: %cd%\dist\AIEnhancer4K\AIEnhancer4K.exe
pause
