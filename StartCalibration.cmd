@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" sawtooth_app.py %*
) else if exist "%LocalAppData%\Programs\Python\Python312\python.exe" (
  "%LocalAppData%\Programs\Python\Python312\python.exe" -m pip install -r requirements.txt
  "%LocalAppData%\Programs\Python\Python312\python.exe" sawtooth_app.py %*
) else if exist "%LocalAppData%\Programs\Python\Python311\python.exe" (
  "%LocalAppData%\Programs\Python\Python311\python.exe" -m pip install -r requirements.txt
  "%LocalAppData%\Programs\Python\Python311\python.exe" sawtooth_app.py %*
) else if exist "%UserProfile%\.local\bin\uv.exe" (
  "%UserProfile%\.local\bin\uv.exe" run --with numpy --with pillow sawtooth_app.py %*
) else if exist "%LocalAppData%\Microsoft\WinGet\Packages\astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe\uv.exe" (
  "%LocalAppData%\Microsoft\WinGet\Packages\astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe\uv.exe" run --with numpy --with pillow sawtooth_app.py %*
) else (
  echo 未找到可用的 Python 或 uv。
  echo 请先安装 Python 3.10 以上版本，然后重新双击本脚本。
  pause
  exit /b 1
)
if errorlevel 1 (
  echo.
  echo 标定程序启动失败。请保留此窗口中的错误信息并发给我。
  pause
)
