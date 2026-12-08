@echo off
chcp 65001 >nul
cd /d "%~dp0"

set PYTHON_BIN=
for %%P in ("py -3.11" "py -3.12" "py -3.10" "python") do (
  %%~P -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
  if not errorlevel 1 (
    set PYTHON_BIN=%%~P
    goto :found_py
  )
)

echo [오류] Python 3.10 이상이 필요합니다. (권장: Python 3.11)
pause
exit /b 1

:found_py
echo 사용 중인 Python: %PYTHON_BIN%
if not exist ".venv" (
  echo 가상환경(.venv) 생성 중...
  %PYTHON_BIN% -m venv .venv
)

call .venv\Scripts\activate.bat
python -m pip install --upgrade pip -q
pip install -r requirements.txt

echo 한글·영문 폰트 파인더 AI v3.2 서버를 시작합니다...
python main.py
pause
