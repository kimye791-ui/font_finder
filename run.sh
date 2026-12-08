#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"

# 기존 8000번 포트에 남아있는 서버 정리
lsof -ti:8000 | xargs kill -9 2>/dev/null || true

PYTHON_BIN=""
for candidate in python3.11 python3.12 python3.10 python3; do
  if command -v "$candidate" >/dev/null 2>&1; then
    VER_OK=$("$candidate" -c 'import sys; print(1 if sys.version_info >= (3, 10) else 0)' 2>/dev/null || echo 0)
    if [ "$VER_OK" = "1" ]; then
      PYTHON_BIN="$candidate"
      break
    fi
  fi
done

if [ -z "$PYTHON_BIN" ]; then
  echo "❌ Python 3.10 이상이 필요합니다. (권장: Python 3.11)"
  echo "   https://www.python.org/downloads/macos/ 에서 설치 후 다시 실행해 주세요."
  exit 1
fi

echo "✅ 사용 중인 Python: $($PYTHON_BIN --version)"

if [ ! -d ".venv" ]; then
  echo "📦 가상환경(.venv) 생성 중..."
  "$PYTHON_BIN" -m venv .venv
fi

source .venv/bin/activate

echo "📦 필수 패키지 확인 및 설치 중..."
python -m pip install --upgrade pip -q
pip install -r requirements.txt

echo "🚀 한글·영문 폰트 파인더 AI v3.2 서버를 시작합니다... (http://127.0.0.1:8000)"
python main.py
