import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import asyncio
import html as html_lib
import re
import ssl
import urllib.parse
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from font_engine import HybridFontEngine
from style_ai import refine_with_claude
from style_engine import analyze_style

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

engine = HybridFontEngine()
_noonnu_url_cache: Dict[str, str] = {}
_last_style: Dict[str, object] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine.warmup_background()
    yield


app = FastAPI(title="한글·영문 폰트 파인더 AI v3.2", version="3.2.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_webapp():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="index.html 파일을 찾을 수 없습니다.")
    return FileResponse(str(index_file))


@app.get("/style")
def serve_style_studio():
    page = STATIC_DIR / "style.html"
    if not page.exists():
        raise HTTPException(status_code=404, detail="style.html 파일을 찾을 수 없습니다.")
    return FileResponse(str(page))


@app.get("/health")
def health_check():
    return {"status": "ok", "version": "3.2.0", "loaded": engine.get_status()}


@app.get("/ko-fonts/{file_path:path}")
def serve_ko_font_file(file_path: str):
    if not engine._ko_repo_dir:
        raise HTTPException(status_code=404, detail="한글 모델이 아직 로드되지 않았습니다.")
    base_dir = Path(engine._ko_repo_dir).resolve()
    target = (base_dir / file_path).resolve()
    if not str(target).startswith(str(base_dir)) or not target.is_file():
        raise HTTPException(status_code=404, detail="폰트 파일을 찾을 수 없습니다.")
    return FileResponse(str(target))


def _resolve_noonnu_font_url_sync(font_name: str, aliases: str = "") -> str:
    cache_key = f"{font_name}::{aliases}"
    if cache_key in _noonnu_url_cache:
        return _noonnu_url_cache[cache_key]

    ssl_ctx = ssl._create_unverified_context()
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "ko-KR,ko;q=0.9,en-US;q=0.8,en;q=0.7",
    }
    norm = lambda t: re.sub(r"[^a-zA-Z0-9가-힣]", "", t).lower()

    raw_names = [font_name] + [a.strip() for a in aliases.split("|") if a.strip()]
    queries = []
    for rn in raw_names:
        cleaned = re.sub(r"\b(OTF|TTF|VF|Regular|Bold|Medium|Light)\b", "", rn, flags=re.IGNORECASE).strip()
        for cand in (rn.strip(), cleaned, cleaned.replace(" ", "")):
            if cand and cand not in queries:
                queries.append(cand)

    detail_path = None
    for q in queries[:5]:
        t_key = norm(q)
        try:
            su = f"https://noonnu.cc/search/{urllib.parse.quote(q)}"
            req = urllib.request.Request(su, headers=headers)
            with urllib.request.urlopen(req, timeout=7, context=ssl_ctx) as resp:
                page_html = html_lib.unescape(resp.read().decode("utf-8", errors="ignore"))

            matches = list(
                re.finditer(
                    r"""href=["'](?:https?://noonnu\.cc)?(?:/en)?(/font_page/\d+)["']""",
                    page_html,
                )
            )
            for m in matches:
                snippet = page_html[max(0, m.start() - 150) : m.end() + 450]
                if t_key and t_key in norm(snippet):
                    detail_path = m.group(1)
                    break
            if not detail_path and matches:
                detail_path = matches[0].group(1)
            if detail_path:
                break
        except Exception as e:
            print(f"[Noonnu] 검색 오류 ({q}): {e}", flush=True)

    if not detail_path:
        print(f"[Noonnu] 검색 결과 없음: {font_name}", flush=True)
        _noonnu_url_cache[cache_key] = ""
        return ""

    try:
        detail_url = f"https://noonnu.cc{detail_path}"
        req2 = urllib.request.Request(detail_url, headers=headers)
        with urllib.request.urlopen(req2, timeout=7, context=ssl_ctx) as resp2:
            detail_html = html_lib.unescape(resp2.read().decode("utf-8", errors="ignore"))

        urls = re.findall(
            r"""https?://[^'"\)\s<>]+?\.(?:woff2|woff|ttf|otf)(?:\?[^'"\)\s<>]*)?""",
            detail_html,
            re.IGNORECASE,
        )
        ui_skip = ("pretendard", "suit", "spoqa", "notosans", "inter", "roboto")
        filtered = [
            u
            for u in urls
            if not (any(k in u.lower() for k in ui_skip) and not any(k in font_name.lower() for k in ui_skip))
        ]
        pick_url = next(
            (u for u in reversed(filtered) if "jsdelivr.net" in u.lower() or "noonnu" in u.lower()),
            filtered[-1] if filtered else None,
        )
        if not pick_url:
            print(f"[Noonnu] 폰트 파일 URL 미발견: {font_name} ({detail_url})", flush=True)
            _noonnu_url_cache[cache_key] = ""
            return ""

        _noonnu_url_cache[cache_key] = pick_url
        print(f"[Noonnu] 매칭 성공: {font_name} -> {pick_url}", flush=True)
        return pick_url
    except Exception as e:
        print(f"[Noonnu] 상세 페이지 오류 ({font_name}): {e}", flush=True)
        _noonnu_url_cache[cache_key] = ""
        return ""


def _download_font_sync(url: str) -> tuple[bytes, str]:
    ssl_ctx = ssl._create_unverified_context()
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0", "Referer": "https://noonnu.cc/"},
    )
    with urllib.request.urlopen(req, timeout=12, context=ssl_ctx) as resp:
        data = resp.read()
    low = url.lower()
    if ".woff2" in low:
        mt = "font/woff2"
    elif ".woff" in low:
        mt = "font/woff"
    elif ".otf" in low:
        mt = "font/otf"
    else:
        mt = "font/ttf"
    return data, mt


@app.get("/api/noonnu-font-url")
async def get_noonnu_font_url(
    name: str = Query(..., min_length=1),
    aliases: str = Query(""),
):
    raw_url = await asyncio.to_thread(_resolve_noonnu_font_url_sync, name, aliases)
    if not raw_url:
        return {"ok": False, "proxy_url": None}
    proxy_url = f"/api/font-proxy?url={urllib.parse.quote(raw_url, safe='')}"
    return {"ok": True, "proxy_url": proxy_url, "raw_url": raw_url}


@app.get("/api/font-proxy")
async def proxy_font(url: str = Query(..., min_length=10)):
    try:
        data, mt = await asyncio.to_thread(_download_font_sync, url)
        return Response(content=data, media_type=mt, headers={"Cache-Control": "public, max-age=86400"})
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"폰트 다운로드 실패: {e}") from e


@app.post("/api/identify-font")
async def identify_font(
    image: UploadFile = File(...),
    mode: str = Form("ko"),
    invert: bool = Form(False),
    enhance_contrast: bool = Form(False),
    top_k: int = Form(8),
):
    if mode not in ("ko", "en", "both"):
        raise HTTPException(status_code=400, detail="mode는 'ko', 'en', 'both' 중 하나여야 합니다.")

    raw_bytes = await image.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="빈 이미지 파일입니다.")

    try:
        result = await asyncio.to_thread(
            engine.identify,
            image_bytes=raw_bytes,
            mode=mode,
            invert=invert,
            enhance_contrast=enhance_contrast,
            top_k=max(2, min(top_k, 15)),
        )
        return {"ok": True, "data": result}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"폰트 분석 중 오류 발생: {str(exc)}") from exc


@app.post("/api/last-style")
async def save_last_style(payload: Dict[str, object]):
    """웹 스튜디오에서 '피그마로 보내기'를 누르면 저장 → 피그마 플러그인이 가져갑니다."""
    _last_style.clear()
    _last_style.update(payload)
    return {"ok": True}


@app.get("/api/last-style")
def get_last_style():
    if not _last_style:
        raise HTTPException(status_code=404, detail="아직 보낸 스타일이 없습니다. 스튜디오에서 '피그마로 보내기'를 눌러 주세요.")
    return _last_style


@app.post("/api/analyze-style")
async def analyze_text_style(
    image: UploadFile = File(...),
    use_ai: bool = Form(True),
):
    raw_bytes = await image.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="빈 이미지 파일입니다.")
    try:
        local = await asyncio.to_thread(analyze_style, raw_bytes)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"스타일 분석 중 오류 발생: {exc}") from exc

    result = {"ok": True, "local": local, "style": local, "ai_used": False, "ai_message": "로컬 분석만 사용"}
    if use_ai:
        refined, msg = await asyncio.to_thread(refine_with_claude, raw_bytes, local)
        result["ai_message"] = msg
        if refined:
            refined["metrics"] = local.get("metrics", {})
            result["style"] = refined
            result["ai_used"] = True
    return result


if __name__ == "__main__":
    import threading
    import webbrowser
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    url = f"http://127.0.0.1:{port}"

    threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run("main:app", host="127.0.0.1", port=port, reload=False)
