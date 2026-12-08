import os

# Windows/macOS 환경에서 torch와 onnxruntime을 함께 사용할 때 발생하는
# OpenMP 중복 초기화 강제 종료(OMP: Error #15 -> Failed to fetch 원인) 방지
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import io
import re
import sys
import threading
import traceback
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import onnxruntime as ort
import yaml
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image, ImageOps


def _prepare_image(
    image_bytes: bytes,
    invert: bool = False,
    enhance_contrast: bool = False,
) -> Image.Image:
    """RGBA 투명 배경을 흰색 배경으로 합성하고 선택적 반전/대비 보정을 적용합니다."""
    img = Image.open(io.BytesIO(image_bytes))
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(white_bg, rgba).convert("RGB")
    else:
        img = img.convert("RGB")

    if invert:
        img = ImageOps.invert(img)
    if enhance_contrast:
        img = ImageOps.autocontrast(img, cutoff=1)

    return img


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals)


def _cut_max(image_arr: np.ndarray, max_dim: int = 1024) -> np.ndarray:
    h, w = image_arr.shape[:2]
    if max(h, w) <= max_dim:
        return image_arr
    scale = max_dim / float(max(h, w))
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    pil_img = Image.fromarray(image_arr).resize((new_w, new_h), Image.Resampling.BILINEAR)
    return np.array(pil_img)


def _resize_with_pad(image_arr: np.ndarray, target_size: int) -> np.ndarray:
    h, w = image_arr.shape[:2]
    scale = target_size / float(max(h, w))
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = Image.fromarray(image_arr).resize((new_w, new_h), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (target_size, target_size), (255, 255, 255))
    offset_x = (target_size - new_w) // 2
    offset_y = (target_size - new_h) // 2
    canvas.paste(resized, (offset_x, offset_y))
    return np.array(canvas)


def _clean_english_font_name(raw_classname: str) -> str:
    base = os.path.splitext(raw_classname)[0]
    base = re.sub(
        r"[-_](Regular|Bold|Medium|Light|Thin|Black|SemiBold|ExtraBold|Italic|VariableFont.*)$",
        "",
        base,
        flags=re.IGNORECASE,
    )
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", base)
    spaced = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", " ", spaced)
    spaced = spaced.replace("_", " ").replace("-", " ").strip()
    return re.sub(r"\s+", " ", spaced)


def _norm_key(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9가-힣]", "", text).lower()


class HybridFontEngine:
    """
    한글(prenny/hangul-font-finder) + 영문(storia/font-classify-onnx) 하이브리드 폰트 인식 엔진 v3.2
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ko_model: Optional[Any] = None
        self._ko_repo_dir: Optional[str] = None
        self._ko_font_files: Dict[str, str] = {}
        self._en_session: Optional[ort.InferenceSession] = None
        self._en_config: Optional[Dict[str, Any]] = None
        self._loading_stage: str = "idle"
        self._last_error: Optional[str] = None

    def get_status(self) -> Dict[str, Any]:
        return {
            "ko_loaded": self._ko_model is not None,
            "en_loaded": self._en_session is not None,
            "loading_stage": self._loading_stage,
            "last_error": self._last_error,
        }

    def _index_korean_font_files(self, repo_dir: str) -> None:
        root = Path(repo_dir)
        mapping: Dict[str, str] = {}
        for ext in ("*.ttf", "*.otf", "*.woff", "*.woff2"):
            for fp in root.rglob(ext):
                rel_path = fp.relative_to(root).as_posix()
                stem_key = _norm_key(fp.stem)
                if stem_key and stem_key not in mapping:
                    mapping[stem_key] = rel_path
                clean_stem = re.sub(
                    r"(regular|medium|bold|light|r|m|b)$", "", stem_key, flags=re.IGNORECASE
                )
                if clean_stem and clean_stem not in mapping:
                    mapping[clean_stem] = rel_path
        self._ko_font_files = mapping

    def _find_ko_font_url(self, candidates: List[str]) -> Optional[str]:
        if not self._ko_repo_dir or not self._ko_font_files:
            return None
        for name in candidates:
            if not name:
                continue
            key = _norm_key(name)
            if key in self._ko_font_files:
                encoded_path = urllib.parse.quote(self._ko_font_files[key])
                return f"/ko-fonts/{encoded_path}"
        return None

    def _ensure_korean_model(self) -> Any:
        if self._ko_model is not None:
            return self._ko_model
        with self._lock:
            if self._ko_model is not None:
                return self._ko_model
            try:
                self._loading_stage = "한글 폰트 AI 모델 로딩 중 (~370MB, 최초 1회)..."
                self._last_error = None
                print(f"[FontEngine] {self._loading_stage}", flush=True)
                repo_dir = snapshot_download("prenny/hangul-font-finder")
                self._ko_repo_dir = repo_dir
                self._index_korean_font_files(repo_dir)
                if repo_dir not in sys.path:
                    sys.path.insert(0, repo_dir)
                from inference import FontIdentifier  # type: ignore

                self._ko_model = FontIdentifier(repo_dir)
                self._loading_stage = "ready"
                print("[FontEngine] 한글 모델 로딩 완료.", flush=True)
                return self._ko_model
            except Exception as exc:
                self._loading_stage = "error"
                self._last_error = f"한글 모델 로딩 실패: {exc}"
                traceback.print_exc()
                raise

    def _ensure_english_model(self) -> tuple[ort.InferenceSession, Dict[str, Any]]:
        if self._en_session is not None and self._en_config is not None:
            return self._en_session, self._en_config
        with self._lock:
            if self._en_session is not None and self._en_config is not None:
                return self._en_session, self._en_config
            try:
                self._loading_stage = "영문 폰트 AI 모델 로딩 중 (~50MB, 최초 1회)..."
                self._last_error = None
                print(f"[FontEngine] {self._loading_stage}", flush=True)
                config_path = hf_hub_download(
                    repo_id="storia/font-classify-onnx",
                    filename="model_config.yaml",
                )
                model_path = hf_hub_download(
                    repo_id="storia/font-classify-onnx",
                    filename="model.onnx",
                )
                with open(config_path, "r", encoding="utf-8") as f:
                    self._en_config = yaml.safe_load(f)
                self._en_session = ort.InferenceSession(
                    model_path,
                    providers=["CPUExecutionProvider"],
                )
                self._loading_stage = "ready"
                print("[FontEngine] 영문 모델 로딩 완료.", flush=True)
                return self._en_session, self._en_config
            except Exception as exc:
                self._loading_stage = "error"
                self._last_error = f"영문 모델 로딩 실패: {exc}"
                traceback.print_exc()
                raise

    def warmup_background(self) -> None:
        def _worker():
            try:
                self._ensure_korean_model()
                self._ensure_english_model()
            except Exception:
                pass

        t = threading.Thread(target=_worker, daemon=True)
        t.start()

    def predict_korean(self, image: Image.Image, top_k: int = 8) -> List[Dict[str, Any]]:
        model = self._ensure_korean_model()
        raw_preds = model.predict(image, top=top_k)
        results: List[Dict[str, Any]] = []
        for idx, item in enumerate(raw_preds):
            font_en = item.get("font", "")
            font_ko = item.get("korean_name") or font_en
            aliases = list(dict.fromkeys([font_en, font_ko] + list(item.get("same_shape_fonts", []))))
            prob = float(item.get("probability", 0.0))
            encoded_ko = urllib.parse.quote(font_ko)

            font_url = self._find_ko_font_url([font_en, font_ko] + aliases)
            if not font_url and item.get("font_path"):
                fp = Path(item["font_path"])
                if fp.exists() and self._ko_repo_dir:
                    try:
                        rel = fp.relative_to(Path(self._ko_repo_dir)).as_posix()
                        font_url = f"/ko-fonts/{urllib.parse.quote(rel)}"
                    except ValueError:
                        pass

            results.append(
                {
                    "rank": idx + 1,
                    "language": "ko",
                    "display_name": font_ko,
                    "family_name": font_en,
                    "aliases": [a for a in aliases if a],
                    "confidence": round(prob * 100, 2),
                    "source": "한글 무료 폰트 DB (1,279종)",
                    "download_url": f"https://noonnu.cc/search/{encoded_ko}",
                    "download_label": "눈누(Noonnu)에서 찾기",
                    "font_url": font_url,
                    "google_fonts_family": font_en if ("Noto Sans KR" in font_en or "Noto Serif KR" in font_en) else None,
                }
            )
        return results

    def predict_english(self, image: Image.Image, top_k: int = 8) -> List[Dict[str, Any]]:
        session, config = self._ensure_english_model()
        input_size = int(config.get("size", 300))
        classnames: List[str] = config["classnames"]

        arr = np.array(image, dtype=np.uint8)
        arr = _cut_max(arr, 1024)
        arr = _resize_with_pad(arr, input_size).astype(np.float32) / 255.0

        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
        tensor = np.expand_dims(np.transpose(arr, (2, 0, 1)), axis=0)

        logits = session.run(None, {"input": tensor})[0][0]
        probs = _softmax(logits)

        sorted_indices = np.argsort(probs)[::-1]
        seen_families = set()
        results: List[Dict[str, Any]] = []

        for idx in sorted_indices:
            raw_cls = classnames[int(idx)]
            clean_name = _clean_english_font_name(raw_cls)
            key = clean_name.lower()
            if key in seen_families:
                continue
            seen_families.add(key)

            prob = float(probs[int(idx)])
            encoded_en = urllib.parse.quote_plus(clean_name)
            results.append(
                {
                    "rank": len(results) + 1,
                    "language": "en",
                    "display_name": clean_name,
                    "family_name": clean_name,
                    "aliases": [clean_name, os.path.splitext(raw_cls)[0]],
                    "confidence": round(prob * 100, 2),
                    "source": "Google Fonts DB (~3,000종)",
                    "download_url": f"https://fonts.google.com/?query={encoded_en}",
                    "download_label": "Google Fonts에서 보기",
                    "font_url": None,
                    "google_fonts_family": clean_name,
                }
            )
            if len(results) >= top_k:
                break

        return results

    def identify(
        self,
        image_bytes: bytes,
        mode: str = "ko",
        invert: bool = False,
        enhance_contrast: bool = False,
        top_k: int = 8,
    ) -> Dict[str, Any]:
        processed = _prepare_image(
            image_bytes=image_bytes,
            invert=invert,
            enhance_contrast=enhance_contrast,
        )

        candidates: List[Dict[str, Any]] = []
        if mode == "ko":
            candidates = self.predict_korean(processed, top_k=top_k)
        elif mode == "en":
            candidates = self.predict_english(processed, top_k=top_k)
        else:
            half_k = max(4, top_k // 2 + 1)
            ko_list = self.predict_korean(processed, top_k=half_k)
            en_list = self.predict_english(processed, top_k=half_k)
            merged = sorted(ko_list + en_list, key=lambda x: x["confidence"], reverse=True)[:top_k]
            for i, item in enumerate(merged):
                item["rank"] = i + 1
            candidates = merged

        exact_match = None
        similar_fonts = candidates

        if candidates and candidates[0]["confidence"] >= 65.0:
            exact_match = candidates[0]
            similar_fonts = candidates[1:]

        return {
            "mode": mode,
            "exact_match": exact_match,
            "similar_fonts": similar_fonts,
            "all_candidates": candidates,
        }
