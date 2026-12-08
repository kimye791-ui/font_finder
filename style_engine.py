"""
텍스트 스타일 추출 엔진 (로컬 이미지 분석)

레퍼런스 이미지에서 글자의 채우기(단색/그라데이션), 외곽선(최대 2겹),
그림자/글로우, 배경색을 추정해 '스타일 JSON'으로 돌려줍니다.

모든 길이 값은 em 단위(= 글자 크기 대비 비율)로 저장되므로
웹 미리보기, SVG, 피그마 플러그인에서 글자 크기만 바꿔도 같은 비율로 적용됩니다.

스타일 JSON 형식 (웹/SVG/피그마 플러그인이 공유):
{
  "text": "샘플",
  "font": {"family": "...", "weight": 700, "letterSpacing": 0.0},
  "background": "#ffffff" | null,
  "fill": {"type": "solid", "color": "#RRGGBB"}
        | {"type": "linear", "angle": 90, "stops": [{"pos": 0, "color": "#.."}, ...]},
  "strokes": [{"color": "#..", "width": 0.06}],            # 안쪽→바깥쪽 순서, em
  "shadows": [{"type": "drop"|"glow", "color": "#..", "opacity": 1.0,
               "x": 0.04, "y": 0.06, "blur": 0.0, "spread": 0.0}],  # em
  "notes": ["..."]
}
"""

from __future__ import annotations

import io
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

MAX_DIM = 640


# ---------------------------------------------------------------- 유틸

def _hex(rgb) -> str:
    r, g, b = [int(max(0, min(255, round(float(c))))) for c in rgb[:3]]
    return f"#{r:02x}{g:02x}{b:02x}"


def _dist(a: np.ndarray, b) -> np.ndarray:
    return np.sqrt(np.sum((a.astype(np.float32) - np.asarray(b, dtype=np.float32)) ** 2, axis=-1))


def _dilate(mask: np.ndarray, it: int = 1) -> np.ndarray:
    m = mask.copy()
    for _ in range(it):
        n = m.copy()
        n[1:, :] |= m[:-1, :]
        n[:-1, :] |= m[1:, :]
        n[:, 1:] |= m[:, :-1]
        n[:, :-1] |= m[:, 1:]
        m = n
    return m


def _erode(mask: np.ndarray, it: int = 1) -> np.ndarray:
    return ~_dilate(~mask, it)


def _shift(mask: np.ndarray, dx: int, dy: int) -> np.ndarray:
    h, w = mask.shape
    out = np.zeros_like(mask)
    xs0, xs1 = max(0, -dx), min(w, w - dx)
    ys0, ys1 = max(0, -dy), min(h, h - dy)
    if xs1 <= xs0 or ys1 <= ys0:
        return out
    out[ys0 + dy : ys1 + dy, xs0 + dx : xs1 + dx] = mask[ys0:ys1, xs0:xs1]
    return out


def _otsu(values: np.ndarray) -> float:
    v = values.ravel()
    hist, edges = np.histogram(v, bins=128)
    hist = hist.astype(np.float64)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers)
    mu0 = m0 / np.maximum(w0, 1e-9)
    mu1 = (m0[-1] - m0) / np.maximum(w1, 1e-9)
    between = w0 * w1 * (mu0 - mu1) ** 2
    return float(centers[int(np.argmax(between))])


def _kmeans(pixels: np.ndarray, k: int, iters: int = 12, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    px = pixels.astype(np.float32)
    if len(px) <= k:
        return px, np.arange(len(px))
    centers = px[rng.choice(len(px), k, replace=False)]
    labels = np.zeros(len(px), dtype=np.int32)
    for _ in range(iters):
        d = np.stack([_dist(px, c) for c in centers], axis=1)
        labels = np.argmin(d, axis=1)
        for i in range(k):
            sel = px[labels == i]
            if len(sel):
                centers[i] = sel.mean(axis=0)
    return centers, labels


def _robust_color(pixels: np.ndarray) -> np.ndarray:
    return np.median(pixels.astype(np.float32), axis=0)


# ---------------------------------------------------------------- 단계별 분석

def _estimate_background(img: np.ndarray) -> np.ndarray:
    h, w, _ = img.shape
    b = max(2, min(h, w) // 40)
    border = np.concatenate(
        [img[:b].reshape(-1, 3), img[-b:].reshape(-1, 3), img[:, :b].reshape(-1, 3), img[:, -b:].reshape(-1, 3)]
    )
    centers, labels = _kmeans(border, 3)
    counts = np.bincount(labels, minlength=len(centers))
    return centers[int(np.argmax(counts))]


def _clean_mask(mask: np.ndarray) -> np.ndarray:
    # 작은 잡티 제거 (open) 후 원래 모양 복원
    opened = _dilate(_erode(mask, 1), 1)
    return opened & mask if opened.sum() > mask.sum() * 0.5 else mask


def _fit_fill(img: np.ndarray, sample: np.ndarray, bbox) -> Dict[str, Any]:
    """글자 획 중심선 픽셀로 단색/선형 그라데이션 판별 (이상치에 강한 반복 회귀)."""
    ys, xs = np.nonzero(sample)
    cols = img[ys, xs].astype(np.float32)
    if len(cols) < 10:
        return {"type": "solid", "color": _hex(_robust_color(cols) if len(cols) else [0, 0, 0])}

    # 가장 많은 색 무리를 기준으로 이상치(외곽선/그림자에 걸친 중심선) 제거
    centers, labels = _kmeans(cols, 3)
    counts = np.bincount(labels, minlength=len(centers))
    main = centers[int(np.argmax(counts))]

    x0, y0, x1, y1 = bbox
    nx = (xs - x0) / max(1, x1 - x0)
    ny = (ys - y0) / max(1, y1 - y0)
    A = np.stack([nx, ny, np.ones_like(nx)], axis=1)
    keep = _dist(cols, main) < 90
    coef = None
    for _ in range(4):
        if keep.sum() < 10:
            break
        coef, *_ = np.linalg.lstsq(A[keep], cols[keep], rcond=None)
        res = _dist(cols, A @ coef)
        cut = max(14.0, float(np.median(res[keep])) * 2.5)
        keep = res < cut
    if coef is None or keep.sum() < 10:
        return {"type": "solid", "color": _hex(main)}

    lum = np.array([0.299, 0.587, 0.114])
    vx, vy = float(coef[0] @ lum), float(coef[1] @ lum)
    if abs(vx) + abs(vy) < 1e-6:
        vx, vy = float(np.linalg.norm(coef[0])), float(np.linalg.norm(coef[1]))
    norm = math.hypot(vx, vy) or 1.0
    dx, dy = vx / norm, vy / norm

    kc, knx, kny = cols[keep], nx[keep], ny[keep]
    t = knx * dx + kny * dy
    t = (t - t.min()) / max(1e-6, (t.max() - t.min()))
    bins = [kc[t <= 0.12], kc[(t > 0.42) & (t < 0.58)], kc[t >= 0.88]]
    if any(len(b) < 5 for b in bins):
        return {"type": "solid", "color": _hex(_robust_color(kc))}
    c0, cm, c1 = [_robust_color(b) for b in bins]
    spread = float(np.linalg.norm(c1 - c0))
    if spread < 30:
        return {"type": "solid", "color": _hex(_robust_color(kc))}

    # CSS/피그마 각도 규칙: 0deg = 아래→위, 90deg = 왼쪽→오른쪽, 180deg = 위→아래
    angle = (math.degrees(math.atan2(dx, -dy)) + 360) % 360
    angle = (round(angle / 15) * 15) % 360
    stops = [{"pos": 0.0, "color": _hex(c0)}]
    if float(np.linalg.norm(cm - (c0 + c1) / 2)) > 20:
        stops.append({"pos": 0.5, "color": _hex(cm)})
    stops.append({"pos": 1.0, "color": _hex(c1)})
    return {"type": "linear", "angle": angle, "stops": stops}


def _fill_model_dist(img: np.ndarray, fill: Dict[str, Any], bbox) -> np.ndarray:
    """각 픽셀과 '예상 채우기 색' 사이의 거리."""
    h, w, _ = img.shape
    if fill["type"] == "solid":
        return _dist(img, _hex_to_rgb(fill["color"]))
    x0, y0, x1, y1 = bbox
    yy, xx = np.mgrid[0:h, 0:w]
    nx = (xx - x0) / max(1, x1 - x0)
    ny = (yy - y0) / max(1, y1 - y0)
    a = math.radians(fill["angle"])
    dx, dy = math.sin(a), -math.cos(a)
    t = nx * dx + ny * dy
    # bbox 범위로 정규화
    corners = [(cx * dx + cy * dy) for cx in (0, 1) for cy in (0, 1)]
    t = np.clip((t - min(corners)) / max(1e-6, max(corners) - min(corners)), 0, 1)
    stops = fill["stops"]
    pos = np.array([s["pos"] for s in stops])
    cols = np.array([_hex_to_rgb(s["color"]) for s in stops], dtype=np.float32)
    pred = np.stack([np.interp(t, pos, cols[:, c]) for c in range(3)], axis=-1)
    # 그라데이션 추정 오차를 감안해 단색 모델 중 가장 가까운 것도 허용
    d_pred = _dist(img, pred)
    d_any = np.min(np.stack([_dist(img, c) for c in cols]), axis=0)
    return np.minimum(d_pred, d_any + 10)


def _hex_to_rgb(h: str) -> List[float]:
    h = h.lstrip("#")
    return [int(h[i : i + 2], 16) for i in (0, 2, 4)]


def _find_offset(body: np.ndarray, rem: np.ndarray, max_off: int) -> Tuple[int, int, float]:
    """몸통을 (dx,dy)만큼 밀었을 때 남은 영역(그림자 후보)을 가장 잘 덮는 이동량."""
    best = (0, 0, -1e9)
    rsum = float(rem.sum())
    if rsum == 0:
        return best
    outside = ~(body | rem)
    step = 1 if max_off <= 24 else 2
    for dy in range(-max_off, max_off + 1, step):
        for dx in range(-max_off, max_off + 1, step):
            sh = _shift(body, dx, dy)
            score = (float((sh & rem).sum()) - 0.5 * float((sh & outside).sum())) / rsum
            if score > best[2]:
                best = (dx, dy, score)
    return best


# ---------------------------------------------------------------- 메인

def analyze_style(image_bytes: bytes) -> Dict[str, Any]:
    pil = Image.open(io.BytesIO(image_bytes))
    if pil.mode in ("RGBA", "LA") or (pil.mode == "P" and "transparency" in pil.info):
        rgba = pil.convert("RGBA")
        bg_white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        pil = Image.alpha_composite(bg_white, rgba)
    pil = pil.convert("RGB")
    scale = 1.0
    if max(pil.size) > MAX_DIM:
        scale = MAX_DIM / max(pil.size)
        pil = pil.resize((max(1, int(pil.width * scale)), max(1, int(pil.height * scale))), Image.Resampling.LANCZOS)
    img = np.asarray(pil).astype(np.uint8)
    h, w, _ = img.shape
    notes: List[str] = []

    # 1) 배경 & 전경 마스크
    bg = _estimate_background(img)
    dist_bg = _dist(img, bg)
    # 어두운 그림자처럼 배경과 차이가 작은 요소도 잡히도록 Otsu 값의 절반 수준으로 낮춤
    thr = float(min(max(28.0, _otsu(dist_bg) * 0.5), 60.0))
    fg = _clean_mask(dist_bg > thr)
    if fg.sum() < 30:
        return {
            "background": _hex(bg),
            "fill": {"type": "solid", "color": "#000000"},
            "strokes": [],
            "shadows": [],
            "notes": ["글자 영역을 찾지 못했습니다. 글자 부분만 좁게 선택해 보세요."],
            "metrics": {},
        }

    # 2) 거리(깊이) 맵: 반복 침식
    depth = np.zeros((h, w), dtype=np.int32)
    cur = fg.copy()
    d = 0
    while cur.any() and d < 80:
        d += 1
        depth[cur] = d
        cur = _erode(cur, 1)
    max_depth = d

    ys, xs = np.nonzero(fg)
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))

    # 3) 채우기: 가장 깊은 곳 픽셀이 '채우기' 색일 가능성이 높음
    # 획 중심선(깊이의 지역 최댓값) = 채우기 색이 나올 확률이 가장 높은 곳
    pad = np.pad(depth, 1)
    neigh_max = np.max(
        np.stack([pad[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w] for dy in (-1, 0, 1) for dx in (-1, 0, 1)]), axis=0
    )
    ridge = fg & (depth >= neigh_max) & (depth >= max(2, int(max_depth * 0.3)))
    deep = ridge if ridge.sum() >= 20 else (depth >= max(1, int(max_depth * 0.5)))
    fill = _fit_fill(img, deep, bbox)

    # 4) 채우기 영역 (예상 색과 가까운 픽셀) → 연결된 글자 몸통
    fdist = _fill_model_dist(img, fill, bbox)
    fill_mask = fg & (fdist < 48)
    fill_mask = _clean_mask(fill_mask)
    if fill_mask.sum() < 20:
        fill_mask = deep

    # 글자 높이로 em 크기 추정 (한 줄 기준 ~0.8em)
    fys, fxs = np.nonzero(fill_mask)
    text_h = max(4, int(fys.max() - fys.min()))
    em = text_h / 0.8

    # stroke 두께 상한 = 글자 몸통 두께 수준
    stroke_limit = max(2, int(em * 0.25))

    strokes: List[Dict[str, Any]] = []
    body = fill_mask.copy()
    remaining = fg & ~body

    # 5) 외곽선: 몸통 바깥 고리를 한 겹씩 넓히며 같은 색이 이어지는 동안 = 외곽선
    for _layer in range(2):
        ring1 = _dilate(body, 2) & ~body & remaining
        if ring1.sum() < max(15, 0.15 * (_dilate(body, 2) & ~body).sum()):
            break
        ring_cols = img[ring1]
        centers, labels = _kmeans(ring_cols, 2)
        counts = np.bincount(labels, minlength=2)
        sc = centers[int(np.argmax(counts))]
        # 배경색과 같으면 외곽선 아님
        if float(np.linalg.norm(sc - bg)) < thr:
            break
        # 너비 측정
        width = 0
        misses = 0
        ring_means: List[np.ndarray] = []
        grown = body.copy()
        for i in range(1, stroke_limit + 1):
            ring = _dilate(grown, 1) & ~grown
            if ring.sum() == 0:
                break
            near = ring & remaining & (_dist(img, sc) < 70)
            ratio = near.sum() / ring.sum()
            if ratio < 0.45:
                # 첫 1px는 안티에일리어싱으로 색이 섞여 있을 수 있으므로 한 번 봐줌
                if i == 1 and misses == 0:
                    misses += 1
                    grown = grown | ring
                    continue
                break
            width = i
            ring_means.append(_robust_color(img[near]))
            grown = grown | ring
        if width < 1 or width / em < 0.015:
            break
        # 바깥으로 갈수록 색이 크게 바래면 외곽선이 아니라 글로우(번짐)
        if len(ring_means) >= 3 and float(np.linalg.norm(ring_means[0] - ring_means[-1])) > 45:
            break
        strokes.append({"color": _hex(sc), "width": round(width / em, 4)})
        stroke_region = _dilate(body, width) & ~body
        remaining = remaining & ~stroke_region
        body = body | stroke_region

    # 6) 남은 픽셀 = 그림자 / 글로우 후보
    shadows: List[Dict[str, Any]] = []
    rem = _clean_mask(remaining & ~_dilate(body, 2))
    rem_area = rem.sum()
    if rem_area > max(30, 0.05 * body.sum()):
        sc = _robust_color(img[rem])
        max_off = max(3, int(em * 0.2))
        dx, dy, score = _find_offset(body, rem, max_off)
        # 그림자는 '몸통을 밀었을 때 남은 영역을 덮는' 정도로 판단
        sh = _shift(body, dx, dy)
        cover = (sh & rem).sum() / max(1, rem_area)
        # 블러 = (남은 면적 - 이동된 몸통이 새로 덮은 면적) / 둘레
        perimeter = max(1, (_dilate(body, 1) & ~body).sum())
        extra = max(0, rem_area - (sh & ~body).sum())
        blur = extra / perimeter

        # 반투명 추정: 그림자 색이 배경과 섞인 정도 (어두운 그림자는 검정 + 투명도로)
        opacity = 1.0
        color = sc
        lum_bg = float(np.dot(bg, [0.299, 0.587, 0.114]))
        lum_sh = float(np.dot(sc, [0.299, 0.587, 0.114]))
        sat = float(np.max(sc) - np.min(sc))
        if sat < 25 and lum_sh < lum_bg - 20 and blur > 1.5:
            opacity = round(min(1.0, max(0.15, (lum_bg - lum_sh) / max(1.0, lum_bg))), 2)
            color = np.array([0, 0, 0])

        # 몸통 둘레를 고르게 감싸고 있으면 글로우, 한쪽으로 치우쳐 있으면 그림자
        k = max(3, int(em * 0.03))
        around = _dilate(body, k + 2) & ~_dilate(body, 2)
        surround = (around & rem).sum() / max(1, around.sum())
        if surround > 0.6 or (abs(dx) <= 1 and abs(dy) <= 1):
            # 오프셋이 거의 없다 → 글로우(바깥 번짐)
            spread_px = 2
            grown = _dilate(body, 2)
            inner = rem & _dilate(body, 2 + k)
            if inner.sum() > 10:
                color = _robust_color(img[inner])
            for i in range(1, max_off * 2):
                ring = _dilate(grown, 1) & ~grown
                if ring.sum() == 0 or (ring & rem).sum() / ring.sum() < 0.3:
                    break
                spread_px = i
                grown |= ring
            shadows.append(
                {
                    "type": "glow",
                    "color": _hex(color),
                    "opacity": opacity if opacity < 1 else 0.9,
                    "x": 0.0,
                    "y": 0.0,
                    "blur": round(spread_px * 2.0 / em, 4),
                    "spread": round(spread_px * 0.15 / em, 4),
                }
            )
        elif cover > 0.25:
            shadows.append(
                {
                    "type": "drop",
                    "color": _hex(color),
                    "opacity": opacity,
                    "x": round(dx / em, 4),
                    "y": round(dy / em, 4),
                    "blur": round((blur * 2 if blur > 1.2 else 0) / em, 4),
                    "spread": 0.0,
                }
            )
        else:
            notes.append("글자 주변에 추가 효과(3D·텍스처 등)가 있는 것 같지만 로컬 분석으로는 판별이 어려워요.")

    # 7) 글자 굵기 추정: 몸통 두께 / em
    body_thick = (max_depth * 2) / em if not strokes else None
    weight = 400
    stem = float(np.percentile(depth[fill_mask], 90)) * 2 / em if fill_mask.any() else 0.1
    if stem > 0.16:
        weight = 900
    elif stem > 0.12:
        weight = 700
    elif stem > 0.085:
        weight = 500

    return {
        "background": _hex(bg),
        "fill": fill,
        "strokes": strokes,
        "shadows": shadows,
        "font": {"weight": weight, "letterSpacing": 0.0},
        "notes": notes,
        "metrics": {
            "em_px": round(em / scale, 1),
            "image_size": [int(w / scale), int(h / scale)],
            "bbox": [int(v / scale) for v in bbox],
            "stem_em": round(stem, 3),
            "body_thick_em": round(body_thick, 3) if body_thick else None,
        },
    }
