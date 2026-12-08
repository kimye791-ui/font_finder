"""
Claude 비전으로 로컬 분석 결과를 보정합니다 (선택 사항).

- 로컬 분석이 정확한 '측정값'(색상 hex, 외곽선 두께 등)을 주면
  Claude는 이미지를 보고 놓친 효과(다중 외곽선, 글로우, 3D 그림자 등)와 텍스트 내용을 채웁니다.
- 인증 정보(ANTHROPIC_API_KEY 또는 `ant auth login`)가 없으면 조용히 건너뜁니다.
"""

from __future__ import annotations

import base64
import io
import json
from typing import Any, Dict, Optional, Tuple

from PIL import Image

MODEL = "claude-opus-5-5"

_COLOR = {"type": "string", "description": "#RRGGBB hex"}

STYLE_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "text": {"type": "string", "description": "이미지 속 글자 그대로 (줄바꿈은 \\n)"},
        "background": {"type": "string", "description": "#RRGGBB hex, 투명/복잡하면 빈 문자열"},
        "fill": {
            "type": "object",
            "properties": {
                "type": {"type": "string", "enum": ["solid", "linear"]},
                "color": _COLOR,
                "angle": {"type": "number", "description": "CSS linear-gradient 각도. 180 = 위→아래, 90 = 왼→오른"},
                "stops": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"pos": {"type": "number"}, "color": _COLOR},
                        "required": ["pos", "color"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["type", "color", "angle", "stops"],
            "additionalProperties": False,
        },
        "strokes": {
            "type": "array",
            "description": "안쪽 → 바깥쪽 순서. width는 em 단위(글자 크기 대비, 예: 0.05)",
            "items": {
                "type": "object",
                "properties": {"color": _COLOR, "width": {"type": "number"}},
                "required": ["color", "width"],
                "additionalProperties": False,
            },
        },
        "shadows": {
            "type": "array",
            "description": "x, y, blur, spread 모두 em 단위. 3D 입체 그림자는 blur 0인 drop 여러 개로 표현",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": ["drop", "glow", "inner"]},
                    "color": _COLOR,
                    "opacity": {"type": "number"},
                    "x": {"type": "number"},
                    "y": {"type": "number"},
                    "blur": {"type": "number"},
                    "spread": {"type": "number"},
                },
                "required": ["type", "color", "opacity", "x", "y", "blur", "spread"],
                "additionalProperties": False,
            },
        },
        "font": {
            "type": "object",
            "properties": {
                "weight": {"type": "integer", "description": "100~900"},
                "letterSpacing": {"type": "number", "description": "em 단위"},
                "italic": {"type": "boolean"},
            },
            "required": ["weight", "letterSpacing", "italic"],
            "additionalProperties": False,
        },
        "notes": {"type": "array", "items": {"type": "string"}, "description": "사용자에게 보여줄 짧은 한국어 메모"},
    },
    "required": ["text", "background", "fill", "strokes", "shadows", "font", "notes"],
    "additionalProperties": False,
}

PROMPT = """이 이미지는 디자이너가 참고하려는 '텍스트 스타일 레퍼런스'입니다.
글자의 색상과 효과를 피그마에서 재현할 수 있도록 구조화된 스타일로 정리해 주세요.

로컬 픽셀 분석이 먼저 측정한 값입니다 (색상과 두께는 실제 픽셀에서 잰 값이라 대체로 정확합니다):
{local}

지침:
- 로컬 측정값이 이미지와 맞으면 그대로 유지하고, 이미지와 분명히 다를 때만 고치세요.
- 로컬 분석이 놓친 효과(두 번째 외곽선, 글로우, 입체/3D 그림자, 그라데이션 등)가 보이면 추가하세요.
- 3D 입체 글자처럼 두께감 있는 그림자는 같은 색 drop 그림자를 오프셋을 조금씩 늘려 3~6개로 표현하세요.
- 길이 값(width, x, y, blur, spread, letterSpacing)은 모두 em 단위입니다. 1em = 글자 크기.
- 단색이면 fill.type="solid", fill.color에 색, angle=0, stops=[]로 두세요.
- 그라데이션이면 fill.type="linear", fill.color에는 대표색, stops에 0~1 위치와 색을 넣으세요.
- text에는 이미지 속 글자를 그대로 적어 주세요.
- notes에는 피그마에서 직접 손봐야 할 부분(텍스처, 이미지 패턴 채우기 등 재현 불가 요소)을 짧은 한국어로 적어 주세요.
"""


def _image_block(image_bytes: bytes) -> Dict[str, Any]:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    if max(img.size) > 1400:
        s = 1400 / max(img.size)
        img = img.resize((int(img.width * s), int(img.height * s)))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": base64.standard_b64encode(buf.getvalue()).decode()},
    }


def refine_with_claude(image_bytes: bytes, local_style: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], str]:
    """(보정된 스타일 또는 None, 상태 메시지)"""
    try:
        import anthropic
    except ImportError:
        return None, "anthropic 패키지가 없어 AI 보정을 건너뛰었어요 (pip install anthropic)."

    local_view = {k: local_style.get(k) for k in ("background", "fill", "strokes", "shadows", "font")}
    content = [_image_block(image_bytes), {"type": "text", "text": PROMPT.format(local=json.dumps(local_view, ensure_ascii=False))}]
    params = dict(
        model=MODEL,
        max_tokens=16000,
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": STYLE_SCHEMA}},
        messages=[{"role": "user", "content": content}],
    )

    try:
        client = anthropic.Anthropic()
        try:
            # 안전 분류기가 거절하면 서버가 자동으로 다른 모델로 이어서 처리
            resp = client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **params)
        except TypeError:
            resp = client.messages.create(**params)
    except anthropic.AuthenticationError:
        return None, "Claude API 인증 정보가 없어 로컬 분석만 사용했어요 (ANTHROPIC_API_KEY 설정 또는 `ant auth login`)."
    except anthropic.RateLimitError:
        return None, "Claude API 사용량 한도에 걸려 로컬 분석만 사용했어요."
    except anthropic.APIStatusError as e:
        return None, f"Claude API 오류({e.status_code})로 로컬 분석만 사용했어요."
    except anthropic.APIConnectionError:
        return None, "Claude API에 연결하지 못해 로컬 분석만 사용했어요."
    except Exception as e:  # 인증 정보 자체가 없을 때 등
        if "authentication" in str(e).lower() or "api_key" in str(e).lower():
            return None, "Claude API 키가 설정되지 않아 로컬 분석만 사용했어요 (ANTHROPIC_API_KEY 환경변수 설정 후 서버 재시작)."
        return None, f"AI 보정을 건너뛰었어요: {e}"

    if resp.stop_reason == "refusal":
        return None, "AI가 이 이미지 분석을 거절해 로컬 분석만 사용했어요."
    text = next((b.text for b in resp.content if b.type == "text"), "")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None, "AI 응답을 해석하지 못해 로컬 분석만 사용했어요."

    fill = data.get("fill") or {}
    if fill.get("type") == "solid" or not fill.get("stops"):
        data["fill"] = {"type": "solid", "color": fill.get("color", "#000000")}
    else:
        data["fill"] = {"type": "linear", "angle": fill.get("angle", 180), "stops": fill["stops"]}
    if not data.get("background"):
        data["background"] = None
    return data, "Claude AI 보정 적용됨"
