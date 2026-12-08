# 한글·영문 폰트 파인더 AI + 텍스트 스타일 스튜디오

이미지 속 글씨의 **서체를 찾고**, 레퍼런스 이미지의 **색상·효과(채우기, 그라데이션, 외곽선, 그림자, 글로우)를 내 텍스트에 그대로 적용**해
**피그마에서 편집 가능한 레이어**로 보내는 도구입니다.

## 실행

```bash
./run.sh        # macOS / Linux
run.bat         # Windows
```

- 폰트 파인더: http://127.0.0.1:8000
- 텍스트 스타일 스튜디오: http://127.0.0.1:8000/style

### (선택) Claude AI 보정
`ANTHROPIC_API_KEY` 환경변수를 설정하면 로컬 분석이 놓친 효과와 글자 내용을 Claude가 보정합니다. 없으면 로컬 분석만 사용합니다.

## 피그마 플러그인
`figma-plugin/` 폴더 참고 → [figma-plugin/README.md](figma-plugin/README.md)

## 구성
| 파일 | 역할 |
|---|---|
| `main.py` | FastAPI 서버 |
| `font_engine.py` | 한글·영문 폰트 인식 모델 |
| `style_engine.py` | 레퍼런스 이미지 스타일 추출 (로컬) |
| `style_ai.py` | Claude 비전 보정 (선택) |
| `static/index.html` | 폰트 파인더 화면 |
| `static/style.html` | 텍스트 스타일 스튜디오 화면 |
| `figma-plugin/` | 피그마 플러그인 |
