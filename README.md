# 강의 자료 요약정리 & 객관식 예상문제 생성기

대학교 전공 강의 자료(`.pdf`, `.txt`, `.md`)를 업로드하면 핵심 내용을 흐름별로 요약 정리하고, 시험 대비 **100% 객관식 예상문제**(정답·근거·오답 해설·출처 페이지 포함)를 생성해 `.txt` 파일로 다운로드할 수 있는 Streamlit 앱입니다.

**Google Gemini, OpenAI (GPT), Anthropic (Claude), OpenAI 호환 API(OpenRouter / DeepSeek / Groq / Upstage / 로컬 Ollama)** 중 사용자가 보유한 어떤 API 키든 입력해 바로 사용할 수 있습니다.

---

## 가장 쉬운 실행 방법 (더블클릭 1번)

### Windows 사용자
폴더 안의 **`run.bat`** 파일을 **더블클릭**하면 끝입니다!
- 최초 1회만 가상환경(`.venv`) 생성과 필수 패키지 설치를 자동으로 처리합니다.
- 두 번째 실행부터는 바로 브라우저(`http://localhost:8501`)가 열립니다.

### macOS / Linux 사용자
```bash
chmod +x run.sh
./run.sh
```

---

## 앱 사용 방법 (30초 가이드)

1. **API 키 없이 바로 체험하기 (Mock 모드)**
   - 앱이 열리면 기본값이 **`Mock 테스트 모드`**입니다.
   - 강의 자료를 올리거나, 체크된 내장 샘플 자료 그대로 **[요점정리 및 예상문제 생성]** 버튼을 누르면 전체 결과를 바로 볼 수 있습니다.
2. **내 AI API 키로 실행하기 (Gemini / OpenAI / Claude / 호환 API)**
   - 좌측 사이드바에서 **`실제 AI API 모드`**를 선택합니다.
   - 사용 중인 **AI 제공사(Provider)**를 고르고 API 키를 붙여넣기만 하면 됩니다. (키 형식 오선택 시 자동 안내, 모든 키는 세션 메모리에만 유지)

---

## 핵심 아키텍처 요약

1. **문서 전처리 (`src/preprocess.py`)**: PDF(`pypdf`/`PyMuPDF`)·TXT·MD 파싱, NFC 최소 전처리(수식/코드 보존), `kiwipiepy` 문장 분리 및 명사 추출
2. **컨텍스트 전략 자동 분기 (`src/retriever.py`)**: 문서 길이에 따라 **Long Context** 또는 **로컬 Hybrid RAG(Dense + BM25 + RRF)** 자동 선택
3. **멀티 제공사 LLM 엔진 (`src/llm_client.py`)**: Gemini(`response_schema`) · OpenAI(`chat.completions.parse`) · Claude(Forced Tool Use) · OpenAI 호환 API 모두 Pydantic Structured Output 보장
4. **LangGraph 결정론적 워크플로우 (`src/workflow.py`)**: `전처리 → 단원 병렬 추출(Sectioning) → 요약/객관식 초안 생성 → 독립 Verifier 루브릭 검증/개선(Hard Stop max_rounds=3) → UTF-8 TXT 출력`
5. **운영 안정성 (`src/harness.py`)**: 내장 예산 가드레일(초과 시 최선 결과 안전 반환), 최소 권한 경로 화이트리스트, JSONL 관측성 로그

---

## 고급 옵션 (선택 사항)

- **로컬 모델 자동 다운로드**: Ollama는 설치되어 있지만 모델이 하나도 없으면, `run.bat`/`run.sh` 실행 시 또는 앱에서 생성을 시작할 때 기본 모델(`qwen2.5:7b`, 약 4.7GB)을 자동으로 받습니다(`ollama pull`). 끄려면 `.env`에 `OLLAMA_AUTO_PULL=false`를 설정하세요.
- **로컬 Dense 임베딩 모델(`KURE-v1` / `bge-m3`) 추가 설치**:
  ```powershell
  .venv\Scripts\pip.exe install -r requirements-full.txt
  ```
- **단위·통합 테스트 실행**:
  ```powershell
  .venv\Scripts\pytest.exe -v
  ```
