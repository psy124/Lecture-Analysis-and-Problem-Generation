# 전공 강의 요점정리 & 객관식 예상문제 생성기 (Streamlit + LangGraph + Google Gemini)

대학교 전공 강의 자료(`.pdf`, `.txt`, `.md`)를 업로드하면 핵심 내용을 단원별로 요점정리하고, 시험 대비 **100% 객관식 예상문제**(정답·근거·오답 해설·출처 페이지 포함)를 생성해 UTF-8 `.txt` 파일로 다운로드할 수 있는 결정론적 Workflow 기반 Python 앱입니다.

## 핵심 아키텍처

1. **문서 전처리 (`src/preprocess.py`)**
   - `pypdf` / `PyMuPDF`, TXT, MD 파싱 및 `source`/`page`/`section` 메타데이터 보존
   - 원본 텍스트 보존 + 최소 전처리(`unicodedata.normalize("NFC")`, 제어문자 제거, 3회 이상 연속 줄바꿈 정리, 수식/코드/전문용어 보존)
   - `kiwipiepy`(Kiwi `split_into_sents`, `NNG`/`NNP` 명사 추출) 기반 한국어 문장 분리 및 키워드 추출
2. **컨텍스트 전략 자동 분기 (`src/retriever.py`)**
   - 입력 총 토큰 <= 임계치: **Long Context** (문서 전체 전달)
   - 임계치 초과: 문장 경계 기반 Chunking(10~20% overlap) + **로컬 인메모리 Hybrid RAG** (`nlpai-lab/KURE-v1` 또는 `BAAI/bge-m3` NumPy 코사인 유사도 + `BM25Okapi` + `RRF(k=60)`)
3. **결정론적 LangGraph 오케스트레이션 (`src/workflow.py`)**
   - `ingest_and_preprocess` → `extract_key_concepts` (`asyncio.gather` Sectioning 병렬 처리) → `draft_summary_and_mcqs` → `evaluate_quality` (독립 Verifier 루브릭 검증) → 조건부 엣지(`export_txt` vs `improve_draft` 순환)
   - 코드 수준 Hard Stop (`max_rounds=3`, `recursion_limit=20`) 및 Budget Guardrail (토큰/비용/스텝 초과 시 최선 결과 안전 반환)
4. **Google Gemini API & 보안 (`src/llm_client.py`, `src/prompts.py`, `src/harness.py`)**
   - 공식 `google-genai` SDK + `response_mime_type="application/json"` + Pydantic `response_schema`
   - 상단 `<context>` + 하단 `<instructions>`/`<input>` 구조 및 간접 프롬프트 주입 방어
   - 최소 권한 경로 화이트리스트(`workspace/inputs` 읽기 전용, `workspace/outputs/*.txt` 쓰기 전용), 체크포인트/재개(Resume), JSONL 관측성 로그

## 설치 및 실행 가이드

### 1) 가상환경 생성 및 패키지 설치
```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2) 환경변수 설정 (실제 Gemini API 모드 사용 시)
```bash
copy .env.example .env
# .env 파일에 GEMINI_API_KEY 입력 (또는 앱 좌측 사이드바에서 직접 마스킹 입력)
```

### 3) Streamlit 앱 실행
```bash
streamlit run app.py
```

### 4) Mock 테스트 모드 실행 방법 (API 키 불필요)
1. `streamlit run app.py`로 앱을 실행합니다.
2. 좌측 사이드바에서 **실행 모드: `Mock 테스트 모드`**를 선택합니다 (기본값).
3. 강의 자료를 업로드하거나, `Mock 테스트용 내장 샘플 강의 자료로 바로 실행하기` 체크를 유지한 채 **[요점정리 및 예상문제 생성]**을 클릭합니다.
4. 실시간 진행 바에서 `evaluate_quality` → `improve_draft` → `evaluate_quality` → `export_txt` 루브릭 개선 루프와 4개 결과 탭(요점정리 / 자가 테스트 / TXT 다운로드 / 실행 로그 & 품질 리포트)을 확인합니다.

### 5) 단위·통합 테스트 실행
```bash
pytest -v
```
