# 강의 자료 요약정리 & 객관식 예상문제 생성기

> 대학교 전공 강의 자료(`.pdf`, `.txt`, `.md`, 이미지 슬라이드 `.png`/`.jpg`/`.webp`)를 업로드하면 핵심 내용을 흐름별로 요약 정리하고, 출처 페이지와 해설이 포함된 **100% 객관식 예상문제**를 자동 생성·검증해 주는 AI 학습 도우미입니다.

---

## 1. 프로젝트 소개

전공 시험을 준비할 때 방대한 강의 슬라이드와 PDF에서 핵심 개념을 구조화하고, 실제 시험 스타일의 객관식 연습 문제를 스스로 만드는 데에는 많은 시간이 듭니다. 본 프로젝트는 **LangGraph 기반 결정론적 멀티스텝 워크플로우**와 **독립 Verifier(품질 검증·개선 루프)**를 결합해, 원문 근거에 충실한 요점정리와 고품질 객관식 문제를 자동으로 생성합니다.

### 주요 기능
- **다양한 강의 자료 및 스캔 슬라이드 지원**: 텍스트 PDF, 스캔/이미지 PDF, 이미지 슬라이드(`.png`/`.jpg`/`.webp`), `.txt`, `.md` 파일을 일괄 파싱합니다. Windows 내장 OCR(`Windows.Media.Ocr`), `Tesseract`, `RapidOCR` 폴백을 지원합니다.
- **문서 길이에 따른 컨텍스트 전략 자동 분기**: 일반 분량은 **Long Context**로, 대용량 문서는 **로컬 Hybrid RAG (Dense + BM25 + RRF)**로 자동 전환합니다.
- **멀티 제공사 LLM & 로컬 무료 AI 지원**:
  - **로컬 무료 AI**: Ollama(포터블 런타임 동봉 지원, 기본 모델 `qwen2.5:7b` 자동 다운로드) · LM Studio
  - **클라우드 API**: Google Gemini · OpenAI(GPT) · Anthropic(Claude) · OpenAI 호환 API(OpenRouter / DeepSeek / Groq / Upstage Solar)
  - **Mock 테스트 모드**: API 키나 로컬 모델 없이 즉시 UI와 전체 파이프라인 체험 가능
- **품질 검증 및 자동 개선 루프 (Evaluator-Optimizer)**: 독립 Verifier가 4가지 루브릭(충실도·출처 표기·객관식 문항 품질·포괄성/스키마)을 평가하고, 미달 시 최대 3라운드까지 초안을 자동 보완합니다.
- **자가 테스트 UI & UTF-8 `.txt` 내보내기**: 웹 화면에서 바로 객관식 문제를 풀고 채점할 수 있으며, 복습용 `.txt` 파일 다운로드 및 과거 실행 이력 조회·이어하기(Checkpoint Resume)를 제공합니다.
- **보안·운영 가드레일**: 토큰/비용 예산 가드레일, API 키 세션 메모리 격리, SSRF/경로 이탈 방어, JSONL 관측성 로그, 원클릭 포터블 ZIP 배포본 빌드를 지원합니다.

---

## 2. 사용 기술

| 영역 | 기술 / 라이브러리 | 활용 내용 |
| :--- | :--- | :--- |
| **언어 & 웹 UI** | Python 3.10+, Streamlit (`>=1.40`) | 파일 업로드, 4개 결과 탭, 자가 테스트 채점, 실행 이력 관리 UI |
| **워크플로우 & 스키마** | LangGraph (`>=0.2.50`), Pydantic v2 (`>=2.9`) | 상태 그래프 오케스트레이션, 체크포인트 재개, Structured Output 스키마 검증 |
| **LLM SDK & 로컬 AI** | `google-genai`, `openai`, `anthropic`, Ollama | 멀티 제공사 구조화 출력(`response_schema` / `parse` / Forced Tool Use), 로컬 Ollama 자동 기동 및 모델 자동 Pull |
| **문서 파싱 & OCR** | PyMuPDF (`fitz`), `pypdf`, Pillow, Windows OCR / `pytesseract` / `rapidocr-onnxruntime` | PDF 텍스트·임베디드 다이어그램 추출, 스캔 슬라이드 다중 OCR 폴백 |
| **한국어 NLP & 검색** | `kiwipiepy`, `rank-bm25`, NumPy, `sentence-transformers` (선택) | 한국어 문장 분리·명사 추출, BM25 + Dense 임베딩(`KURE-v1`/`bge-m3`) Hybrid RAG 및 RRF 결합 |
| **테스트 & 배포** | `pytest`, `scripts/build_release.py`, `run.bat` / `run.sh` | 단위·통합·UI(`AppTest`) 테스트, 포터블 Python(필수 패키지 사전 포함) + 경량 Ollama(CPU+Vulkan) 동봉 포터블 ZIP 패키징 및 SHA-256 검증 |

### 프로젝트 구조
```text
.
├── app.py                   # Streamlit 웹 애플리케이션 UI
├── run.bat / run.sh         # Windows / macOS·Linux 원클릭 실행 스크립트
├── build_release.bat        # 포터블 배포 ZIP 빌드 스크립트
├── requirements.txt         # 기본 필수 패키지
├── requirements-full.txt    # 선택형 Dense 임베딩 및 RapidOCR 패키지
├── scripts/
│   └── build_release.py     # 클린 포터블 ZIP 생성기 (포터블 Python + 경량 Ollama 동봉 및 무결성 검증)
├── src/
│   ├── config.py            # 전역 설정, 멀티 제공사 모델 라우팅, 보안/예산 가드레일
│   ├── preprocess.py        # PDF/이미지/텍스트 파싱, NFC 정규화, Kiwi 문장 분리
│   ├── ocr.py               # Windows OCR / Tesseract / RapidOCR 폴백 엔진
│   ├── retriever.py         # Long Context / Hybrid RAG(Dense + BM25 + RRF) 분기
│   ├── schemas.py           # 요약·용어·오개념·객관식·평가 리포트 Pydantic 스키마
│   ├── prompts.py           # 단계별 프롬프트 템플릿
│   ├── llm_client.py        # 멀티 제공사 Structured Output 클라이언트 & 재시도 로직
│   ├── local_server.py      # 로컬/동봉 Ollama 자동 탐지·기동 및 기본 모델 자동 Pull
│   ├── workflow.py          # LangGraph 6단계 워크플로우 및 Verifier 개선 루프
│   ├── harness.py           # 예산 가드레일, 체크포인트, 경로 화이트리스트, JSONL 로거
│   └── exporter.py          # UTF-8 학습지 `.txt` 포맷터
└── tests/                   # 파이프라인, 로컬 서버, UI, 배포본 무결성 테스트 (67 tests)
```

---

## 3. 실행 방법

### 사전 준비
- **Windows 포터블 배포본(`dist/Lecture-Study-Guide-Generator-portable.zip`) 사용 시 (권장)**:
  - **Python 설치 불필요**: 독립 포터블 Python 런타임과 필수 패키지(`runtime/python/`), 경량 Ollama 런타임(CPU + Vulkan, `runtime/ollama/`)이 모두 동봉되어 있어 **압축 해제 후 `run.bat` 더블클릭만으로 즉시 실행**됩니다.
- **Git 저장소 직접 클론 / macOS·Linux 사용 시**:
  - **Python 3.10 이상** 설치
  - 로컬 무료 AI 사용 시 [Ollama](https://ollama.com) 설치 권장 (설치 후 모델이 없으면 첫 실행 시 `qwen2.5:7b` 자동 다운로드)
- **macOS / Linux 스캔 슬라이드 한글 OCR (선택)**:
  - macOS: `brew install tesseract tesseract-lang`
  - Ubuntu / Debian: `sudo apt-get install -y tesseract-ocr tesseract-ocr-kor`

### 방법 1: 원클릭 실행 (권장)
**Windows**
```bat
run.bat
```
- 폴더 안의 `run.bat`을 **더블클릭**하면 동봉된 포터블 Python 런타임(`runtime\python\`)을 우선 사용하여 별도의 Python 설치·패키지 설치 대기 없이 즉시 로컬/동봉 Ollama 확인 → 브라우저(`http://localhost:8501`) 자동 열기까지 한 번에 처리됩니다.
- 포터블 Python이 없는 Git 클론 환경에서는 자동으로 `.venv` 가상환경 생성 및 필수 패키지 설치로 폴백합니다.

**macOS / Linux**
```bash
chmod +x run.sh
./run.sh
```

### 방법 2: 수동 설치 및 실행
```bash
# 1. 저장소 클론
git clone https://github.com/psy124/Lecture-Analysis-and-Problem-Generation.git
cd Lecture-Analysis-and-Problem-Generation

# 2. 가상환경 생성 및 활성화
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

# 3. 필수 패키지 설치 (로컬 Dense 임베딩까지 설치하려면 requirements-full.txt 사용)
pip install -r requirements.txt

# 4. 앱 실행
streamlit run app.py
```

### 앱 실행 모드 선택 (30초 가이드)
1. **Mock 테스트 모드 (기본값)**: API 키 없이 내장 샘플 자료 또는 업로드한 자료로 전체 결과 화면을 즉시 체험합니다.
2. **로컬 AI 모델 모드 (무료)**: 사이드바에서 로컬 모드를 선택하면 PC의 Ollama(또는 동봉된 포터블 Ollama) / LM Studio로 API 비용 없이 실행합니다. 첫 실행 시 모델이 없으면 `qwen2.5:7b`(약 4.7GB)를 자동으로 다운로드합니다. (끄려면 `.env`에 `OLLAMA_AUTO_PULL=false` 설정)
3. **실제 AI API 모드**: Gemini, OpenAI, Claude, OpenAI 호환 API(OpenRouter / DeepSeek / Groq / Upstage) 중 제공사를 고르고 API 키를 입력합니다. 모든 키는 세션 메모리에만 유지됩니다.

### 테스트 및 포터블 배포본 빌드
```powershell
# 전체 단위·통합 테스트 실행
.venv\Scripts\python.exe -m pytest -v

# 다른 PC 전달용 포터블 ZIP 배포본 생성 (.env / .venv / 개인 작업 파일 자동 제외)
# 기본값으로 포터블 Python + 필수 패키지(full) 및 경량 Ollama(CPU + Vulkan) 동봉
build_release.bat
# 또는 세부 옵션 지정:
.venv\Scripts\python.exe scripts\build_release.py --python-bundle full --ollama-bundle lite
# Python 번들 옵션: full(기본값: Python+패키지 사전 포함, 오프라인 즉시 실행) | lite(Python+pip만 동봉) | none(미포함)
# Ollama 번들 옵션: lite(기본값: CPU+Vulkan) | cuda12 | full | none
```

---

## 4. 시스템 처리 흐름도

```mermaid
flowchart TD
    A["사용자 입력 (PDF / 이미지 슬라이드 / TXT / MD)"] --> B["1. ingest_and_preprocess (파싱 · OCR · NFC 정제 · Kiwi 문장 분리)"]
    B --> C{"문서 길이 판별"}
    C -->|"일반 분량"| D["Long Context (전문 투입)"]
    C -->|"대용량 문서"| E["Local Hybrid RAG (Dense + BM25 + RRF)"]
    D --> F["2. extract_key_concepts (단원별 핵심 개념 병렬 추출)"]
    E --> F
    F --> G["3. draft_summary_and_mcqs (요점정리 · 용어 · 오개념 · 100% 객관식 초안 생성)"]
    G --> H["4. evaluate_quality (독립 Verifier 4대 루브릭 검증)"]
    H --> I{"루브릭 통과 또는 Hard Stop (max_rounds=3 / 예산 한도)"}
    I -->|"미통과 및 재시도 가능"| J["5. improve_draft (피드백 기반 초안 개선)"]
    J --> H
    I -->|"통과 또는 안전 종료"| K["6. export_txt (UTF-8 학습지 TXT 저장 & 체크포인트 기록)"]
    K --> L["Streamlit 4개 결과 탭 출력 (요점정리 / 자가 채점 / TXT 다운로드 / 로그 리포트)"]
```

### 단계별 처리 요약
1. **전처리 & OCR (`ingest_and_preprocess`)**: PDF 텍스트와 임베디드 이미지·스캔 슬라이드를 추출하고, 수식·코드를 보존하는 최소 NFC 정규화 및 `kiwipiepy` 한국어 문장 분리·명사 추출을 수행합니다.
2. **컨텍스트 라우팅 & 단원 병렬 추출 (`extract_key_concepts`)**: 문서 길이에 따라 Long Context 또는 Hybrid RAG를 자동 선택하고 단원별로 핵심 개념을 병렬 추출합니다.
3. **초안 생성 (`draft_summary_and_mcqs`)**: Pydantic 스키마로 구조화된 전체 개관, 단원 요약, 핵심 용어, 빈출 오개념, 4지선다 객관식 예상문제(정답·해설·출처 페이지 포함)를 생성합니다.
4. **독립 품질 검증 & 개선 루프 (`evaluate_quality` ↔ `improve_draft`)**: 충실도(Faithfulness), 출처 정확도(Citation), 객관식 품질(MCQ Quality), 포괄성·스키마(Coverage & Schema) 4개 항목을 평가하고, 기준 미달 시 피드백을 반영해 개선합니다. 예산 초과나 최대 라운드 도달 시 최선(Best) 초안을 안전하게 채택합니다.
5. **결과 저장 & UI 렌더링 (`export_txt`)**: 완성된 학습지를 `workspace/outputs/`에 UTF-8 `.txt`로 저장하고, JSONL 실행 로그와 체크포인트를 남겨 언제든 이력을 복원할 수 있습니다.

---

## 5. 실행 결과

### 실제 강의 PDF 실행 지표 예시
전공 강의 자료(`02_텍스트 전처리와 토큰화.pdf`, 21페이지 추출, `gemini-3.5-flash-lite`)를 실행한 실제 파이프라인 로그 요약입니다.

| 단계 | 라운드 | 소요 시간 | 입력 / 출력 토큰 | 결과 요약 |
| :--- | :---: | :---: | :---: | :--- |
| `ingest_and_preprocess` | - | 2.05s | - | 21페이지 추출, 전략 `long_context` 자동 선택 |
| `extract_key_concepts` | 0 | 3.29s | 5,237 / 2,548 | 총 3개 단원 병렬 핵심 개념 추출 완료 |
| `draft_summary_and_mcqs` | 0 | 10.66s | 6,154 / 4,525 | 요점정리 및 객관식 5문항(4지선다) 초안 생성 |
| `evaluate_quality` | 0 | 5.59s | 8,201 / 2,102 | 루브릭 점수 **8.63 / 10** (통과 미달 → 개선 루프 진입) |
| `improve_draft` | 1 | 10.50s | 7,901 / 5,364 | Verifier 피드백 반영 초안 보완 완료 |
| `evaluate_quality` | 1 | 4.53s | 8,158 / 1,575 | 루브릭 점수 **10.00 / 10** (`passed_rubric` 통과) |
| `export_txt` | 1 | 0.004s | - | UTF-8 `.txt` 저장 완료 (총 소요 **36.6s**, 총 비용 약 **$0.051**) |

### Streamlit 앱 결과 화면 구성 (4개 탭)
1. **요점정리**: 전체 개관, 단원별 흐름 요약(페이지 출처 포함), 핵심 용어 사전, 시험 빈출 오개념·정정 카드
2. **객관식 예상문제 (자가 테스트)**: 난이도(`하`/`중`/`상`) 표시, 보기 선택 및 즉시 채점·정오표·상세 해설 확인
3. **TXT 미리보기 & 다운로드**: 인쇄·모바일 복습에 최적화된 UTF-8 `.txt` 전체 미리보기 및 원클릭 다운로드
4. **실행 로그 & 품질 리포트**: Verifier 4대 루브릭 점수, 단계별 Latency·토큰·예상 비용 테이블, 체크포인트 이력 관리

### 생성된 `.txt` 학습지 출력 예시 (발췌)
```text
==============================================================================
  [전공 시험 대비 요점정리 및 객관식 예상문제] 지능시스템2
==============================================================================
- 강의명        : 지능시스템2
- 원본 파일 목록: 02_텍스트 전처리와 토큰화.pdf
- 컨텍스트 전략 : Long Context (문서 전체 컨텍스트)
- 총 문항 수    : 5문항 (100% 객관식)
==============================================================================

[1. 강의 자료 요약 정리]
------------------------------------------------------------------------------
■ 1) 텍스트 입력과 전처리의 필요성  [02_텍스트 전처리와 토큰화.pdf, p.3], [p.6], [p.7]
  컴퓨터가 자연어 문장을 실제로 입력받아 처리하기 위해서는 토큰, 토큰 ID, 임베딩 벡터의
  단계를 거쳐야 한다 [02_텍스트 전처리와 토큰화.pdf, p.3]. 전처리는 단순한 지저분한 글자
  제거가 아니라 무엇을 버리고 무엇을 보존할지 결정하는 정보 설계 과정이다 [p.6].

■ 시험 빈출 흔한 오개념(Misconceptions) 정리
  1. [오개념] 정규화는 많이 할수록 텍스트 품질이 좋아지므로 최대한 적용하는 것이 좋다.
     [정  정] 정규화가 과도하면 정보 손실이 발생하므로 필요한 차이와 불필요한 차이를
             구분하여 적용해야 한다. [02_텍스트 전처리와 토큰화.pdf, p.9]

[3. 객관식 예상문제 (자가 테스트용)]
------------------------------------------------------------------------------
문제 03. [정규화 | 난이도: 상] 텍스트 정규화(Normalization)에 대한 설명으로 가장 올바른 것은?
   ① 정규화는 무조건 많이 적용할수록 모델의 성능 향상에 도움이 된다.
   ② 정규화 과정에서 US와 us, Apple과 apple은 항상 같은 표현으로 통합해야 한다.
   ③ 정규화는 필요한 차이와 불필요한 차이를 구분하여 적용해야 하며 과도하면 정보 손실이 발생한다.
   ④ 정규화는 토큰화 단계 이후에 수행되는 필수적인 유일한 전처리 기법이다.

[4. 정답 및 상세 해설]
------------------------------------------------------------------------------
■ 빠른 채점용 정답 표
  01번: ③   |   02번: ②   |   03번: ③   |   04번: ①   |   05번: ④

■ 문항별 상세 해설 (정답 근거 · 오답 해설 · 출처)
  [문제 03] 정답: ③ (3번)  |  출처: [02_텍스트 전처리와 토큰화.pdf, p.9]
    - 해설: 정답은 3번이다. 정규화는 필요한 차이와 불필요한 차이를 구분하는 작업이며
            과도할 경우 US와 us, Apple과 apple 같은 유의미한 구분이 사라져 정보 손실을
            유발한다 [02_텍스트 전처리와 토큰화.pdf, p.9]. ...
```

### 자동화 테스트 검증 결과
```text
$ .venv\Scripts\python.exe -m pytest -v
============================= 67 passed in 31.54s =============================
```
- 문서 전처리·혼합 이미지 PDF OCR, Hybrid RAG 분기, 멀티 제공사 Structured Output, 로컬/동봉 Ollama 자동 기동 및 모델 자동 Pull, 체크포인트 재개, 보안 가드레일(SSRF·경로 화이트리스트), 포터블 배포 ZIP 무결성 테스트 전 항목 통과
