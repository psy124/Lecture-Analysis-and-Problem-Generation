"""대학교 전공 강의 자료 요점정리 & 100% 객관식 예상문제 생성 Streamlit 앱."""

from __future__ import annotations

import os
import time
import uuid
from pathlib import Path
from typing import Any

import streamlit as st

from src.config import (
    MAX_TOTAL_UPLOAD_SIZE_MB,
    MAX_UPLOAD_FILE_SIZE_MB,
    OPENAI_COMPATIBLE_PRESETS,
    PROVIDER_DEFAULT_ROUTES,
    PROVIDER_ENV_KEYS,
    PROVIDER_LABELS,
    PROVIDER_MODELS,
    THINKING_LEVELS,
    PipelineConfig,
    ProviderName,
    allow_local_base_url,
    detect_provider_from_api_key,
    ensure_workspace_dirs,
    get_env_api_key,
    get_env_base_url,
    is_external_deployment,
)
from src.exporter import CHOICE_SYMBOLS
from src.harness import CheckpointManager, redact_sensitive_text, save_uploaded_input
from src.llm_client import (
    fetch_available_models,
    is_loopback_base_url,
    validate_compatible_base_url,
)
from src.local_server import (
    OllamaPullProgress,
    OllamaPullResult,
    ensure_ollama_model_available,
    ensure_ollama_running,
    is_ollama_default_url,
    resolve_optimal_local_settings,
)
from src.schemas import StudyGuideDraft
from src.workflow import StudyGuideWorkflowRunner

# Mock 테스트 모드에서 파일 업로드 없이도 즉시 시험해 볼 수 있는 내장 샘플 강의 자료
SAMPLE_LECTURE_MD = """# 1장. 프로세스와 스레드 (Process & Thread)

운영체제에서 프로세스(Process)는 실행 중인 프로그램의 인스턴스이며, 독립적인 주소 공간(Code, Data, Heap, Stack)을 할당받는다.
반면 스레드(Thread)는 프로세스 내부의 실행 흐름 단위로, 같은 프로세스 내 스레드들은 Code, Data, Heap 영역을 공유하지만 각 스레드는 고유한 Stack과 레지스터(PC 포함)를 독립적으로 유지한다.
문맥 교환(Context Switch)은 CPU가 현재 실행 중인 프로세스 상태를 PCB(Process Control Block)에 저장하고 다음 프로세스 상태를 복원하는 과정으로, 주소 공간(TLB/캐시) 전환 때문에 스레드 간 전환보다 오버헤드가 크다.

# 2장. CPU 스케줄링 (CPU Scheduling)

CPU 스케줄링의 목표는 CPU 이용률과 처리량(Throughput)을 최대화하고, 반환 시간(Turnaround Time), 대기 시간(Waiting Time), 응답 시간(Response Time)을 최소화하는 것이다.
SJF(Shortest-Job-First) 스케줄링은 평균 대기 시간을 수학적으로 최소화하지만, 긴 작업이 영원히 CPU를 할당받지 못하는 기아 현상(Starvation)을 유발할 수 있으며 이는 에이징(Aging) 기법으로 완화한다.
라운드 로빈(Round Robin, RR)은 시분할 시스템을 위해 고정된 시간 할당량(Time Quantum, q)을 부여하며, q가 너무 크면 FCFS처럼 동작하고 너무 작으면 문맥 교환 오버헤드가 급증한다.

# 3장. 교착상태와 동기화 (Deadlock & Synchronization)

임계 구역(Critical Section) 문제를 해결하려면 상호 배제(Mutual Exclusion), 진행(Progress), 한정된 대기(Bounded Waiting) 세 가지 조건을 모두 만족해야 한다.
교착상태(Deadlock)는 상호 배제, 점유와 대기(Hold and Wait), 비선점(No Preemption), 순환 대기(Circular Wait) 네 가지 필요조건이 동시에 성립할 때 발생한다.
은행원 알고리즘(Banker's Algorithm)은 자원 할당 전 안전 상태(Safe State) 여부를 검사하는 교착상태 회피(Avoidance) 기법이며, 예방(Prevention)과 달리 자원 이용률 저하를 줄이지만 최대 자원 요구량을 사전에 알아야 한다.
"""

NODE_PROGRESS_MAP: dict[str, float] = {
    "ingest_and_preprocess": 0.18,
    "extract_key_concepts": 0.42,
    "draft_summary_and_mcqs": 0.65,
    "evaluate_quality": 0.82,
    "improve_draft": 0.74,
    "export_txt": 1.00,
}

STOP_REASON_LABELS: dict[str, str] = {
    "passed_rubric": "루브릭 검증 통과 (정상 완료)",
    "programmatic_check_passed": "자동 형식 검사 통과 (원문 대조 미평가)",
    "programmatic_check_warning": "자동 형식 검사 경고 (원문 대조 미평가 — 즉시 반환)",
    "max_rounds_reached": "최대 개선 라운드 도달 (Hard Stop — 최선 결과 반환)",
    "budget_tokens_exceeded": "최대 토큰 예산 한도 도달 (Graceful Degradation)",
    "budget_cost_exceeded": "최대 비용(USD) 예산 한도 도달 (Graceful Degradation)",
    "budget_steps_exceeded": "최대 스텝 한도 도달 (Graceful Degradation)",
    "completed_unverified": "검증 미완료 상태에서 종료 (최선 결과 반환)",
}


@st.cache_resource(show_spinner=False)
def _auto_start_ollama_once() -> str:
    """앱 프로세스 시작 시 로컬 Ollama 서버를 1회 자동 기동한다."""
    if os.getenv("PYTEST_CURRENT_TEST"):
        return "skipped_test"
    return ensure_ollama_running(wait_timeout_sec=8.0).status


def _ensure_ollama_for_url(base_url: str) -> None:
    """로컬 기본 Ollama URL 호출 전 서버가 꺼져 있으면 자동으로 다시 실행한다."""
    if os.getenv("PYTEST_CURRENT_TEST"):
        return
    if is_ollama_default_url(base_url):
        ensure_ollama_running(wait_timeout_sec=8.0)


def _pull_ollama_model_with_ui(model: str) -> OllamaPullResult:
    """로컬 Ollama에 모델이 없으면 진행률 바와 함께 자동 다운로드(ollama pull)한다."""
    status_box = st.empty()
    progress_bar = st.progress(0.0, text=f"로컬 모델 `{model}` 설치 여부 확인 중...")
    seen = {"started": False}

    def _on_progress(progress: OllamaPullProgress) -> None:
        if not seen["started"]:
            seen["started"] = True
            status_box.info(
                f"로컬 모델 `{model}`이(가) 설치되어 있지 않아 자동으로 다운로드합니다. "
                "(최초 1회, 모델 크기에 따라 수 분 소요)"
            )
        frac = progress.fraction
        if frac is not None:
            done_mb = progress.completed / (1024 * 1024)
            total_mb = progress.total / (1024 * 1024)
            progress_bar.progress(
                frac,
                text=f"`{model}` 다운로드 중... {frac * 100:.0f}% ({done_mb:,.0f} / {total_mb:,.0f} MB)",
            )
        elif progress.status:
            final = progress.status.lower() == "success"
            progress_bar.progress(1.0 if final else 0.0, text=f"`{model}`: {progress.status}")

    result = ensure_ollama_model_available(model, progress_cb=_on_progress)
    progress_bar.empty()
    if result.status == "pulled":
        status_box.success(result.message)
    else:
        status_box.empty()
    return result


def _ensure_local_models_installed(config: PipelineConfig) -> None:
    """로컬 기본 Ollama 사용 시 워크플로우 실행 전 필요한 모델을 자동 설치하고, 실패 시 명확한 오류를 발생시킨다."""
    if os.getenv("PYTEST_CURRENT_TEST") or not is_ollama_default_url(config.base_url):
        return
    required = list(dict.fromkeys([config.light_model, config.standard_model, config.verifier_model]))
    for model in required:
        if not model:
            continue
        res = _pull_ollama_model_with_ui(model)
        if res.is_ready or res.status in ("server_unavailable", "skipped_policy"):
            # 서버 미응답은 이후 실제 호출 단계에서 연결 오류로 안내됨
            continue
        raise RuntimeError(res.message)


def _init_session_state() -> None:
    """Streamlit 세션 상태를 초기화한다 (API 키는 세션 메모리에만 유지)."""
    ensure_workspace_dirs()
    if not os.getenv("PYTEST_CURRENT_TEST") and allow_local_base_url() and not is_external_deployment():
        _auto_start_ollama_once()
    defaults: dict[str, Any] = {
        "last_result": None,
        "user_answers": {},
        "graded": False,
        "available_models_by_provider": {
            prov: list(models) for prov, models in PROVIDER_MODELS.items()
        },
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _render_sidebar() -> tuple[PipelineConfig, str, bool]:
    """좌측 사이드바: 실행 모드(Mock/로컬/API), 모델·API 키 설정, 출제 옵션, 모델 라우팅."""
    with st.sidebar:
        st.header("실행 설정")

        # 1) 실행 모드 토글
        mode_choice = st.radio(
            "실행 모드",
            options=["Mock 테스트 모드", "로컬 AI 모델 모드", "실제 AI API 모드"],
            index=0,
            help=(
                "Mock 테스트 모드: API·로컬 모델 없이 전체 LangGraph 파이프라인과 UI를 즉시 검증합니다.\n"
                "로컬 AI 모델 모드: API 키 없이 내 PC의 Ollama / LM Studio 로컬 모델로 실행합니다.\n"
                "실제 AI API 모드: Gemini / OpenAI / Claude / OpenAI 호환 API로 실행합니다."
            ),
        )
        mock_mode = mode_choice == "Mock 테스트 모드"
        local_mode = mode_choice == "로컬 AI 모델 모드"

        preset_name = ""
        base_url = ""
        preset_default_model = ""
        effective_api_key = ""
        fast_local_mode = False
        max_rounds = 3

        if local_mode:
            # 2-A) 로컬 AI 모델 전용 설정 (최적 서버·모델 자동 선택, 속도만 사용자 선택)
            st.subheader("로컬 AI 설정")
            provider: ProviderName = "openai_compatible"
            optimal_local = resolve_optimal_local_settings(
                probe_live=not bool(os.getenv("PYTEST_CURRENT_TEST"))
            )
            base_url = optimal_local.base_url
            preset_default_model = optimal_local.model
            st.caption(
                f"API 키 없이 최적의 로컬 AI 환경({optimal_local.runtime_label} · `{optimal_local.model}`)으로 "
                "자동 실행됩니다."
            )
            if optimal_local.needs_model_download:
                st.warning(
                    f"설치된 로컬 모델이 없습니다. 생성 시작 시 기본 모델 `{optimal_local.model}`(약 4.7GB)을 "
                    "자동으로 다운로드합니다."
                )
                if st.button(
                    f"지금 기본 모델 다운로드 ({optimal_local.model})",
                    key="pull_default_local_model",
                    use_container_width=True,
                ):
                    pull_res = _pull_ollama_model_with_ui(optimal_local.model)
                    if pull_res.is_ready:
                        st.rerun()
                    else:
                        st.error(pull_res.message)

            if is_external_deployment() and is_loopback_base_url(base_url):
                st.warning(
                    "외부 네트워크 배포 모드(`EXTERNAL_DEPLOYMENT=true`)에서는 보안(SSRF 차단)을 위해 "
                    "로컬(localhost/127.0.0.1/::1) 서버 호출이 차단됩니다."
                )

            local_speed_choice = st.radio(
                "로컬 생성 속도",
                options=[
                    "초고속 (추천 · 초안 1회, 약 1분 내외)",
                    "균형 (AI 검증 1회, 약 1.5~2분)",
                    "정밀 (단원별 추출 + 검증, 약 3~5분)",
                ],
                index=0,
                key="local_speed_profile",
                help=(
                    "초고속: 단원 개별 추출과 AI 재검증을 생략하고 1회 호출 + 코드 정합성 검사로 빠르게 생성합니다.\n"
                    "균형: 1회 통합 생성 후 AI Verifier가 1회 검증·보완합니다.\n"
                    "정밀: 단원별 순차 추출 후 최대 2회 검증·개선합니다."
                ),
            )
            if local_speed_choice.startswith("초고속"):
                fast_local_mode = True
                max_rounds = 0
            elif local_speed_choice.startswith("균형"):
                fast_local_mode = True
                max_rounds = 1
            else:
                fast_local_mode = False
                max_rounds = 2
        else:
            # 2-B) AI 제공사 선택 및 API 키 입력 (.env 자동 로드 + 마스킹 입력, 세션 메모리 전용)
            st.subheader("AI 제공사 & API 키")
            provider_keys: list[ProviderName] = [
                "gemini",
                "openai",
                "anthropic",
                "openai_compatible",
            ]
            provider = st.selectbox(
                "AI 제공사 (Provider)",
                options=provider_keys,
                index=0,
                format_func=lambda p: PROVIDER_LABELS[p],
                disabled=mock_mode,
            )

            env_var_name = PROVIDER_ENV_KEYS[provider]
            env_key = get_env_api_key(provider)

            if provider == "openai_compatible":
                preset_name = st.selectbox(
                    "호환 서비스 프리셋",
                    options=list(OPENAI_COMPATIBLE_PRESETS.keys()),
                    index=0,
                    key="compat_preset_name",
                    disabled=mock_mode,
                )
                preset_url, preset_default_model = OPENAI_COMPATIBLE_PRESETS[preset_name]
                base_url = st.text_input(
                    "Base URL",
                    value=preset_url or get_env_base_url(),
                    key=f"compat_base_url_{preset_name}",
                    placeholder="https://openrouter.ai/api/v1",
                    disabled=mock_mode,
                ).strip()
                if not mock_mode and is_external_deployment() and is_loopback_base_url(base_url):
                    st.warning(
                        "외부 네트워크 배포 모드(`EXTERNAL_DEPLOYMENT=true`)에서는 보안(SSRF 차단)을 위해 "
                        "로컬(localhost/127.0.0.1/::1) Base URL 호출이 차단됩니다."
                    )

            placeholder_map: dict[ProviderName, str] = {
                "gemini": "AIza... (세션 메모리에만 유지)",
                "openai": "sk-... (세션 메모리에만 유지)",
                "anthropic": "sk-ant-... (세션 메모리에만 유지)",
                "openai_compatible": "API 키 입력 (로컬 Ollama는 비워둬도 됨)",
            }
            if env_key:
                st.caption(f"`.env`에서 `{env_var_name}`가 자동 감지되었습니다.")
            elif not mock_mode:
                st.caption(f"사용 중인 {PROVIDER_LABELS[provider]} API 키를 아래에 입력하세요.")

            api_key_widget_key = (
                f"api_key_input_{provider}_{preset_name}"
                if provider == "openai_compatible"
                else f"api_key_input_{provider}"
            )
            ui_api_key = st.text_input(
                f"{env_var_name} (세션 메모리 전용)",
                type="password",
                key=api_key_widget_key,
                placeholder=placeholder_map[provider],
                disabled=mock_mode,
                help="입력된 키는 메모리(session_state)에만 유지되며 로그나 파일에 절대 저장되지 않습니다.",
            )
            effective_api_key = ui_api_key.strip() or env_key

            # API 키 접두사 기반 오선택 안내
            if not mock_mode and effective_api_key:
                detected = detect_provider_from_api_key(effective_api_key)
                if detected and detected != provider:
                    st.warning(
                        f"입력하신 키 형식이 **{PROVIDER_LABELS[detected]}** 키로 보입니다. "
                        f"위 제공사 선택을 `{PROVIDER_LABELS[detected]}`로 맞춰 주세요."
                    )

        st.divider()

        # 3) 출제 옵션
        st.subheader("객관식 출제 옵션")
        num_questions = st.slider(
            "객관식 문항 수",
            min_value=5,
            max_value=30,
            value=10,
            step=1,
        )
        choice_label = st.radio(
            "보기 수",
            options=["4지선다", "5지선다"],
            index=0,
            horizontal=True,
        )
        num_choices = 4 if choice_label == "4지선다" else 5

        # 4) 모델 라우팅 설정 (로컬 AI 모드에서는 자동 최적 모델 적용)
        if local_mode:
            light_model = standard_model = verifier_model = preset_default_model
            light_thinking = "low"
            standard_thinking = "medium"
            verifier_thinking = "high"
        else:
            st.divider()
            st.subheader("모델 라우팅 설정")
            with st.expander("단계별 모델 / Thinking 설정", expanded=False):
                model_cache_key = (
                    f"{provider}::{preset_name}::{base_url}"
                    if provider == "openai_compatible"
                    else provider
                )
                model_widget_scope = (
                    f"{provider}_{preset_name}_{base_url}"
                    if provider == "openai_compatible"
                    else provider
                )

                can_fetch = (not mock_mode) and (
                    bool(effective_api_key)
                    or (
                        provider == "openai_compatible"
                        and allow_local_base_url()
                        and is_loopback_base_url(base_url)
                    )
                )
                if can_fetch:
                    if st.button("내 API 키의 사용 가능 모델 불러오기", use_container_width=True):
                        try:
                            live_models = fetch_available_models(
                                provider=provider,
                                api_key=effective_api_key,
                                base_url=base_url,
                            )
                            if live_models:
                                st.session_state["available_models_by_provider"][
                                    model_cache_key
                                ] = live_models
                                st.success(f"사용 가능한 모델 {len(live_models)}개를 불러왔습니다.")
                            else:
                                st.warning("조회된 모델이 없어 기본 프리셋을 유지합니다.")
                        except Exception as exc:
                            safe_err = redact_sensitive_text(str(exc), [effective_api_key])
                            st.error(f"모델 목록 조회 실패: {safe_err}")

                model_options: list[str] = list(
                    st.session_state["available_models_by_provider"].get(
                        model_cache_key, PROVIDER_MODELS[provider]
                    )
                )
                if preset_default_model and preset_default_model not in model_options:
                    model_options.insert(0, preset_default_model)

                def_light, def_std, def_ver = PROVIDER_DEFAULT_ROUTES[provider]
                if preset_default_model:
                    def_light = def_std = def_ver = preset_default_model

                def _pick_default(preferred: str, fallback_idx: int) -> int:
                    if preferred in model_options:
                        return model_options.index(preferred)
                    return min(fallback_idx, len(model_options) - 1)

                custom_model = ""
                if provider == "openai_compatible":
                    custom_model = st.text_input(
                        "직접 모델명 입력 (선택 — 입력 시 전 단계 적용)",
                        value="",
                        key=f"custom_model_{model_widget_scope}",
                        placeholder="예: deepseek-chat, openai/gpt-4.1-mini",
                    ).strip()

                light_model = st.selectbox(
                    "경량 모델 (단원 추출/요약)",
                    options=model_options,
                    index=_pick_default(def_light, 0),
                    key=f"light_model_{model_widget_scope}",
                )
                standard_model = st.selectbox(
                    "일반 모델 (요약 통합/객관식 출제)",
                    options=model_options,
                    index=_pick_default(def_std, 0),
                    key=f"std_model_{model_widget_scope}",
                )
                verifier_model = st.selectbox(
                    "검증 모델 (독립 Verifier)",
                    options=model_options,
                    index=_pick_default(def_ver, 0),
                    key=f"ver_model_{model_widget_scope}",
                )

                if custom_model:
                    light_model = standard_model = verifier_model = custom_model

                if provider == "gemini":
                    light_thinking = st.selectbox(
                        "경량 Thinking Level (Gemini)",
                        options=THINKING_LEVELS,
                        index=THINKING_LEVELS.index("low"),
                    )
                    standard_thinking = st.selectbox(
                        "일반 Thinking Level (Gemini)",
                        options=THINKING_LEVELS,
                        index=THINKING_LEVELS.index("medium"),
                    )
                    verifier_thinking = st.selectbox(
                        "검증 Thinking Level (Gemini)",
                        options=THINKING_LEVELS,
                        index=THINKING_LEVELS.index("high"),
                    )
                else:
                    light_thinking = "low"
                    standard_thinking = "medium"
                    verifier_thinking = "high"

    config = PipelineConfig(
        mock_mode=mock_mode,
        provider=provider,
        base_url=base_url,
        fast_local_mode=fast_local_mode,
        num_questions=int(num_questions),
        num_choices=int(num_choices),
        light_model=light_model,
        light_thinking=light_thinking,  # type: ignore[arg-type]
        standard_model=standard_model,
        standard_thinking=standard_thinking,  # type: ignore[arg-type]
        verifier_model=verifier_model,
        verifier_thinking=verifier_thinking,  # type: ignore[arg-type]
        max_rounds=max_rounds,
    )
    return config, effective_api_key, local_mode


def _execute_workflow_with_live_ui(
    *,
    config: PipelineConfig,
    api_key: str,
    lecture_title: str | None = None,
    input_paths: list[Path] | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """st.status와 진행 바로 실시간 상태를 표시하며 LangGraph 워크플로우를 실행한다."""
    progress_bar = st.progress(0.0, text="워크플로우 초기화 중...")
    metric_cols = st.columns(4)
    strategy_slot = metric_cols[0].empty()
    round_slot = metric_cols[1].empty()
    tokens_slot = metric_cols[2].empty()
    cost_slot = metric_cols[3].empty()

    strategy_slot.metric("컨텍스트 전략", "분석 중...")
    round_slot.metric("개선 라운드", f"0 / {config.max_rounds}")
    tokens_slot.metric("누적 토큰", "0")
    cost_slot.metric("누적 비용 (USD)", "$0.0000")

    with st.status("LangGraph 결정론적 워크플로우 실행 중...", expanded=True) as status_box:

        def on_progress(event: dict[str, Any]) -> None:
            node = event.get("node", "")
            label = event.get("label", node)
            phase = event.get("phase", "")
            detail = event.get("detail", "")
            strategy = event.get("context_strategy", "")
            r_num = event.get("round_num", 0)
            max_r = event.get("max_rounds", config.max_rounds)
            tot_tok = event.get("total_tokens", 0)
            est_cost = event.get("estimated_cost_usd", 0.0)

            prog = NODE_PROGRESS_MAP.get(node, 0.5)
            if phase == "start":
                progress_bar.progress(max(0.05, prog - 0.08), text=f"실행 중: {label}")
                status_box.write(f"▶ **{label}** 시작... {detail}")
            else:
                progress_bar.progress(prog, text=f"완료: {label}")
                status_box.write(f"✔ **{label}** 완료 — {detail}")
                if node == "ingest_and_preprocess":
                    for warn in event.get("preprocess_warnings", []):
                        status_box.warning(warn)

            if strategy:
                strategy_display = (
                    "Long Context" if strategy == "long_context" else "Hybrid RAG (RRF)"
                )
                strategy_slot.metric("컨텍스트 전략", strategy_display)
            round_slot.metric("개선 라운드", f"{r_num} / {max_r}")
            tokens_slot.metric("누적 토큰", f"{tot_tok:,}")
            cost_slot.metric("누적 비용 (USD)", f"${est_cost:.4f}")

        try:
            runner = StudyGuideWorkflowRunner(
                config=config,
                api_key=api_key,
                progress_callback=on_progress,
            )
            result = runner.run(
                lecture_title=lecture_title or "전공 강의 요약",
                input_files=input_paths or [],
                run_id=run_id,
            )
        except Exception:
            progress_bar.progress(1.0, text="오류 발생으로 중단됨")
            status_box.update(label="워크플로우 실행 오류", state="error")
            raise

        stop_label = STOP_REASON_LABELS.get(
            result.get("stop_reason", ""), result.get("stop_reason", "완료")
        )
        progress_bar.progress(1.0, text=f"완료: {stop_label}")
        status_box.update(label=f"워크플로우 완료 — {stop_label}", state="complete")

    return dict(result)


def _render_tab_summary(draft: StudyGuideDraft) -> None:
    """탭 1 — 요점정리: 전체 개관, 강의 자료 요약 정리(출처 표기), 핵심 용어, 흔한 오개념."""
    st.subheader("전체 개관")
    st.info(draft.overview)

    st.subheader("강의 자료 요약 정리")
    for idx, section in enumerate(draft.section_summaries, start=1):
        cit_text = ", ".join(c.format_tag() for c in section.citations)
        with st.expander(f"{idx}. {section.section_title}  {cit_text}", expanded=True):
            if section.summary_paragraph.strip():
                st.markdown(section.summary_paragraph.strip())
            if section.bullet_points:
                st.markdown("**세부 핵심 정리**")
                for bullet in section.bullet_points:
                    st.markdown(f"- {bullet}")

    st.subheader("시험 대비 핵심 용어 정리")
    glossary_rows = [
        {
            "용어": item.term,
            "핵심 정의": item.definition,
            "출처": item.citation.format_tag(),
        }
        for item in draft.glossary
    ]
    st.table(glossary_rows)

    st.subheader("흔한 오개념 요약 (시험 함정 포인트)")
    for idx, item in enumerate(draft.misconceptions, start=1):
        st.warning(
            f"**{idx}. 오개념:** {item.misconception}\n\n"
            f"**정정:** {item.correction} `{item.citation.format_tag()}`"
        )


def _render_tab_mcqs(draft: StudyGuideDraft, run_id: str) -> None:
    """탭 2 — 객관식 예상문제 (자가 테스트 뷰 + 채점 + 정답/해설 토글)."""
    col_top_l, col_top_r = st.columns([2, 1])
    with col_top_l:
        st.caption("먼저 보기를 선택해 스스로 풀어본 뒤 채점하거나, 우측 토글로 정답과 상세 해설을 확인하세요.")
    with col_top_r:
        show_solutions = st.toggle("정답 및 해설 보기", value=False, key=f"toggle_sol_{run_id}")

    answers: dict[int, int] = st.session_state.get("user_answers", {})

    for q_idx, mcq in enumerate(draft.mcqs, start=1):
        st.markdown(
            f"#### 문제 {q_idx}. {mcq.question}  "
            f"`{mcq.topic}` · `난이도: {mcq.difficulty}`"
        )
        choice_options = [
            f"{CHOICE_SYMBOLS[i] if i < len(CHOICE_SYMBOLS) else f'({i + 1})'} {text}"
            for i, text in enumerate(mcq.choices)
        ]
        selected_label = st.radio(
            label=f"문제 {q_idx} 보기 선택",
            options=choice_options,
            index=None,
            key=f"mcq_{run_id}_{q_idx}",
            label_visibility="collapsed",
        )
        if selected_label is not None:
            answers[q_idx] = choice_options.index(selected_label) + 1

        # 채점 완료 또는 정답/해설 토글 ON 시 해설 표시
        if st.session_state.get("graded") or show_solutions:
            user_pick = answers.get(q_idx)
            correct_sym = (
                CHOICE_SYMBOLS[mcq.answer_index - 1]
                if 1 <= mcq.answer_index <= len(CHOICE_SYMBOLS)
                else f"({mcq.answer_index})"
            )
            if user_pick is not None:
                if user_pick == mcq.answer_index:
                    st.success(f"정답입니다! ({correct_sym} {mcq.answer_index}번)")
                else:
                    st.error(
                        f"오답입니다. 선택: {user_pick}번 / 정답: {correct_sym} ({mcq.answer_index}번)"
                    )
            st.markdown(
                f"> **정답:** {correct_sym} ({mcq.answer_index}번) | **출처:** `{mcq.citation.format_tag()}`  \n"
                f"> **해설:** {mcq.explanation}"
            )
        st.divider()

    st.session_state["user_answers"] = answers

    btn_col1, btn_col2 = st.columns([1, 1])
    with btn_col1:
        if st.button("자가 테스트 채점하기", type="primary", use_container_width=True):
            st.session_state["graded"] = True
            st.rerun()
    with btn_col2:
        if st.button("선택 초기화", use_container_width=True):
            st.session_state["user_answers"] = {}
            st.session_state["graded"] = False
            for q_idx, _ in enumerate(draft.mcqs, start=1):
                st.session_state.pop(f"mcq_{run_id}_{q_idx}", None)
            st.rerun()

    if st.session_state.get("graded"):
        total = len(draft.mcqs)
        correct = sum(
            1
            for q_idx, mcq in enumerate(draft.mcqs, start=1)
            if answers.get(q_idx) == mcq.answer_index
        )
        answered = sum(
            1 for q_idx, _ in enumerate(draft.mcqs, start=1) if q_idx in answers
        )
        score_pct = (correct / total * 100.0) if total else 0.0
        st.success(
            f"**채점 결과:** {correct} / {total} 문항 정답 ({score_pct:.1f}점) — 응답한 문항 수: {answered}/{total}"
        )


def _render_tab_txt_export(result: dict[str, Any]) -> None:
    """탭 3 — TXT 미리보기 & 원클릭 다운로드 + 로컬 자동 저장 경로."""
    txt_content = result.get("output_txt", "")
    output_path = result.get("output_path", "")
    download_name = Path(output_path).name if output_path else f"{result.get('run_id', 'study_guide')}.txt"

    if output_path:
        st.success(f"로컬 자동 저장 경로: `{output_path}`")

    st.download_button(
        label=".txt 파일 다운로드 (UTF-8)",
        data=txt_content.encode("utf-8"),
        file_name=download_name,
        mime="text/plain; charset=utf-8",
        type="primary",
        use_container_width=True,
    )
    st.text_area(
        "생성된 UTF-8 TXT 전문 미리보기",
        value=txt_content,
        height=520,
    )


def _format_score_cell(value: Any, *, suffix: str = "") -> str:
    """유효한 루브릭 점수는 소수점 둘째 자리 문자열로, 미평가(None/음수)는 '미평가'로 포맷한다."""
    if value is None or isinstance(value, bool):
        return "미평가"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "미평가"
    if num < 0.0:
        return "미평가"
    return f"{num:.2f}{suffix}"


def _render_tab_logs_and_quality(result: dict[str, Any]) -> None:
    """탭 4 — 실행 로그 & 품질 리포트 (자동 확인 통과 여부, Verifier 루브릭 점수/미평가, latency, 토큰/비용)."""
    stop_reason = result.get("stop_reason", "")
    stop_desc = STOP_REASON_LABELS.get(stop_reason, stop_reason or "미기록")
    eval_history = result.get("evaluation_history", [])
    step_logs = result.get("step_logs", [])

    programmatic_rounds = {
        int(log.get("round_num", 0))
        for log in step_logs
        if isinstance(log, dict)
        and log.get("step_name") == "evaluate_quality"
        and log.get("model") == "programmatic-check"
    }

    def _is_programmatic_only_entry(ev: dict[str, Any]) -> bool:
        if ev.get("evaluation_mode") == "programmatic_only":
            return True
        if ev.get("overall_score") is None:
            return True
        sc_map = ev.get("scores") or {}
        if any(
            sc_map.get(key) is None
            for key in ("faithfulness", "citation", "mcq_quality", "coverage_and_schema")
        ):
            return True
        return int(ev.get("round_num", 0)) in programmatic_rounds

    all_programmatic_only = bool(eval_history) and all(
        _is_programmatic_only_entry(ev) for ev in eval_history
    )
    best_score_text = (
        "미평가"
        if all_programmatic_only
        else _format_score_cell(result.get("best_score"), suffix=" / 10")
    )

    top_cols = st.columns(4)
    top_cols[0].metric("종료 사유 (stop_reason)", stop_reason or "-")
    top_cols[1].metric(
        "총 누적 토큰",
        f"{int(result.get('input_tokens', 0)) + int(result.get('output_tokens', 0)):,}",
    )
    top_cols[2].metric(
        "총 추정 비용 (USD)",
        f"${float(result.get('estimated_cost_usd', 0.0)):.5f}",
    )
    top_cols[3].metric("최고 루브릭 점수", best_score_text)
    st.caption(f"종료 상세: {stop_desc} | JSONL 로그: `{result.get('log_path', '-')}`")

    st.subheader("품질 검증 결과 및 피드백")
    if eval_history:
        if any(_is_programmatic_only_entry(ev) for ev in eval_history):
            st.caption(
                "로컬 초고속 모드는 AI 원문 대조를 생략하므로 자동으로 확인한 형식 항목만 통과 여부를 표시하고, "
                "원문 대조가 필요한 품질 항목은 '미평가'로 표시합니다."
            )

        auto_check_rows = []
        rubric_rows = []
        parsed_entries: list[tuple[dict[str, Any], bool, bool]] = []

        for ev in eval_history:
            is_prog_only = _is_programmatic_only_entry(ev)
            issues = list(ev.get("issues") or [])
            schema_ok = bool(ev.get("schema_valid", True))
            dist_ok = bool(ev.get("answer_distribution_ok", True))
            cit_tag_ok = (
                bool(ev["citation_tag_ok"])
                if "citation_tag_ok" in ev
                else (
                    not any("출처" in str(iss) for iss in issues)
                    and float(ev.get("citation_coverage_ratio", 1.0)) >= 1.0
                )
            )
            distractor_ok = (
                bool(ev["explanation_has_distractor_analysis"])
                if "explanation_has_distractor_analysis" in ev
                else not any("오답 선지 배제 근거" in str(iss) for iss in issues)
            )
            prog_passed = (
                bool(ev["programmatic_passed"])
                if "programmatic_passed" in ev
                else bool(
                    schema_ok and dist_ok and cit_tag_ok and distractor_ok and not issues
                )
            )
            parsed_entries.append((ev, is_prog_only, prog_passed))

            auto_check_rows.append(
                {
                    "라운드": int(ev.get("round_num", 0)),
                    "자동 검사 종합": "통과" if prog_passed else "경고",
                    "문항·보기 형식": "통과" if schema_ok else "미통과",
                    "정답 번호 분포": "통과" if dist_ok else "편향",
                    "출처 태그 표기": "통과" if cit_tag_ok else "누락",
                    "오답 해설 포함": "통과" if distractor_ok else "부족",
                }
            )

            sc = ev.get("scores") or {}
            rubric_rows.append(
                {
                    "라운드": int(ev.get("round_num", 0)),
                    "루브릭 판정": (
                        "미평가"
                        if is_prog_only or ev.get("passed") is None
                        else ("통과" if ev.get("passed") else "미통과")
                    ),
                    "종합 점수": (
                        "미평가"
                        if is_prog_only
                        else _format_score_cell(ev.get("overall_score"))
                    ),
                    "원문 충실도": (
                        "미평가"
                        if is_prog_only
                        else _format_score_cell(sc.get("faithfulness"))
                    ),
                    "출처 정확성": (
                        "미평가"
                        if is_prog_only
                        else _format_score_cell(sc.get("citation"))
                    ),
                    "객관식 품질": (
                        "미평가"
                        if is_prog_only
                        else _format_score_cell(sc.get("mcq_quality"))
                    ),
                    "단원 커버리지": (
                        "미평가"
                        if is_prog_only
                        else _format_score_cell(sc.get("coverage_and_schema"))
                    ),
                }
            )

        st.markdown("**자동 확인 항목 (코드 정합성 검사)**")
        st.table(auto_check_rows)
        st.markdown("**원문 대조 품질 항목 (독립 Verifier 루브릭)**")
        st.table(rubric_rows)

        for ev, is_prog_only, prog_passed in parsed_entries:
            if is_prog_only:
                exp_status = (
                    "자동 검사 통과 · 원문 미평가"
                    if prog_passed
                    else "자동 검사 경고 · 원문 미평가"
                )
                exp_label = f"Round {ev.get('round_num', 0)} 상세 결과 ({exp_status})"
                exp_expanded = not prog_passed
            else:
                exp_score = _format_score_cell(ev.get("overall_score"))
                exp_label = f"Round {ev.get('round_num', 0)} 상세 피드백 (점수: {exp_score})"
                exp_expanded = not bool(ev.get("passed", False))

            with st.expander(exp_label, expanded=exp_expanded):
                st.write(f"**검증 요약:** {ev.get('feedback', '-')}")
                issues = ev.get("issues", [])
                if issues:
                    st.write("**발견된 이슈:**")
                    for issue in issues:
                        st.markdown(f"- {issue}")
    else:
        st.info("Verifier 평가 이력이 없습니다.")

    st.subheader("단계별 실행 로그 (Latency · 토큰 · 비용)")
    step_logs = result.get("step_logs", [])
    if step_logs:
        log_rows = [
            {
                "단계": log.get("step_name", ""),
                "라운드": log.get("round_num", 0),
                "모델": log.get("model", "-") or "-",
                "소요 시간(초)": log.get("latency_sec", 0.0),
                "입력 토큰": log.get("input_tokens", 0),
                "출력 토큰": log.get("output_tokens", 0),
                "비용(USD)": log.get("cost_usd", 0.0),
                "상세": log.get("detail", ""),
            }
            for log in step_logs
        ]
        st.table(log_rows)
    else:
        st.info("기록된 단계 로그가 없습니다.")


def _format_history_label(item: dict[str, Any]) -> str:
    """히스토리 드롭다운에 표시할 사람이 읽기 쉬운 요약 라벨을 생성한다."""
    sources = item.get("source_names") or []
    source_str = ", ".join(sources)
    if len(source_str) > 36:
        source_str = source_str[:33] + "..."
    source_part = f" · {source_str}" if source_str else ""
    model = item.get("model") or ""
    model_part = f" · {model}" if model else ""
    return (
        f"[{item.get('display_time', '-')}] {item.get('lecture_title', '제목 없음')} — "
        f"{item.get('num_questions', 0)}문항({item.get('num_choices', 4)}지선다)"
        f"{source_part}{model_part}"
    )


def _render_history_loader() -> None:
    """로컬 환경에서 이전 생성 기록(체크포인트)을 조회·불러오기·삭제하는 UI 섹션."""
    if is_external_deployment():
        return

    cm = CheckpointManager()
    history_items = cm.list_history(limit=30)
    header_label = (
        f"이전 생성 기록 불러오기 ({len(history_items)}건)"
        if history_items
        else "이전 생성 기록 불러오기"
    )

    with st.expander(header_label, expanded=False):
        if not history_items:
            st.caption("아직 저장된 생성 기록이 없습니다. 요점정리 및 예상문제를 생성하면 자동으로 기록됩니다.")
            return

        by_id = {item["run_id"]: item for item in history_items}
        run_ids = list(by_id.keys())
        if st.session_state.get("history_selected_run_id") not in by_id:
            st.session_state["history_selected_run_id"] = run_ids[0]

        selected_run_id = st.selectbox(
            "저장된 생성 기록 선택",
            options=run_ids,
            format_func=lambda rid: _format_history_label(by_id[rid]),
            key="history_selected_run_id",
        )

        col_load, col_del, col_clear = st.columns([3, 1, 1])
        with col_load:
            if st.button(
                "선택한 기록 불러오기",
                key="btn_load_history",
                use_container_width=True,
            ):
                try:
                    loaded_state = cm.load_history_result(selected_run_id)
                    mcqs = (loaded_state.get("draft") or {}).get("mcqs") or []
                    for q_idx in range(1, len(mcqs) + 1):
                        st.session_state.pop(f"mcq_{selected_run_id}_{q_idx}", None)
                    st.session_state["last_result"] = loaded_state
                    st.session_state["user_answers"] = {}
                    st.session_state["graded"] = False
                    meta = by_id[selected_run_id]
                    st.session_state["loaded_from_history_notice"] = (
                        f"저장된 기록을 불러왔습니다: **{meta['lecture_title']}** "
                        f"(`{meta['display_time']}` · {meta['num_questions']}문항)"
                    )
                except Exception as exc:
                    st.error(f"기록 불러오기 실패: {redact_sensitive_text(str(exc))}")

        with col_del:
            if st.button(
                "선택 기록 삭제",
                key="btn_delete_history",
                use_container_width=True,
            ):
                cm.delete_history(selected_run_id)
                cur_res = st.session_state.get("last_result")
                if isinstance(cur_res, dict) and cur_res.get("run_id") == selected_run_id:
                    st.session_state["last_result"] = None
                    st.session_state.pop("loaded_from_history_notice", None)
                st.session_state.pop("history_selected_run_id", None)
                st.rerun()

        with col_clear:
            if st.button(
                "전체 초기화",
                key="btn_clear_all_history",
                use_container_width=True,
            ):
                cm.clear_all_history()
                st.session_state["last_result"] = None
                st.session_state.pop("loaded_from_history_notice", None)
                st.session_state.pop("history_selected_run_id", None)
                st.rerun()


def main() -> None:
    """Streamlit 앱 메인 엔트리포인트."""
    st.set_page_config(
        page_title="강의 자료 요약정리 & 객관식 예상문제 생성기",
        page_icon="📚",
        layout="wide",
    )
    _init_session_state()

    config, effective_api_key, local_mode = _render_sidebar()

    st.title("강의 자료 요약정리 & 객관식 예상문제 생성기")
    st.caption(
        "LangGraph 결정론적 Workflow · Long Context / Hybrid RAG(KURE-v1 + BM25 + RRF) 자동 분기 · "
        "Multi-Provider LLM (로컬 Ollama/LM Studio · Gemini · OpenAI · Claude · OpenAI 호환) · "
        "Bounded Evaluator-Optimizer"
    )

    if local_mode:
        speed_tag = (
            "초고속 (1회 생성)"
            if config.fast_local_mode and config.max_rounds == 0
            else ("균형 (검증 1회)" if config.fast_local_mode else f"정밀 (최대 {config.max_rounds}회 검증)")
        )
        st.info(
            f"**로컬 AI 모델 모드** 활성 중 — 서버: `{config.base_url}` · "
            f"모델: `{config.standard_model}` · 속도: **{speed_tag}** (API 키 없이 오프라인 실행)"
        )

    # 입력 영역
    with st.container(border=True):
        lecture_title = st.text_input(
            "강의명 (필수)",
            value="",
            placeholder="예: 데이터베이스 시스템 1~6주차",
        ).strip()
        uploaded_files = st.file_uploader(
            "강의 자료 업로드 (.pdf, .txt, .md, 이미지 다중 업로드 지원)",
            type=["pdf", "txt", "md", "png", "jpg", "jpeg", "webp"],
            accept_multiple_files=True,
            help=(
                f"파일당 최대 {MAX_UPLOAD_FILE_SIZE_MB}MB, 총 {MAX_TOTAL_UPLOAD_SIZE_MB}MB까지 지원합니다. "
                "스캔/이미지 슬라이드가 포함된 PDF 및 이미지 파일(.png, .jpg, .webp)도 자동으로 OCR 텍스트 추출을 수행합니다."
            ),
        )

        use_sample_in_mock = False
        if config.mock_mode and not uploaded_files:
            use_sample_in_mock = st.checkbox(
                "Mock 테스트용 내장 샘플 강의 자료(운영체제 1~3장)로 바로 실행하기",
                value=True,
            )

        run_clicked = st.button(
            "요점정리 및 예상문제 생성",
            type="primary",
            use_container_width=True,
        )

    # 신규 실행
    if run_clicked:
        compat_url_error: str | None = None
        is_local_compat = False
        if not config.mock_mode and config.provider == "openai_compatible":
            try:
                _, is_local_compat = validate_compatible_base_url(config.base_url)
            except Exception as exc:
                compat_url_error = str(exc)

        if not lecture_title:
            st.warning("강의명을 입력해야 요점정리 및 예상문제를 생성할 수 있습니다.")
        elif compat_url_error:
            st.error(compat_url_error)
        elif local_mode and not is_local_compat:
            st.error(
                "로컬 AI 모델 모드에서는 `localhost` / `127.0.0.1` 주소만 사용할 수 있습니다. "
                "외부 서버를 사용하려면 `실제 AI API 모드`를 선택해 주세요."
            )
        elif not config.mock_mode and not effective_api_key and not is_local_compat:
            env_name = PROVIDER_ENV_KEYS[config.provider]
            st.error(
                f"실제 AI API 모드({PROVIDER_LABELS[config.provider]})에서는 `.env`의 `{env_name}` "
                f"또는 좌측 사이드바 API 키 입력이 필요합니다. API 키 없이 사용하려면 `로컬 AI 모델 모드` "
                f"또는 `Mock 테스트 모드`를 선택하세요."
            )
        elif not uploaded_files and not use_sample_in_mock:
            st.warning("최소 1개 이상의 강의 자료 파일(.pdf, .txt, .md, 이미지)을 업로드하세요.")
        else:
            run_id = f"run_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
            saved_paths: list[Path] = []
            try:
                if uploaded_files:
                    max_total_bytes = MAX_TOTAL_UPLOAD_SIZE_MB * 1024 * 1024
                    total_bytes = sum(len(up_file.getvalue()) for up_file in uploaded_files)
                    if total_bytes > max_total_bytes:
                        raise ValueError(
                            f"전체 업로드 용량({total_bytes / (1024 * 1024):.2f}MB)이 "
                            f"허용 상한({MAX_TOTAL_UPLOAD_SIZE_MB}MB)을 초과했습니다."
                        )
                    for up_file in uploaded_files:
                        saved_paths.append(
                            save_uploaded_input(run_id, up_file.name, up_file.getvalue())
                        )
                else:
                    saved_paths.append(
                        save_uploaded_input(
                            run_id,
                            "sample_os_lecture.md",
                            SAMPLE_LECTURE_MD.encode("utf-8"),
                        )
                    )

                if local_mode or (not config.mock_mode and config.provider == "openai_compatible"):
                    _ensure_ollama_for_url(config.base_url)
                    _ensure_local_models_installed(config)

                result = _execute_workflow_with_live_ui(
                    config=config,
                    api_key=effective_api_key,
                    lecture_title=lecture_title,
                    input_paths=saved_paths,
                    run_id=run_id,
                )
                st.session_state["last_result"] = result
                st.session_state["user_answers"] = {}
                st.session_state["graded"] = False
                st.session_state.pop("loaded_from_history_notice", None)
            except Exception as exc:
                safe_err = redact_sensitive_text(str(exc), [effective_api_key])
                if local_mode:
                    st.error(
                        f"로컬 AI 실행 중 오류가 발생했습니다: {safe_err}\n\n"
                        "로컬 서버(Ollama / LM Studio)가 실행 중인지와 선택한 모델이 설치되어 있는지 확인해 주세요."
                    )
                else:
                    st.error(f"워크플로우 실행 중 오류가 발생했습니다: {safe_err}")

    # 이전 생성 기록(히스토리) 조회·불러오기
    _render_history_loader()

    # 결과 4개 탭 출력
    result = st.session_state.get("last_result")
    if result and result.get("draft"):
        history_notice = st.session_state.get("loaded_from_history_notice")
        if history_notice:
            st.success(history_notice)
        else:
            cur_title = result.get("lecture_title", "전공 강의 요약")
            cur_sources = ", ".join(result.get("source_names") or [])
            src_info = f" · 원본: `{cur_sources}`" if cur_sources else ""
            st.caption(f"현재 표시 중인 결과: **{cur_title}**{src_info}")
        for warn in result.get("preprocess_warnings", []):
            st.warning(f"문서 전처리 안내: {warn}")
        draft = StudyGuideDraft.model_validate(result["draft"])
        tab1, tab2, tab3, tab4 = st.tabs(
            [
                "요점정리",
                "객관식 예상문제 (자가 테스트)",
                "TXT 미리보기 & 다운로드",
                "실행 로그 & 품질 리포트",
            ]
        )
        with tab1:
            _render_tab_summary(draft)
        with tab2:
            _render_tab_mcqs(draft, run_id=result.get("run_id", "current"))
        with tab3:
            _render_tab_txt_export(result)
        with tab4:
            _render_tab_logs_and_quality(result)


if __name__ == "__main__":
    main()
