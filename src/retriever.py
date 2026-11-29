"""Long Context vs Hybrid RAG 자동 분기, 구조/문장 경계 Chunking, Dense(KURE-v1/bge-m3)+Sparse(BM25)+RRF 검색기."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from typing import Literal

import numpy as np

from src.config import PipelineConfig
from src.preprocess import estimate_tokens, extract_keywords
from src.schemas import DocumentPage, TextChunk

ContextStrategy = Literal["long_context", "hybrid_rag"]

_EMBEDDER_CACHE: dict[str, object] = {}


def decide_context_strategy(
    pages: list[DocumentPage], config: PipelineConfig
) -> tuple[ContextStrategy, int]:
    """입력 문서 총 토큰 수에 따라 Long Context vs Hybrid RAG 전략을 자동 분기한다."""
    total_tokens = sum(page.token_count for page in pages)
    if total_tokens <= config.long_context_token_threshold:
        return "long_context", total_tokens
    return "hybrid_rag", total_tokens


def build_chunks(
    pages: list[DocumentPage],
    chunk_size_tokens: int = 450,
    overlap_ratio: float = 0.15,
) -> list[TextChunk]:
    """구조(페이지/섹션) 및 문장 경계를 존중하며 10~20% overlap으로 청크를 생성한다."""
    overlap_ratio = min(max(overlap_ratio, 0.10), 0.20)
    overlap_tokens = max(20, int(chunk_size_tokens * overlap_ratio))

    chunks: list[TextChunk] = []
    chunk_counter = 0

    for page in pages:
        sentences = page.sentences or [page.clean_text]
        current_sents: list[str] = []
        current_tokens = 0

        for sent in sentences:
            sent_tokens = estimate_tokens(sent)
            if current_sents and (current_tokens + sent_tokens > chunk_size_tokens):
                chunk_counter += 1
                chunk_text = " ".join(current_sents).strip()
                chunks.append(
                    TextChunk(
                        chunk_id=f"chunk_{chunk_counter:04d}",
                        source=page.source,
                        page=page.page,
                        section=page.section,
                        text=chunk_text,
                        token_count=estimate_tokens(chunk_text),
                        keywords=extract_keywords(chunk_text, max_keywords=25),
                    )
                )

                # 뒤쪽 문장들을 overlap_tokens 범위만큼 유지하여 문맥 연속성 확보
                overlap_sents: list[str] = []
                acc_tokens = 0
                for prev_sent in reversed(current_sents):
                    prev_tok = estimate_tokens(prev_sent)
                    if acc_tokens + prev_tok > overlap_tokens and overlap_sents:
                        break
                    overlap_sents.insert(0, prev_sent)
                    acc_tokens += prev_tok

                current_sents = overlap_sents
                current_tokens = acc_tokens

            current_sents.append(sent)
            current_tokens += sent_tokens

        if current_sents:
            chunk_counter += 1
            chunk_text = " ".join(current_sents).strip()
            chunks.append(
                TextChunk(
                    chunk_id=f"chunk_{chunk_counter:04d}",
                    source=page.source,
                    page=page.page,
                    section=page.section,
                    text=chunk_text,
                    token_count=estimate_tokens(chunk_text),
                    keywords=extract_keywords(chunk_text, max_keywords=25),
                )
            )

    return chunks


class _HashedDenseFallbackEmbedder:
    """오프라인/Mock 환경에서도 NumPy 코사인 유사도 기반 Dense 검색을 수행하는 결정론적 임베더."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def encode(self, texts: list[str], normalize_embeddings: bool = True) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = extract_keywords(text, max_keywords=80)
            if not tokens:
                tokens = text.split()
            for token in tokens:
                digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
                bucket = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                matrix[row_idx, bucket] += sign
            # 문자 2-gram 특성 보조 반영
            compact = text.replace(" ", "")
            for i in range(max(0, len(compact) - 1)):
                ngram = compact[i : i + 2]
                digest = hashlib.blake2b(ngram.encode("utf-8"), digest_size=4).digest()
                bucket = int.from_bytes(digest, "little") % self.dim
                matrix[row_idx, bucket] += 0.25

        if normalize_embeddings:
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            norms = np.where(norms == 0.0, 1.0, norms)
            matrix = matrix / norms
        return matrix


def _load_dense_embedder(model_name: str, use_light_fallback: bool = False):
    """sentence-transformers(KURE-v1 / bge-m3)를 로드하며, Mock/오프라인 시 로컬 NumPy 폴백을 반환한다."""
    if use_light_fallback:
        return _HashedDenseFallbackEmbedder()

    if model_name in _EMBEDDER_CACHE:
        return _EMBEDDER_CACHE[model_name]

    try:
        from sentence_transformers import SentenceTransformer  # type: ignore

        embedder = SentenceTransformer(model_name)
        _EMBEDDER_CACHE[model_name] = embedder
        return embedder
    except Exception:
        fallback = _HashedDenseFallbackEmbedder()
        _EMBEDDER_CACHE[model_name] = fallback
        return fallback


class _SimpleBM25:
    """rank_bm25 미설치 시에도 동일 인터페이스로 동작하는 로컬 BM25 구현."""

    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.corpus = corpus
        self.k1 = k1
        self.b = b
        self.doc_count = len(corpus)
        self.avgdl = (
            sum(len(doc) for doc in corpus) / self.doc_count if self.doc_count else 1.0
        )
        self.df: dict[str, int] = defaultdict(int)
        for doc in corpus:
            for token in set(doc):
                self.df[token] += 1

    def get_scores(self, query_tokens: list[str]) -> np.ndarray:
        scores = np.zeros(self.doc_count, dtype=np.float32)
        for idx, doc in enumerate(self.corpus):
            if not doc:
                continue
            tf_map: dict[str, int] = defaultdict(int)
            for token in doc:
                tf_map[token] += 1
            dl = len(doc)
            score = 0.0
            for q in query_tokens:
                tf = tf_map.get(q, 0)
                if tf == 0:
                    continue
                df = self.df.get(q, 0)
                idf = math.log((self.doc_count - df + 0.5) / (df + 0.5) + 1.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                score += idf * ((tf * (self.k1 + 1.0)) / denom)
            scores[idx] = score
        return scores


def reciprocal_rank_fusion(
    dense_ranking: list[int], sparse_ranking: list[int], k: int = 60
) -> list[tuple[int, float]]:
    """Dense 순위와 Sparse 순위를 RRF(k=60)로 결합해 (doc_idx, rrf_score) 내림차순 리스트를 반환한다."""
    scores: dict[int, float] = defaultdict(float)
    for rank, doc_idx in enumerate(dense_ranking, start=1):
        scores[doc_idx] += 1.0 / (k + rank)
    for rank, doc_idx in enumerate(sparse_ranking, start=1):
        scores[doc_idx] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


class LocalHybridRetriever:
    """외부 벡터 DB 없이 로컬 NumPy 코사인 유사도 + BM25 + RRF(k=60)로 동작하는 Hybrid Retriever."""

    def __init__(
        self,
        chunks: list[TextChunk],
        embedding_model_name: str = "nlpai-lab/KURE-v1",
        rrf_k: int = 60,
        use_light_fallback: bool = False,
    ) -> None:
        self.chunks = chunks
        self.rrf_k = rrf_k
        self.embedder = _load_dense_embedder(
            embedding_model_name, use_light_fallback=use_light_fallback
        )

        # Dense 인덱스 구축 (인메모리 NumPy 정규화 행렬)
        texts = [chunk.text for chunk in chunks]
        if texts:
            raw_vecs = self.embedder.encode(texts, normalize_embeddings=True)
            self.dense_matrix = np.asarray(raw_vecs, dtype=np.float32)
            norms = np.linalg.norm(self.dense_matrix, axis=1, keepdims=True)
            norms = np.where(norms == 0.0, 1.0, norms)
            self.dense_matrix = self.dense_matrix / norms
        else:
            self.dense_matrix = np.zeros((0, 1), dtype=np.float32)

        # Sparse 인덱스 구축 (BM25Okapi + Kiwi 명사/전문용어 토큰)
        tokenized_corpus = [
            chunk.keywords or chunk.text.split() for chunk in chunks
        ]
        try:
            from rank_bm25 import BM25Okapi  # type: ignore

            self.bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None
        except Exception:
            self.bm25 = _SimpleBM25(tokenized_corpus) if tokenized_corpus else None

    def retrieve(self, query: str, top_k: int = 5) -> list[TextChunk]:
        """단일 질의에 대해 Dense + BM25 + RRF(k=60) 상위 top_k 청크를 반환한다."""
        if not self.chunks:
            return []

        # 1) Dense 검색: NumPy 코사인 유사도 (정규화 벡터 내적)
        q_vec = np.asarray(
            self.embedder.encode([query], normalize_embeddings=True), dtype=np.float32
        )
        q_norm = np.linalg.norm(q_vec, axis=1, keepdims=True)
        q_norm = np.where(q_norm == 0.0, 1.0, q_norm)
        q_vec = (q_vec / q_norm)[0]
        dense_scores = self.dense_matrix @ q_vec
        dense_ranking = [int(i) for i in np.argsort(-dense_scores)]

        # 2) Sparse 검색: BM25
        query_tokens = extract_keywords(query, max_keywords=30) or query.split()
        if self.bm25 is not None:
            sparse_scores = np.asarray(self.bm25.get_scores(query_tokens), dtype=np.float32)
            sparse_ranking = [int(i) for i in np.argsort(-sparse_scores)]
        else:
            sparse_ranking = dense_ranking

        # 3) RRF 결합
        fused = reciprocal_rank_fusion(dense_ranking, sparse_ranking, k=self.rrf_k)
        selected_indices = [doc_idx for doc_idx, _ in fused[:top_k]]
        return [self.chunks[idx] for idx in selected_indices]


def format_pages_as_context(pages: list[DocumentPage]) -> str:
    """Long Context 모드: 전체 페이지를 출처 태그([파일명, p.XX])와 함께 구조화한다."""
    blocks: list[str] = []
    for page in pages:
        header = f"### [{page.source}, p.{page.page}] 단원: {page.section}"
        blocks.append(f"{header}\n{page.clean_text}")
    return "\n\n---\n\n".join(blocks)


def select_section_evidence_with_hybrid_rag(
    pages: list[DocumentPage],
    config: PipelineConfig,
) -> tuple[list[TextChunk], dict[str, list[TextChunk]], str]:
    """Hybrid RAG 모드: 청킹 후 단원별 핵심 근거 청크를 RRF로 선별해 컨텍스트를 구성한다."""
    chunks = build_chunks(
        pages,
        chunk_size_tokens=config.chunk_size_tokens,
        overlap_ratio=config.chunk_overlap_ratio,
    )
    retriever = LocalHybridRetriever(
        chunks=chunks,
        embedding_model_name=config.embedding_model_name,
        rrf_k=config.rrf_k,
        use_light_fallback=config.mock_mode,
    )

    # 단원(section)별 대표 키워드 질의 구성
    section_keywords: dict[str, list[str]] = defaultdict(list)
    for page in pages:
        section_keywords[page.section].extend(page.keywords[:12])

    section_evidence: dict[str, list[TextChunk]] = {}
    selected_unique_chunks: dict[str, TextChunk] = {}

    for section_title, kw_list in section_keywords.items():
        unique_kws = list(dict.fromkeys(kw_list))[:15]
        query = f"{section_title} 핵심 개념 정의 원리 시험 {' '.join(unique_kws)}"
        top_chunks = retriever.retrieve(query, top_k=config.rag_top_k_per_section)
        section_evidence[section_title] = top_chunks
        for ch in top_chunks:
            selected_unique_chunks[ch.chunk_id] = ch

    # 선별된 근거 청크들을 원본 순서대로 정렬해 통합 컨텍스트 텍스트 생성
    ordered_chunks = sorted(
        selected_unique_chunks.values(),
        key=lambda c: (c.source, c.page, c.chunk_id),
    )
    blocks = [
        f"### [{ch.source}, p.{ch.page}] 단원: {ch.section} ({ch.chunk_id})\n{ch.text}"
        for ch in ordered_chunks
    ]
    return chunks, section_evidence, "\n\n---\n\n".join(blocks)
