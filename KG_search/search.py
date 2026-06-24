"""
KG 하이브리드 검색 + LLM 답변 생성

검색 경로 (--mode 로 선택):
  triple (기본)   : query → (H, R, T) 트리플 변환 → KG Cypher → 결과 없으면 Hybrid fallback
  answer          : LLM 답변 샘플링 → 경로 귀납(Path Induction) → KG Cypher → 결과 없으면 Hybrid fallback
  hybrid          : 6-way RRF 하이브리드 검색만 사용

6-way RRF 시그널:
  1. sem_para   : Faiss, title + first_paragraph
  2. sem_title  : Faiss, title only
  3. sem_sent   : Faiss, first_sentence
  4. bm25       : Pyserini Lucene (title/sent/para 3-way 합산, Korean analyzer)
  5. str_query  : 쿼리 전체에 대한 string match (exact > prefix > substring)
  6. str_ner    : 쿼리에서 NER로 추출한 엔티티들의 string match

LLM: top-5 노드 정보를 컨텍스트로 gpt-oss-120b에 넣어 답변 생성

Usage:
  python search.py "검색어"
  python search.py "검색어" --mode answer
  python search.py "검색어" --mode hybrid
  python search.py "검색어" --top 20 --no-llm
  python search.py --interactive
"""

import argparse
import bisect
import os
import pickle
import textwrap
from openai import OpenAI
from neo4j import GraphDatabase

from triple_parser import TripleParser, execute_triple          # noqa: E402
from answer_path_search import search_core as answer_path_core  # noqa: E402

JAVA_HOME = "/home/nlplab15/.sdkman/candidates/java/current"
os.environ.setdefault("JAVA_HOME", JAVA_HOME)
os.environ["PATH"] = f"{JAVA_HOME}/bin:{os.environ['PATH']}"

# ── 경로 ──────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KG_OUT   = os.path.join(BASE_DIR, "KG", "out")

FAISS_PARA_PATH  = os.path.join(KG_OUT, "index.faiss")
FAISS_TITLE_PATH = os.path.join(KG_OUT, "index_title.faiss")
FAISS_SENT_PATH  = os.path.join(KG_OUT, "index_sent.faiss")
META_PATH        = os.path.join(KG_OUT, "index_meta.pkl")

IDX_TITLE = os.path.join(BASE_DIR, "indexes", "lucene-title")
IDX_SENT  = os.path.join(BASE_DIR, "indexes", "lucene-sent")
IDX_PARA  = os.path.join(BASE_DIR, "indexes", "lucene-para")

EMB_MODEL = "kakaocorp/kanana-nano-2.1b-embedding"
NER_MODEL = "Leo97/KoELECTRA-small-v3-modu-ner"
LLM_MODEL = "openai/gpt-oss-120b"
LLM_URL   = "http://localhost:8002/v1"
LLM_API_KEY = "token"  # vLLM은 임의 키 허용

MAX_LEN   = 512
BOLT_URL  = "bolt://localhost:7687"
AUTH      = ("", "")
NPROBE    = 32
RRF_K     = 60


# ── 리소스 로드 ───────────────────────────────────────────────────────────────
def load_resources(mode: str = "triple"):
    """
    mode에 따라 필요한 리소스만 로드.
      answer  — LLM + Memgraph만 필요 (Faiss/NER/BM25 skip)
      triple  — LLM + Triple Parser + Faiss/NER/BM25
      hybrid  — Faiss + NER + BM25 (LLM 선택)
    """
    need_heavy = (mode != "answer")

    # ── LLM 클라이언트 ──────────────────────────────────────────────────────
    llm = OpenAI(base_url=LLM_URL, api_key=LLM_API_KEY)
    print(f"LLM endpoint: {LLM_URL}  model: {LLM_MODEL}")

    if not need_heavy:
        print("  (answer 모드: Faiss/NER/BM25 로딩 생략)\n")
        # 빈 더미 값 반환 — hybrid fallback 시 None 체크로 처리
        return (None, None, ([], set(), {}), None, None, None,
                {"titles": []}, llm, None)

    # ── 무거운 import (heavy 모드에서만) ─────────────────────────────────────
    import numpy as np        # noqa: F401 — used in encode()
    import faiss
    import torch
    from transformers import AutoTokenizer, AutoModel, pipeline
    from pyserini.search.lucene import LuceneSearcher

    # PyTorch가 지원하지 않는 GPU 아키텍처(예: Blackwell sm_120)는 CPU로 fallback
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        sm = major * 10 + minor
        # PyTorch 2.6는 sm_90까지, 2.7+는 sm_120까지 지원
        supported_sms = {int(s.split("_")[1]) for s in torch.cuda.get_arch_list()
                         if s.startswith("sm_")}
        if sm in supported_sms:
            DEVICE = "cuda"
        else:
            DEVICE = "cpu"
            print(f"  (GPU sm_{sm} 미지원 — CPU 사용, PyTorch {torch.__version__})")
    else:
        DEVICE = "cpu"

    # Faiss
    print("Loading Faiss indexes ...", end=" ", flush=True)
    f_para  = faiss.read_index(FAISS_PARA_PATH);  f_para.nprobe  = NPROBE
    f_title = faiss.read_index(FAISS_TITLE_PATH); f_title.nprobe = NPROBE
    f_sent  = faiss.read_index(FAISS_SENT_PATH);  f_sent.nprobe  = NPROBE
    with open(META_PATH, "rb") as f:
        meta = pickle.load(f)
    titles    = meta["titles"]
    title2idx = {t: i for i, t in enumerate(titles)}
    print(f"OK  ({f_para.ntotal:,} vectors × 3)")

    # String match
    sorted_titles = sorted(titles)
    title_set     = set(titles)
    print(f"String match index: {len(sorted_titles):,} titles")

    # Pyserini BM25
    print("Loading Lucene BM25 searchers ...", end=" ", flush=True)
    s_title = LuceneSearcher(IDX_TITLE); s_title.set_language("ko")
    s_sent  = LuceneSearcher(IDX_SENT);  s_sent.set_language("ko")
    s_para  = LuceneSearcher(IDX_PARA);  s_para.set_language("ko")
    print("OK")

    # NER
    print(f"Loading NER model: {NER_MODEL} ...", end=" ", flush=True)
    ner = pipeline(
        "token-classification",
        model=NER_MODEL,
        aggregation_strategy="simple",
        device=0 if DEVICE == "cuda" else -1,
    )
    print("OK")

    # 임베딩 모델
    print(f"Loading embedding model: {EMB_MODEL} ...", end=" ", flush=True)
    tok   = AutoTokenizer.from_pretrained(EMB_MODEL, trust_remote_code=True)
    model = AutoModel.from_pretrained(EMB_MODEL, trust_remote_code=True,
                                      torch_dtype=torch.float16)
    model.eval().to(DEVICE)
    print("OK")

    # Triple Parser
    triple_parser = None
    if mode == "triple":
        print("Building TripleParser ...", end=" ", flush=True)
        triple_parser = TripleParser(
            sorted_titles=sorted_titles,
            title_set=title_set,
            title2idx=title2idx,
            titles=titles,
            bm25_searchers=(s_title, s_sent, s_para),
            ner=ner,
            llm=llm,
            llm_model=LLM_MODEL,
        )
        print("OK")

    print()
    return (
        (f_para, f_title, f_sent),
        (s_title, s_sent, s_para),
        (sorted_titles, title_set, title2idx),
        ner, tok, model, meta, llm, triple_parser,
    )


# ── 임베딩 ────────────────────────────────────────────────────────────────────
def encode(text: str, tok, model):
    import torch
    device = next(model.parameters()).device
    enc = tok([text], padding=True, truncation=True,
               max_length=MAX_LEN, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model(**enc)
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        emb = out.pooler_output
    else:
        mask = enc["attention_mask"].unsqueeze(-1).float()
        emb = (out.last_hidden_state * mask).sum(1) / mask.sum(1)
    return torch.nn.functional.normalize(emb.float(), dim=-1).cpu().numpy()


# ── String match ──────────────────────────────────────────────────────────────
def string_match_ranks(query: str, sorted_titles, title_set, title2idx, k_cand: int):
    """
    exact → prefix → substring 순으로 후보 수집, rank 부여.
    반환: rank_map {idx: rank}, score_map {idx: float}
    """
    hits = []  # (rank_priority, title_len, title)

    # exact
    if query in title_set:
        hits.append((0, len(query), query))

    # prefix (bisect로 O(log n + k))
    lo = bisect.bisect_left(sorted_titles, query)
    hi = bisect.bisect_right(sorted_titles, query + "￿")
    for t in sorted_titles[lo:hi]:
        if t != query:  # exact는 이미 추가
            hits.append((1, len(t), t))

    # substring (prefix에서 못 잡은 것만)
    prefix_set = {t for _, _, t in hits}
    sub_hits = []
    for t in sorted_titles:
        if query in t and t not in prefix_set:
            sub_hits.append((2, len(t), t))
    # substring은 너무 많을 수 있으니 길이순 상위만
    sub_hits.sort(key=lambda x: x[1])
    hits.extend(sub_hits[:k_cand])

    # rank, score 매핑
    rank_map:  dict[int, int]   = {}
    score_map: dict[int, float] = {}
    for rank, (priority, _, title) in enumerate(hits[:k_cand]):
        idx = title2idx.get(title)
        if idx is None:
            continue
        score = 1.0 if priority == 0 else (0.8 if priority == 1 else 0.6)
        rank_map[idx]  = rank
        score_map[idx] = score

    return rank_map, score_map


# ── NER ───────────────────────────────────────────────────────────────────────
def extract_entities(query: str, ner) -> list[tuple[str, str]]:
    """(entity_text, entity_type) 리스트 반환."""
    try:
        results = ner(query)
        return [(r["word"].strip(), r["entity_group"]) for r in results if r["score"] > 0.7]
    except Exception:
        return []


# ── 하이브리드 검색 (6-way RRF) ───────────────────────────────────────────────
def hybrid_search(
    query: str, top_k: int,
    faiss_idxs, bm25_searchers, str_data,
    ner, tok, model, title2idx,
):
    f_para, f_title, f_sent    = faiss_idxs
    s_title, s_sent, s_para    = bm25_searchers
    sorted_titles, title_set, _ = str_data
    k_cand = top_k * 5

    # ── Faiss semantic
    q_emb = encode(query, tok, model)

    def faiss_ranks(index):
        D, I = index.search(q_emb, k_cand)
        return ({int(i): r for r, i in enumerate(I[0])},
                {int(i): float(s) for i, s in zip(I[0], D[0])})

    para_ranks,  para_scores  = faiss_ranks(f_para)
    title_ranks, title_scores = faiss_ranks(f_title)
    sent_ranks,  sent_scores  = faiss_ranks(f_sent)

    # ── Pyserini BM25 (3-way 합산, best rank 사용)
    bm25_score: dict[int, float] = {}
    bm25_rank:  dict[int, int]   = {}
    for searcher in (s_title, s_sent, s_para):
        for rank, hit in enumerate(searcher.search(query, k=k_cand)):
            idx = title2idx.get(hit.docid)
            if idx is None:
                continue
            bm25_score[idx] = bm25_score.get(idx, 0.0) + hit.score
            bm25_rank[idx]  = min(bm25_rank.get(idx, k_cand), rank)

    # ── String match on full query
    str_q_ranks, str_q_scores = string_match_ranks(
        query, sorted_titles, title_set, title2idx, k_cand)

    # ── NER → entity string match
    entities = extract_entities(query, ner)
    str_ner_ranks: dict[int, int] = {}
    for ent_text, _ in entities:
        e_ranks, _ = string_match_ranks(
            ent_text, sorted_titles, title_set, title2idx, k_cand)
        for idx, rank in e_ranks.items():
            str_ner_ranks[idx] = min(str_ner_ranks.get(idx, k_cand), rank)

    # ── RRF 결합
    candidates = (set(para_ranks) | set(title_ranks) | set(sent_ranks) |
                  set(bm25_rank) | set(str_q_ranks) | set(str_ner_ranks))

    def rrf(rank_map, idx):
        return 1.0 / (RRF_K + rank_map.get(idx, k_cand) + 1)

    results = []
    for idx in candidates:
        score = (rrf(para_ranks,   idx) +
                 rrf(title_ranks,  idx) +
                 rrf(sent_ranks,   idx) +
                 rrf(bm25_rank,    idx) +
                 rrf(str_q_ranks,  idx) +
                 rrf(str_ner_ranks, idx))
        results.append((
            score,
            para_scores.get(idx, 0.0),
            title_scores.get(idx, 0.0),
            sent_scores.get(idx, 0.0),
            bm25_score.get(idx, 0.0),
            str_q_scores.get(idx, 0.0),
            idx,
        ))

    results.sort(reverse=True)
    return results[:top_k], entities


# ── LLM 컨텍스트 포매팅 + 답변 생성 ─────────────────────────────────────────
def format_node_context(rank: int, title: str, detail: dict) -> str:
    labels    = detail.get("labels", [])
    props     = detail.get("props", {})
    out_r     = detail.get("out_rels", [])
    in_r      = detail.get("in_rels", [])
    label_str = ", ".join(labels) if labels else "Entity"

    lines = [f"[{rank}] {title} ({label_str})"]

    para = props.get("first_paragraph", "")
    if para:
        lines.append(f"설명: {para[:300]}")

    if out_r:
        grouped: dict[str, list[str]] = {}
        for row in out_r:
            grouped.setdefault(row["rel"], []).append(row["target"])
        rel_lines = []
        for rel, targets in grouped.items():
            rel_lines.append(f"  {rel}: {', '.join(targets[:5])}")
        lines.append("관계:\n" + "\n".join(rel_lines))

    if in_r:
        grouped2: dict[str, list[str]] = {}
        for row in in_r:
            grouped2.setdefault(row["rel"], []).append(row["source"])
        rel_lines = []
        for rel, srcs in grouped2.items():
            rel_lines.append(f"  {rel}: {', '.join(srcs[:5])}")
        lines.append("역관계:\n" + "\n".join(rel_lines))

    return "\n".join(lines)


def generate_answer(query: str, contexts: list[str], llm: OpenAI) -> str:
    context_block = "\n\n".join(contexts)
    messages = [
        {
            "role": "system",
            "content": (
                "당신은 한국어 지식그래프(Wikipedia KG) 기반 QA 시스템입니다.\n"
                "아래 검색된 노드 정보를 바탕으로 사용자의 질문에 정확하고 간결하게 답변하세요.\n"
                "정보가 불충분하면 솔직하게 말하고, 알 수 있는 범위 내에서 최선을 다해 답변하세요."
            ),
        },
        {
            "role": "user",
            "content": f"질문: {query}\n\n--- 검색된 노드 정보 ---\n{context_block}",
        },
    ]
    try:
        resp = llm.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            max_tokens=1024,
            temperature=0.2,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"[LLM 오류] {e}"


# ── Memgraph 노드 상세 조회 ───────────────────────────────────────────────────
def fetch_node_details(driver, title: str) -> dict:
    with driver.session() as s:
        r = s.run(
            "MATCH (n:WikiPage {title: $t}) RETURN properties(n) AS props, labels(n) AS lbl",
            t=title,
        ).single()
        if r is None:
            return {}
        props  = dict(r["props"])
        labels = [l for l in r["lbl"] if l != "WikiPage"]
        out_rels = s.run("""
            MATCH (n:WikiPage {title: $t})-[r]->(m)
            RETURN type(r) AS rel, m.title AS target
            ORDER BY type(r) LIMIT 30
        """, t=title).data()
        in_rels = s.run("""
            MATCH (n:WikiPage {title: $t})<-[r]-(m)
            RETURN type(r) AS rel, m.title AS source
            ORDER BY type(r) LIMIT 20
        """, t=title).data()
    return {"labels": labels, "props": props, "out_rels": out_rels, "in_rels": in_rels}


# ── 출력 ──────────────────────────────────────────────────────────────────────
def print_result(rank, rrf, s_para, s_title, s_sent, s_bm25, s_str, title, detail):
    labels    = detail.get("labels", [])
    props     = detail.get("props", {})
    out_r     = detail.get("out_rels", [])
    in_r      = detail.get("in_rels", [])
    label_str = ", ".join(labels) if labels else "Entity"

    print(f"\n{'─'*72}")
    print(f"[{rank}] {title}  ({label_str})")
    print(f"     RRF={rrf:.5f}  para={s_para:.3f}  title={s_title:.3f}  "
          f"sent={s_sent:.3f}  bm25={s_bm25:.2f}  str={s_str:.1f}")
    print(f"{'─'*72}")

    para = props.get("first_paragraph", "")
    if para:
        print(textwrap.fill(para, width=70, initial_indent="  ", subsequent_indent="  "))
    else:
        print("  (설명 없음 — stub 노드)")

    if out_r:
        print("\n  [관계 →]")
        grouped: dict[str, list[str]] = {}
        for row in out_r:
            grouped.setdefault(row["rel"], []).append(row["target"])
        for rel, targets in grouped.items():
            t_str = ", ".join(targets[:6])
            if len(targets) > 6:
                t_str += f" ... (+{len(targets)-6})"
            print(f"    {rel:<26} {t_str}")

    if in_r:
        print("\n  [역관계 ←]")
        grouped2: dict[str, list[str]] = {}
        for row in in_r:
            grouped2.setdefault(row["rel"], []).append(row["source"])
        for rel, srcs in grouped2.items():
            s_str = ", ".join(srcs[:6])
            if len(srcs) > 6:
                s_str += f" ... (+{len(srcs)-6})"
            print(f"    {rel:<26} {s_str}")


# ── Triple 경로 출력 ──────────────────────────────────────────────────────────
def print_triple_results(triple: dict, kg_results: list[dict]):
    head     = triple.get("head") or "?"
    relation = triple.get("relation") or "?"
    tail     = triple.get("tail") or "?"
    direction = triple.get("direction", "out")

    arrow = "→" if direction == "out" else "←"
    print(f"\n  트리플: ({head})  [{relation}]  {arrow}  ({tail})")
    print(f"  KG 결과 {len(kg_results)}건")
    print(f"{'─'*72}")
    for i, row in enumerate(kg_results, 1):
        label = f"  [{row.get('label', '?')}]" if row.get("label") else ""
        sent  = f"\n    {row['sent']}" if row.get("sent") else ""
        print(f"  {i:2}. {row['title']}{label}{sent}")


# ── Answer-path 결과 출력 ─────────────────────────────────────────────────────
def print_answer_path_results(head: dict, template: str, kg_results: list[dict],
                              candidates: list[str] | None = None):
    head_title = head["title"] if head else "?"
    if candidates:
        cand_str = ", ".join(f'"{c}"' for c in candidates)
        print(f"\n  후보: {cand_str}")
    print(f"  Head entity  : {head_title}")
    print(f"  경로 템플릿  : {template or '?'}  (LLM 선택)")
    print(f"  KG 결과 {len(kg_results)}건")
    print(f"{'─'*72}")
    for i, row in enumerate(kg_results, 1):
        label = f"  [{row.get('label','?')}]" if row.get("label") else ""
        sent  = f"\n    {row['sent']}" if row.get("sent") else ""
        print(f"  {i:2}. {row.get('title','?')}{label}{sent}")


# ── 검색 엔트리 ───────────────────────────────────────────────────────────────
def search(query, top_k, faiss_idxs, bm25_searchers, str_data,
           ner, tok, model, meta, driver, llm=None,
           triple_parser=None, mode="triple", answer_k=7):
    """
    mode: "triple" | "answer" | "hybrid"
      triple  — Triple → Hybrid fallback (기본)
      answer  — Answer-guided Path Induction → Hybrid fallback
      hybrid  — Hybrid only
    """
    titles = meta["titles"]
    _, _, title2idx = str_data

    print(f'\n{"─"*72}')
    print(f'검색어: "{query}"  [mode={mode}]')

    contexts  = []
    used_kg   = False

    # ── Triple 경로 ──────────────────────────────────────────────────────────
    if mode == "triple" and triple_parser is not None and llm is not None:
        print("  [Triple 경로] 분석 중 ...")
        triple = triple_parser.parse(query, verbose=False)

        rel_cands = triple.get("relation_candidates", [])
        ent_cands = triple.get("entity_candidates", [])
        if ent_cands:
            print(f"  엔티티 후보: {', '.join(c['title'] for c in ent_cands[:3])}")
        if rel_cands:
            print(f"  관계 후보:   {', '.join(c['relation'] for c in rel_cands[:3])}")

        if triple.get("relation") and (triple.get("head") or triple.get("tail")):
            kg_results = execute_triple(driver, triple, limit=top_k)
            if kg_results:
                print(f"  → KG 직접 응답 ({len(kg_results)}건)")
                print_triple_results(triple, kg_results)
                for i, row in enumerate(kg_results[:5], 1):
                    detail = fetch_node_details(driver, row["title"])
                    contexts.append(format_node_context(i, row["title"], detail))
                used_kg = True
            else:
                print("  → KG 결과 없음, Hybrid fallback")
        else:
            print("  → 트리플 미완성, Hybrid fallback")

    # ── Answer-guided Path Induction 경로 ────────────────────────────────────
    elif mode == "answer" and llm is not None:
        print(f"  [Answer-path 경로] 후보 {answer_k}개 샘플링 중 ...")
        with driver.session() as session:
            ap = answer_path_core(query, answer_k, llm, session)

        if ap["results"]:
            print(f"  → KG 직접 응답 ({len(ap['results'])}건)")
            print_answer_path_results(
                ap["head"], ap["template"], ap["results"],
                candidates=ap.get("candidates"))
            for i, row in enumerate(ap["results"][:5], 1):
                detail = fetch_node_details(driver, row.get("title", ""))
                contexts.append(format_node_context(i, row.get("title", ""), detail))
            used_kg = True
        else:
            reason = "head 추출 실패" if not ap["head"] else \
                     "경로 없음" if not ap["template"] else "KG 결과 없음"
            print(f"  → {reason}, Hybrid fallback")

    # ── Hybrid 경로 (단독 또는 fallback) ─────────────────────────────────────
    if not used_kg:
        if faiss_idxs is None:
            print(f"  → Hybrid fallback 불가 (answer 모드에서 Faiss/NER 미로딩)")
            print(f"     힌트: --mode hybrid 또는 --mode triple 로 재시도하세요.")
            print(f"\n{'─'*72}")
            return
        results, entities = hybrid_search(
            query, top_k, faiss_idxs, bm25_searchers, str_data,
            ner, tok, model, title2idx)

        if entities:
            ent_str = ", ".join(f"{w}({t})" for w, t in entities)
            print(f"  NER 엔티티: {ent_str}")
        print(f"  [Hybrid 경로]  top-{top_k} 결과")
        print(f"{'─'*72}")

        for rank, (rrf_s, s_para, s_title, s_sent, s_bm25, s_str, idx) in enumerate(results, 1):
            title  = titles[idx]
            detail = fetch_node_details(driver, title)
            print_result(rank, rrf_s, s_para, s_title, s_sent, s_bm25, s_str, title, detail)
            if rank <= 5:
                contexts.append(format_node_context(rank, title, detail))

    # ── LLM 답변 생성 ─────────────────────────────────────────────────────────
    if llm is not None and contexts:
        print(f"\n{'━'*72}")
        print("LLM 답변 생성 중 ...")
        answer = generate_answer(query, contexts, llm)
        print(f"\n{answer}")
        print(f"{'━'*72}")

    print(f"\n{'─'*72}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="KG 검색 + LLM 답변")
    parser.add_argument("query", nargs="?", help="검색어")
    parser.add_argument("--top",  type=int, default=10, help="반환 노드 수 (default: 10)")
    parser.add_argument("--interactive", "-i", action="store_true", help="대화형 모드")
    parser.add_argument("--no-llm", action="store_true", help="LLM 답변 생성 생략")
    parser.add_argument(
        "--mode", choices=["triple", "answer", "hybrid"], default="triple",
        help="검색 모드: triple(기본) | answer(경로 귀납) | hybrid(RRF만)"
    )
    parser.add_argument("--answer-k", type=int, default=7,
                        help="answer 모드: 후보 샘플 수 (default: 7)")
    parser.add_argument("--llm-url", default=LLM_URL,
                        help=f"vLLM endpoint (default: {LLM_URL})")
    args = parser.parse_args()

    faiss_idxs, bm25_searchers, str_data, ner, tok, model, meta, llm, triple_parser = load_resources(args.mode)
    if args.no_llm:
        llm = None
    if args.llm_url != LLM_URL:
        llm = OpenAI(base_url=args.llm_url, api_key=LLM_API_KEY)

    driver = GraphDatabase.driver(BOLT_URL, auth=AUTH)

    def _run(q):
        search(q, args.top, faiss_idxs, bm25_searchers, str_data,
               ner, tok, model, meta, driver, llm,
               triple_parser=triple_parser, mode=args.mode,
               answer_k=args.answer_k)

    try:
        if args.interactive or not args.query:
            print("대화형 모드  (종료: q 또는 Ctrl-C)")
            while True:
                try:
                    q = input("검색어> ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if q.lower() in ("q", "quit", "exit", ""):
                    break
                _run(q)
        else:
            _run(args.query)
    finally:
        driver.close()


if __name__ == "__main__":
    main()
