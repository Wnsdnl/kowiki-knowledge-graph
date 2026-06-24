"""
KG 하이브리드 검색  (4-way RRF: sem_para + sem_title + sem_sent + BM25)

BM25: title / first_sentence / first_paragraph 3개 합산 후 max 정규화

Usage:
  python search.py "검색어"
  python search.py "검색어" --top 20
  python search.py --interactive
"""

import argparse
import os
import pickle
import textwrap
import numpy as np
import faiss
import torch
from rank_bm25 import BM25Okapi
from transformers import AutoTokenizer, AutoModel
from neo4j import GraphDatabase

# ── 설정 ──────────────────────────────────────────────────────────────────────
_OUT_DIR         = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
INDEX_PARA_PATH  = os.path.join(_OUT_DIR, "index.faiss")        # title + para
INDEX_TITLE_PATH = os.path.join(_OUT_DIR, "index_title.faiss")  # title only
INDEX_SENT_PATH  = os.path.join(_OUT_DIR, "index_sent.faiss")   # first sentence
META_PATH        = os.path.join(_OUT_DIR, "index_meta.pkl")

MODEL_NAME = "kakaocorp/kanana-nano-2.1b-embedding"
MAX_LEN    = 512
BOLT_URL   = "bolt://localhost:7687"
AUTH       = ("", "")
NPROBE     = 32
RRF_K      = 60

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ── 리소스 로드 ───────────────────────────────────────────────────────────────
def load_resources():
    print("Loading indexes ...", end=" ", flush=True)
    idx_para  = faiss.read_index(INDEX_PARA_PATH);  idx_para.nprobe  = NPROBE
    idx_title = faiss.read_index(INDEX_TITLE_PATH); idx_title.nprobe = NPROBE
    idx_sent  = faiss.read_index(INDEX_SENT_PATH);  idx_sent.nprobe  = NPROBE
    with open(META_PATH, "rb") as f:
        meta = pickle.load(f)
    titles = meta["titles"]
    print(f"OK  ({idx_para.ntotal:,} vectors × 3)")

    print("Loading node texts from Memgraph ...", end=" ", flush=True)
    _driver = GraphDatabase.driver(BOLT_URL, auth=AUTH)
    with _driver.session() as s:
        rows = s.run("""
            MATCH (n:WikiPage)
            RETURN n.title AS title, n.first_sentence AS sent, n.first_paragraph AS para
        """).data()
    _driver.close()
    text_map = {r["title"]: (r["sent"] or "", r["para"] or "") for r in rows}
    sents = [text_map.get(t, ("", ""))[0] for t in titles]
    paras = [text_map.get(t, ("", ""))[1] for t in titles]
    print(f"OK  ({len(rows):,} nodes)")

    print("Building BM25 indexes (title / sent / para) ...", end=" ", flush=True)
    bm25_title = BM25Okapi([t.split() for t in titles])
    bm25_sent  = BM25Okapi([(s if s else t).split() for t, s in zip(titles, sents)])
    bm25_para  = BM25Okapi([(p if p else t).split() for t, p in zip(titles, paras)])
    bm25 = (bm25_title, bm25_sent, bm25_para)
    print("OK")

    print(f"Loading model: {MODEL_NAME} ...", end=" ", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModel.from_pretrained(MODEL_NAME, trust_remote_code=True, dtype=torch.float16)
    model.eval().to(DEVICE)
    print("OK\n")

    return (idx_para, idx_title, idx_sent), meta, bm25, tok, model


# ── 인코딩 ────────────────────────────────────────────────────────────────────
def encode(text: str, tok, model) -> np.ndarray:
    enc = tok([text], padding=True, truncation=True,
               max_length=MAX_LEN, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        out = model(**enc)
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        emb = out.pooler_output
    else:
        mask = enc["attention_mask"].unsqueeze(-1).float()
        emb = (out.last_hidden_state * mask).sum(1) / mask.sum(1)
    emb = torch.nn.functional.normalize(emb.float(), dim=-1)
    return emb.cpu().numpy()


# ── 하이브리드 검색 (4-way RRF) ───────────────────────────────────────────────
def hybrid_search(query: str, top_k: int, indexes, meta, bm25, tok, model):
    idx_para, idx_title, idx_sent = indexes
    titles = meta["titles"]
    n      = len(titles)
    k_cand = min(top_k * 5, n)

    q_emb = encode(query, tok, model)

    def faiss_ranks(index):
        D, I = index.search(q_emb, k_cand)
        score_map = {int(i): float(s) for i, s in zip(I[0], D[0])}
        rank_map  = {int(i): r for r, i in enumerate(I[0])}
        return rank_map, score_map

    para_ranks,  para_scores  = faiss_ranks(idx_para)
    title_ranks, title_scores = faiss_ranks(idx_title)
    sent_ranks,  sent_scores  = faiss_ranks(idx_sent)

    q_tokens = query.split()
    bm25_title, bm25_sent, bm25_para = bm25
    bm25_raw = (bm25_title.get_scores(q_tokens)
                + bm25_sent.get_scores(q_tokens)
                + bm25_para.get_scores(q_tokens))
    bm25_top    = np.argsort(bm25_raw)[::-1][:k_cand]
    bm25_ranks  = {int(i): r for r, i in enumerate(bm25_top)}
    bm25_scores = {int(i): float(bm25_raw[i]) for i in bm25_top}

    candidates = set(para_ranks) | set(title_ranks) | set(sent_ranks) | set(bm25_ranks)

    def rrf(rank_map, idx):
        return 1.0 / (RRF_K + rank_map.get(idx, k_cand) + 1)

    results = []
    for idx in candidates:
        rrf_score = rrf(para_ranks, idx) + rrf(title_ranks, idx) + \
                    rrf(sent_ranks, idx) + rrf(bm25_ranks, idx)
        results.append((
            rrf_score,
            para_scores.get(idx, 0.0),
            title_scores.get(idx, 0.0),
            sent_scores.get(idx, 0.0),
            bm25_scores.get(idx, 0.0),
            idx,
        ))

    results.sort(reverse=True)
    return results[:top_k]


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

        out_rels = s.run(
            """
            MATCH (n:WikiPage {title: $t})-[r]->(m)
            RETURN type(r) AS rel, m.title AS target
            ORDER BY type(r)
            LIMIT 30
            """,
            t=title,
        ).data()

        in_rels = s.run(
            """
            MATCH (n:WikiPage {title: $t})<-[r]-(m)
            RETURN type(r) AS rel, m.title AS source
            ORDER BY type(r)
            LIMIT 20
            """,
            t=title,
        ).data()

    return {"labels": labels, "props": props, "out_rels": out_rels, "in_rels": in_rels}


# ── 출력 ──────────────────────────────────────────────────────────────────────
def print_result(rank, rrf, s_para, s_title, s_sent, s_bm25, title, detail):
    labels    = detail.get("labels", [])
    props     = detail.get("props", {})
    out_r     = detail.get("out_rels", [])
    in_r      = detail.get("in_rels", [])
    label_str = ", ".join(labels) if labels else "Entity"

    print(f"\n{'─'*72}")
    print(f"[{rank}] {title}  ({label_str})")
    print(f"     RRF={rrf:.5f}  para={s_para:.3f}  title={s_title:.3f}  sent={s_sent:.3f}  bm25={s_bm25:.2f}")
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


# ── 검색 엔트리 ───────────────────────────────────────────────────────────────
def search(query, top_k, indexes, meta, bm25, tok, model, driver):
    titles  = meta["titles"]
    results = hybrid_search(query, top_k, indexes, meta, bm25, tok, model)

    print(f'\n검색어: "{query}"  →  top-{top_k} 결과')
    for rank, (rrf, s_para, s_title, s_sent, s_bm25, idx) in enumerate(results, 1):
        title  = titles[idx]
        detail = fetch_node_details(driver, title)
        print_result(rank, rrf, s_para, s_title, s_sent, s_bm25, title, detail)
    print(f"\n{'─'*72}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="KG 하이브리드 검색")
    parser.add_argument("query", nargs="?", help="검색어")
    parser.add_argument("--top", type=int, default=10, help="반환 노드 수 (default: 10)")
    parser.add_argument("--interactive", "-i", action="store_true", help="대화형 모드")
    args = parser.parse_args()

    indexes, meta, bm25, tok, model = load_resources()
    driver = GraphDatabase.driver(BOLT_URL, auth=AUTH)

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
                search(q, args.top, indexes, meta, bm25, tok, model, driver)
        else:
            search(args.query, args.top, indexes, meta, bm25, tok, model, driver)
    finally:
        driver.close()


if __name__ == "__main__":
    main()
