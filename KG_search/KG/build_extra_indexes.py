"""
title-only / first-sentence Faiss 인덱스 빌드

기존 index.faiss (title+para) 는 유지하고,
title-only, first-sentence 두 인덱스를 추가로 생성한다.

한 번의 GPU 패스에서 두 인덱스를 동시에 인코딩:
  batch = [title_0, ..., title_N-1, sent_0, ..., sent_N-1]
  → 앞 N개: title 임베딩 / 뒤 N개: sentence 임베딩

Output:
  out/index_title.faiss
  out/index_sent.faiss
  (meta는 기존 index_meta.pkl 공유)
"""

import os
import pickle
import time
import numpy as np
import faiss
import torch
from transformers import AutoTokenizer, AutoModel
from neo4j import GraphDatabase

# ── 설정 ──────────────────────────────────────────────────────────────────────
BOLT_URL   = "bolt://localhost:7687"
AUTH       = ("", "")
MODEL_NAME = "kakaocorp/kanana-nano-2.1b-embedding"
HALF_BATCH = 128   # combined batch = HALF_BATCH * 2 = 256
MAX_LEN    = 512
DIM        = 1792
NLIST      = 256

_OUT_DIR         = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
META_PATH        = os.path.join(_OUT_DIR, "index_meta.pkl")
INDEX_TITLE_PATH = os.path.join(_OUT_DIR, "index_title.faiss")
INDEX_SENT_PATH  = os.path.join(_OUT_DIR, "index_sent.faiss")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")


# ── 데이터 로드 ───────────────────────────────────────────────────────────────
def load_nodes():
    driver = GraphDatabase.driver(BOLT_URL, auth=AUTH)
    with driver.session() as s:
        r = s.run("""
            MATCH (n:WikiPage)
            RETURN n.title AS title,
                   n.first_sentence AS sent,
                   labels(n) AS lbl
            ORDER BY n.title
        """)
        rows = [(row["title"], row["sent"] or "", row["lbl"]) for row in r]
    driver.close()
    has_sent = sum(1 for _, s, _ in rows if s)
    print(f"Loaded {len(rows):,} nodes  (with sentence: {has_sent:,} / stub: {len(rows)-has_sent:,})")
    return rows


# ── 모델 로드 ─────────────────────────────────────────────────────────────────
def load_model():
    print(f"Loading model: {MODEL_NAME} ...")
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModel.from_pretrained(MODEL_NAME, trust_remote_code=True, dtype=torch.float16)
    model.eval().to(DEVICE)
    print("Model loaded")
    return tok, model


# ── 인코딩 ────────────────────────────────────────────────────────────────────
def encode_batch(texts: list[str], tok, model) -> np.ndarray:
    enc = tok(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_LEN,
        return_tensors="pt",
    ).to(DEVICE)
    with torch.no_grad():
        out = model(**enc)
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        emb = out.pooler_output
    else:
        mask = enc["attention_mask"].unsqueeze(-1).float()
        emb = (out.last_hidden_state * mask).sum(1) / mask.sum(1)
    emb = torch.nn.functional.normalize(emb.float(), dim=-1)
    return emb.cpu().numpy()


def encode_all(rows, tok, model):
    """
    한 배치에 [title * N, sent * N] 을 묶어 한 번에 인코딩.
    title 임베딩과 sentence 임베딩을 동시에 반환.
    """
    n = len(rows)
    title_embs_list = []
    sent_embs_list  = []

    t0 = time.time()
    for i in range(0, n, HALF_BATCH):
        chunk = rows[i : i + HALF_BATCH]
        title_texts = [r[0] for r in chunk]
        sent_texts  = [r[1] if r[1] else r[0] for r in chunk]  # stub은 title로 대체

        # 한 배치: [title..., sent...]
        combined = title_texts + sent_texts
        embs = encode_batch(combined, tok, model)

        half = len(chunk)
        title_embs_list.append(embs[:half])
        sent_embs_list.append(embs[half:])

        done    = min(i + HALF_BATCH, n)
        elapsed = time.time() - t0
        speed   = done / elapsed
        eta     = (n - done) / speed if speed > 0 else 0
        print(f"  {done:>6,}/{n:,}  {speed:.0f} nodes/s  ETA {eta/60:.1f}min", flush=True)

    print(f"\n  Encoding done in {(time.time()-t0)/60:.1f} min")
    return np.vstack(title_embs_list), np.vstack(sent_embs_list)


# ── Faiss 인덱스 빌드 ─────────────────────────────────────────────────────────
def build_index(embeddings: np.ndarray, label: str) -> faiss.Index:
    n, d = embeddings.shape
    print(f"Building {label} index: n={n:,} d={d} nlist={NLIST}")
    quantizer = faiss.IndexFlatIP(d)
    index = faiss.IndexIVFFlat(quantizer, d, NLIST, faiss.METRIC_INNER_PRODUCT)
    index.train(embeddings)
    index.add(embeddings)
    index.nprobe = 32
    return index


# ── 검색 테스트 ───────────────────────────────────────────────────────────────
def test_search(index, emb, titles, label):
    D, I = index.search(emb, 5)
    print(f"\n=== 검색 테스트 [{label}]: '아카데미 수상 감독' ===")
    for rank, (score, idx) in enumerate(zip(D[0], I[0]), 1):
        print(f"  {rank}. [{score:.4f}] {titles[idx]}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    rows = load_nodes()

    # meta에서 title 순서 확인 (기존 meta와 순서 맞추기 위해 정렬 기준 동일하게)
    with open(META_PATH, "rb") as f:
        meta = pickle.load(f)
    meta_titles = meta["titles"]

    # Memgraph ORDER BY title 로 가져왔으므로, meta 순서와 맞는지 확인
    row_title_set = {r[0] for r in rows}
    if set(meta_titles) != row_title_set:
        print("WARNING: title 집합 불일치 — meta 순서로 재정렬합니다")
        sent_map = {r[0]: r[1] for r in rows}
        rows = [(t, sent_map.get(t, ""), []) for t in meta_titles]
    else:
        # meta 순서에 맞게 정렬
        sent_map = {r[0]: r[1] for r in rows}
        rows = [(t, sent_map.get(t, ""), []) for t in meta_titles]

    tok, model = load_model()
    title_embs, sent_embs = encode_all(rows, tok, model)

    # 인덱스 빌드
    idx_title = build_index(title_embs, "title-only")
    idx_sent  = build_index(sent_embs,  "first-sentence")

    # 저장
    faiss.write_index(idx_title, INDEX_TITLE_PATH)
    print(f"Saved → {INDEX_TITLE_PATH}")

    faiss.write_index(idx_sent, INDEX_SENT_PATH)
    print(f"Saved → {INDEX_SENT_PATH}")

    # 테스트
    q_emb = encode_batch(["아카데미 수상 감독"], tok, model)
    test_search(idx_title, q_emb, meta_titles, "title")
    test_search(idx_sent,  q_emb, meta_titles, "sentence")


if __name__ == "__main__":
    main()
