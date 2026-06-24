"""
Kanana embedding → Faiss index

1. Memgraph에서 title + description 읽기
2. kakaocorp/kanana-nano-2.1b-embedding 으로 인코딩
3. Faiss IVF_FLAT 인덱스 저장
4. title ↔ index 매핑 저장

Output:
  out/index.faiss   : Faiss 인덱스
  out/index_meta.pkl: {titles, label_map}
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
BATCH_SIZE = 256
MAX_LEN    = 512
DIM        = 1792
NLIST      = 256   # IVF 클러스터 수

_OUT_DIR   = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
INDEX_PATH = os.path.join(_OUT_DIR, "index.faiss")
META_PATH  = os.path.join(_OUT_DIR, "index_meta.pkl")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")


# ── 1. Memgraph에서 데이터 읽기 ────────────────────────────────────────────────
def load_nodes():
    driver = GraphDatabase.driver(BOLT_URL, auth=AUTH)
    with driver.session() as s:
        r = s.run("""
            MATCH (n:WikiPage)
            RETURN n.title AS title,
                   n.first_paragraph AS para,
                   n.first_sentence AS sent,
                   labels(n) AS lbl
        """)
        rows = [(row["title"], row["para"] or "", row["sent"] or "", row["lbl"]) for row in r]
    driver.close()
    total = len(rows)
    has_desc = sum(1 for _, p, _, _ in rows if p)
    print(f"Loaded {total:,} nodes  (with description: {has_desc:,} / stub only: {total-has_desc:,})")
    return rows


# ── 2. 모델 로드 ───────────────────────────────────────────────────────────────
def load_model():
    print(f"Loading model: {MODEL_NAME} ...")
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModel.from_pretrained(MODEL_NAME, trust_remote_code=True, dtype=torch.float16)
    model.eval().to(DEVICE)
    print("Model loaded")
    return tok, model


# ── 3. 인코딩 ─────────────────────────────────────────────────────────────────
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
    # last hidden state CLS 토큰 or mean pooling
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        emb = out.pooler_output
    else:
        # mean pooling (attention mask 고려)
        mask = enc["attention_mask"].unsqueeze(-1).float()
        emb = (out.last_hidden_state * mask).sum(1) / mask.sum(1)
    emb = torch.nn.functional.normalize(emb.float(), dim=-1)
    return emb.cpu().numpy()


def encode_all(rows, tok, model):
    titles, texts, labels = [], [], []
    for title, para, sent, lbl in rows:
        titles.append(title)
        # title + first_paragraph 조합으로 인코딩
        texts.append(f"{title}: {para}" if para else title)
        labels.append(lbl)

    all_embs = []
    t0 = time.time()
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        embs = encode_batch(batch, tok, model)
        all_embs.append(embs)
        done = min(i + BATCH_SIZE, len(texts))
        elapsed = time.time() - t0
        speed = done / elapsed
        eta = (len(texts) - done) / speed if speed > 0 else 0
        print(f"  {done:>6,}/{len(texts):,}  {speed:.0f} txt/s  ETA {eta/60:.1f}min",
              flush=True)

    print(f"\n  Encoding done in {(time.time()-t0)/60:.1f} min")
    return titles, labels, np.vstack(all_embs)


# ── 4. Faiss 인덱스 빌드 ───────────────────────────────────────────────────────
def build_index(embeddings: np.ndarray) -> faiss.Index:
    n, d = embeddings.shape
    print(f"Building Faiss IVF index: n={n:,} d={d} nlist={NLIST}")
    quantizer = faiss.IndexFlatIP(d)          # inner product (정규화 벡터 = cosine)
    index = faiss.IndexIVFFlat(quantizer, d, NLIST, faiss.METRIC_INNER_PRODUCT)
    index.train(embeddings)
    index.add(embeddings)
    index.nprobe = 32
    print(f"  Index total vectors: {index.ntotal:,}")
    return index


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    rows = load_nodes()
    tok, model = load_model()
    titles, labels, embeddings = encode_all(rows, tok, model)

    index = build_index(embeddings)

    faiss.write_index(index, INDEX_PATH)
    print(f"Saved index → {INDEX_PATH}")

    with open(META_PATH, "wb") as f:
        pickle.dump({"titles": titles, "labels": labels}, f)
    print(f"Saved meta  → {META_PATH}")

    # 간단한 검색 테스트
    print("\n=== 검색 테스트: '아카데미 수상 감독' ===")
    query = "아카데미 수상 감독"
    q_emb = encode_batch([query], tok, model)
    index.nprobe = 32
    D, I = index.search(q_emb, 10)
    for rank, (score, idx) in enumerate(zip(D[0], I[0]), 1):
        print(f"  {rank}. [{score:.4f}] {titles[idx]}  {labels[idx]}")


if __name__ == "__main__":
    main()
