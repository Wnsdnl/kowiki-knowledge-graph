"""
Memgraph → Pyserini용 JSONL 코퍼스 생성 + Lucene BM25 인덱스 빌드

corpus/title.jsonl  : {"id": ..., "contents": title}
corpus/sent.jsonl   : {"id": ..., "contents": first_sentence (없으면 title)}
corpus/para.jsonl   : {"id": ..., "contents": first_paragraph (없으면 title)}

indexes/lucene-title/
indexes/lucene-sent/
indexes/lucene-para/
"""

import json
import os
import subprocess
import sys
from neo4j import GraphDatabase

BOLT_URL   = "bolt://localhost:7687"
AUTH       = ("", "")
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
CORPUS_DIR = os.path.join(BASE_DIR, "corpus")
INDEX_DIR  = os.path.join(BASE_DIR, "indexes")
JAVA_HOME  = "/home/nlplab15/.sdkman/candidates/java/current"


# ── 1. Memgraph에서 노드 로드 ─────────────────────────────────────────────────
def load_nodes():
    driver = GraphDatabase.driver(BOLT_URL, auth=AUTH)
    with driver.session() as s:
        rows = s.run("""
            MATCH (n:WikiPage)
            RETURN n.title AS title,
                   n.first_sentence AS sent,
                   n.first_paragraph AS para
        """).data()
    driver.close()
    print(f"Loaded {len(rows):,} nodes")
    return rows


# ── 2. JSONL 코퍼스 작성 ──────────────────────────────────────────────────────
def write_corpus(rows):
    paths = {
        "title": os.path.join(CORPUS_DIR, "title.jsonl"),
        "sent":  os.path.join(CORPUS_DIR, "sent.jsonl"),
        "para":  os.path.join(CORPUS_DIR, "para.jsonl"),
    }

    f_title = open(paths["title"], "w", encoding="utf-8")
    f_sent  = open(paths["sent"],  "w", encoding="utf-8")
    f_para  = open(paths["para"],  "w", encoding="utf-8")

    for row in rows:
        title = row["title"]
        sent  = row["sent"]  or title
        para  = row["para"]  or title
        doc_id = title  # title을 ID로 사용

        f_title.write(json.dumps({"id": doc_id, "contents": title},         ensure_ascii=False) + "\n")
        f_sent.write( json.dumps({"id": doc_id, "contents": sent},          ensure_ascii=False) + "\n")
        f_para.write( json.dumps({"id": doc_id, "contents": para},          ensure_ascii=False) + "\n")

    f_title.close(); f_sent.close(); f_para.close()
    for key, path in paths.items():
        size = os.path.getsize(path) / 1e6
        print(f"  {key}: {path}  ({size:.1f} MB)")

    return paths


# ── 3. Pyserini Lucene 인덱스 빌드 ───────────────────────────────────────────
def build_index(corpus_jsonl: str, index_dir: str, label: str):
    # 단일 파일을 Pyserini가 인식하려면 파일이 있는 디렉터리를 넘겨야 함
    # jsonl 파일 하나를 전용 디렉터리에 심볼릭 링크 또는 복사 대신
    # 파일이 이미 corpus/ 에 있으므로 corpus/ 를 --input 으로 사용하되
    # 각 인덱스마다 파일 하나씩 분리된 서브디렉터리를 씀
    corpus_subdir = os.path.join(CORPUS_DIR, label)
    os.makedirs(corpus_subdir, exist_ok=True)

    # 심볼릭 링크로 해당 jsonl만 서브디렉터리에 노출
    link = os.path.join(corpus_subdir, f"{label}.jsonl")
    if not os.path.exists(link):
        os.symlink(corpus_jsonl, link)

    os.makedirs(index_dir, exist_ok=True)

    env = os.environ.copy()
    env["JAVA_HOME"] = JAVA_HOME
    env["PATH"]      = f"{JAVA_HOME}/bin:{env['PATH']}"

    cmd = [
        sys.executable, "-m", "pyserini.index.lucene",
        "--collection",  "JsonCollection",
        "--input",       corpus_subdir,
        "--index",       index_dir,
        "--generator",   "DefaultLuceneDocumentGenerator",
        "--language",    "ko",
        "--threads",     "8",
        "--storeRaw",
    ]
    print(f"\nIndexing [{label}] ...")
    print("  " + " ".join(cmd))
    result = subprocess.run(cmd, env=env, capture_output=False)
    if result.returncode != 0:
        print(f"ERROR: indexing [{label}] failed")
        sys.exit(1)
    print(f"  Done → {index_dir}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    rows = load_nodes()

    print("\nWriting corpus JSONL ...")
    paths = write_corpus(rows)

    for label in ("title", "sent", "para"):
        build_index(
            corpus_jsonl=paths[label],
            index_dir=os.path.join(INDEX_DIR, f"lucene-{label}"),
            label=label,
        )

    print("\nAll indexes built.")
    for label in ("title", "sent", "para"):
        idx = os.path.join(INDEX_DIR, f"lucene-{label}")
        print(f"  {label}: {idx}")


if __name__ == "__main__":
    main()
