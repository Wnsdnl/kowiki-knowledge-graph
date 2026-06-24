"""
Memgraph import script
nodes.csv + edges.csv → Memgraph Knowledge Graph

Requirements:
  pip install neo4j

Usage:
  python import_memgraph.py

Memgraph 기본 설정:
  bolt://localhost:7687  (auth 없음)
  Docker: docker run -p 7687:7687 -p 7444:7444 memgraph/memgraph
"""

import csv
import json
import os
import sys
import time
from collections import defaultdict
from neo4j import GraphDatabase

# ── 설정 ──────────────────────────────────────────────────────────────────────
BOLT_URL   = "bolt://localhost:7687"
AUTH       = ("", "")   # Memgraph 기본값 (인증 없음)

_OUT_DIR   = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
NODES_CSV  = os.path.join(_OUT_DIR, "nodes.csv")
EDGES_CSV  = os.path.join(_OUT_DIR, "edges.csv")

NODE_BATCH = 500    # 노드 배치 크기
EDGE_BATCH = 500    # 엣지 배치 크기

# 저장하지 않을 프로퍼티 (이미지 파일명 등 불필요한 메타데이터)
PROP_SKIP = {
    "_infobox", "그림", "image", "image_map", "image_flag",
    "image_seal", "image_coat", "image_shield",
    "mapframe", "mapframe-wikidata", "mapframe-zoom",
}

# ── 헬퍼 ──────────────────────────────────────────────────────────────────────

_INT64_MIN = -(1 << 63)
_INT64_MAX =  (1 << 63) - 1


def clean_props(props: dict) -> dict:
    cleaned = {}
    for k, v in props.items():
        if k in PROP_SKIP:
            continue
        if isinstance(v, str):
            v = v.strip()
            if not v:
                continue
            if len(v) > 1000:
                v = v[:1000]
        elif isinstance(v, int) and not isinstance(v, bool):
            # Bolt는 64-bit signed integer만 지원 — 범위 초과 시 문자열로 변환
            if not (_INT64_MIN <= v <= _INT64_MAX):
                v = str(v)
        cleaned[k] = v
    return cleaned


def run_batches(session, query: str, items: list, batch_size: int, label: str = ""):
    total = len(items)
    for i in range(0, total, batch_size):
        batch = items[i : i + batch_size]
        session.run(query, batch=batch)
        done = min(i + batch_size, total)
        print(f"    {label}: {done:,}/{total:,}", end="\r", flush=True)
    if total > 0:
        print(f"    {label}: {total:,}/{total:,} ✓")


# ── Step 1 : 인덱스 생성 ──────────────────────────────────────────────────────

def step_index(session):
    print("[1/4] Creating indexes ...")
    # 모든 노드에 공통으로 붙는 WikiPage 레이블의 title 인덱스
    # → 엣지 MATCH 시 단일 인덱스로 조회 가능
    session.run("CREATE INDEX ON :WikiPage(title);")

    labels = [
        "Person", "Organization", "Place", "Film", "TVShow",
        "Album", "Song", "Event", "Organism", "Road",
        "VideoGame", "Book", "Vehicle", "Entity",
    ]
    for label in labels:
        session.run(f"CREATE INDEX ON :{label}(title);")

    print("    Indexes created ✓")


# ── Step 2 : 노드 import ──────────────────────────────────────────────────────

def step_nodes(session, known_titles: set):
    print("[2/4] Importing nodes ...")
    by_label: dict[str, list] = defaultdict(list)

    with open(NODES_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            props = clean_props(json.loads(row["props"]))
            props["title"]   = row["title"]
            props["page_id"] = row["page_id"]
            by_label[row["label"]].append(props)
            known_titles.add(row["title"])

    total_nodes = sum(len(v) for v in by_label.values())
    print(f"  Total nodes: {total_nodes:,}")

    for label, nodes in by_label.items():
        # WikiPage 공통 레이블 + 도메인 레이블 동시 부여
        query = f"""
        UNWIND $batch AS props
        MERGE (n:WikiPage {{title: props.title}})
        SET n :{label}
        SET n += props
        """
        run_batches(session, query, nodes, NODE_BATCH, label=f"{label}({len(nodes):,})")


# ── Step 3 : 스텁 노드 생성 ───────────────────────────────────────────────────

def step_stubs(session, known_titles: set):
    """엣지 타겟 중 infobox가 없는 Wikipedia 페이지 → WikiPage:Entity 스텁 노드."""
    print("[3/4] Creating stub nodes for edge targets ...")
    stub_set: set[str] = set()

    with open(EDGES_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            dst = row["dst_title"]
            if dst and dst not in known_titles:
                stub_set.add(dst)

    stubs = [{"title": t} for t in stub_set]
    print(f"  Stub nodes: {len(stubs):,}")

    run_batches(
        session,
        "UNWIND $batch AS props MERGE (n:WikiPage:Entity {title: props.title})",
        stubs,
        NODE_BATCH,
        label="Entity(stub)",
    )


# ── Step 4 : 엣지 import ──────────────────────────────────────────────────────

def step_edges(session, skip_rels: set = None):
    """
    Cypher는 동적 관계 타입을 지원하지 않으므로
    관계 타입별로 쿼리를 분리해서 실행.
    skip_rels: 이미 완료된 relation type 집합 (resume 용)
    """
    print("[4/4] Importing edges ...")
    skip_rels = skip_rels or set()
    by_rel: dict[str, list] = defaultdict(list)

    with open(EDGES_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if not row["src_title"] or not row["dst_title"]:
                continue
            if row["rel_type"] in skip_rels:
                continue
            by_rel[row["rel_type"]].append({
                "src":   row["src_title"],
                "dst":   row["dst_title"],
                "field": row["field"],
            })

    total_edges = sum(len(v) for v in by_rel.values())
    print(f"  Remaining edges: {total_edges:,}  /  Relation types: {len(by_rel):,}")
    if skip_rels:
        print(f"  Skipped (already done): {skip_rels}")

    for rel_type, edges in sorted(by_rel.items(), key=lambda x: -len(x[1])):
        # 백틱으로 감싸 숫자 시작·특수문자 포함 타입 허용
        query = f"""
        UNWIND $batch AS e
        MATCH (src:WikiPage {{title: e.src}})
        MATCH (dst:WikiPage {{title: e.dst}})
        MERGE (src)-[r:`{rel_type}`]->(dst)
        SET r.field = e.field
        """
        run_batches(session, query, edges, EDGE_BATCH, label=f"{rel_type}({len(edges):,})")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print(f"Connecting to Memgraph at {BOLT_URL} ...")
    try:
        driver = GraphDatabase.driver(BOLT_URL, auth=AUTH)
        driver.verify_connectivity()
    except Exception as e:
        print(f"Connection failed: {e}")
        print("  → Memgraph가 실행 중인지 확인하세요.")
        print("  → docker run -p 7687:7687 memgraph/memgraph")
        sys.exit(1)

    known_titles: set[str] = set()
    t0 = time.time()

    with driver.session() as session:
        # 이미 import된 relation type 확인 (resume 지원)
        r = session.run("MATCH ()-[e]->() RETURN DISTINCT type(e) AS rel")
        done_rels = {row["rel"] for row in r}

        if done_rels:
            print(f"Resume mode: {len(done_rels)} relation types already in DB, skipping.")
            # 노드/스텁은 이미 있으므로 엣지만 재개
            step_edges(session, skip_rels=done_rels)
        else:
            step_index(session)
            step_nodes(session, known_titles)
            step_stubs(session, known_titles)
            step_edges(session)

    driver.close()

    elapsed = time.time() - t0
    print(f"\nImport complete in {elapsed/60:.1f} min")
    print("Verify with:")
    print("  MATCH (n) RETURN labels(n), count(*) ORDER BY count(*) DESC LIMIT 20;")
    print("  MATCH ()-[r]->() RETURN type(r), count(*) ORDER BY count(*) DESC LIMIT 20;")


if __name__ == "__main__":
    main()
