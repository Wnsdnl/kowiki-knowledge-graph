"""
answer_path_search.py  —  Answer-guided Path Induction 검색

알고리즘:
  1. LLM으로 답변 후보 k개 샘플링 (temperature > 0)
  2. 질문에서 head entity 추출 → KG 매칭
  3. 각 후보 → KG entity 매칭  (LLM disambiguation)
  4. (head, answer) 쌍마다 KG 최단 경로 탐색
  5. 경로 정규화: 노드명 제거 → (direction, rel_type) 시퀀스
  6. 다수결로 최적 경로 템플릿 선택
  7. 템플릿 → Cypher 변환 → 최종 검색

Usage:
  python answer_path_search.py "봉준호가 감독한 영화는?"
  python answer_path_search.py --interactive
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import textwrap
from collections import Counter
from pathlib import Path

from neo4j import GraphDatabase
from openai import OpenAI

LLM_URL   = "http://localhost:8002/v1"
LLM_MODEL = "openai/gpt-oss-120b"
LLM_KEY   = "token"
BOLT_URL  = "bolt://localhost:7687"
AUTH      = ("", "")

MAX_HOPS  = 2   # 최대 탐색 홉 수
K_CANDS   = 7   # 답변 후보 수
TOP_ENT   = 5   # entity 링킹 후보 수

# ── 색상 출력 ────────────────────────────────────────────────────────────────
def C(t, c): return f"\033[{c}m{t}\033[0m"
bold    = lambda t: C(t, "1")
cyan    = lambda t: C(t, "36")
yellow  = lambda t: C(t, "33")
green   = lambda t: C(t, "32")
magenta = lambda t: C(t, "35")
red     = lambda t: C(t, "31")
blue    = lambda t: C(t, "34")
dim     = lambda t: C(t, "2")
W = 72
rule  = lambda ch="─", co="2": print(C(ch * W, co))
header = lambda t: (rule("━","36"), print(bold(cyan(f"  {t}"))), rule("━","36"))


# ── JSON 추출 ────────────────────────────────────────────────────────────────
def extract_json(text: str):
    if not text:
        return None
    for pat in (r"```(?:json)?\s*(\{[\s\S]+?\}|\[[\s\S]+?\])\s*```",
                r"(\[[\s\S]+\])", r"(\{[\s\S]+\})"):
        m = re.search(pat, text)
        if m:
            try:
                return json.loads(m.group(1))
            except Exception:
                pass
    return None


def llm(client: OpenAI, system: str, user: str, max_tokens: int = 2000) -> str:
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "system", "content": system},
                  {"role": "user",   "content": user}],
        max_tokens=max_tokens,
        temperature=0.0,
    )
    return (resp.choices[0].message.content or "").strip()


def llm_sample(client: OpenAI, system: str, user: str,
               max_tokens: int = 2000, temperature: float = 0.8) -> str:
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "system", "content": system},
                  {"role": "user",   "content": user}],
        max_tokens=max_tokens,
        temperature=temperature,
    )
    return (resp.choices[0].message.content or "").strip()


# ── STEP 1: 답변 후보 k개 생성 ───────────────────────────────────────────────
def generate_answer_candidates(query: str, k: int, client: OpenAI) -> list[str]:
    system = (
        f"한국어 질문에 대해 가능한 답변을 {k}개 제시하세요. "
        f"각 답변은 고유명사(인물명, 작품명, 장소명 등) 중심으로 짧게 작성하세요. "
        f"다양한 후보를 포함하되, 틀릴 수도 있습니다. "
        f'반드시 JSON 배열만 출력: ["후보1", "후보2", ...]'
    )
    # 다양성을 위해 temperature > 0
    raw = llm_sample(client, system, f"질문: {query}", temperature=0.7, max_tokens=2000)
    data = extract_json(raw)
    if isinstance(data, list):
        return [str(d).strip() for d in data if d][:k]
    # 줄바꿈 fallback
    return [line.strip().lstrip("•-0123456789. ") for line in raw.split("\n")
            if line.strip()][:k]


# ── STEP 2 / 3: Entity Linking ───────────────────────────────────────────────
def memgraph_search(session, keyword: str, top_k: int = TOP_ENT) -> list[dict]:
    """Memgraph title 포함 검색. 제목이 keyword로 시작하는 것을 우선 정렬."""
    rows = session.run("""
        MATCH (n:WikiPage)
        WHERE n.title CONTAINS $kw
        RETURN n.title AS title,
               [l IN labels(n) WHERE l <> 'WikiPage'][0] AS label,
               n.first_sentence AS sent
        LIMIT $k
    """, kw=keyword, k=top_k * 3).data()

    # 정렬: 정확히 일치 > keyword로 시작 > keyword 포함
    def _rank(row):
        t = row["title"]
        if t == keyword:
            return 0
        if t.startswith(keyword):
            return 1
        return 2

    rows.sort(key=_rank)
    return rows[:top_k]


def link_entity(session, mention: str, context: str, client: OpenAI) -> dict | None:
    """
    KG 후보를 검색하고 LLM으로 최적 엔티티 선택.
    Returns: {"title": ..., "label": ..., "sent": ...} or None
    """
    candidates = memgraph_search(session, mention, top_k=TOP_ENT)
    if not candidates:
        # 짧은 mention이면 뒤 1글자 제거 후 재시도 (조사 제거)
        if len(mention) > 2:
            candidates = memgraph_search(session, mention[:-1], top_k=TOP_ENT)
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]

    # 정확히 일치하는 제목이 있으면 바로 반환
    for c in candidates:
        if c["title"] == mention:
            return c

    # LLM disambiguation
    cand_block = "\n".join(
        f'  [{i+1}] "{c["title"]}" [{c.get("label","?")}]  {(c.get("sent") or "")[:60]}'
        for i, c in enumerate(candidates)
    )
    system = "주어진 맥락에서 언급된 엔티티와 가장 잘 맞는 KG 노드를 선택하세요. 번호만 출력하세요 (예: 2)."
    user   = f'맥락: "{context}"\n언급: "{mention}"\n\nKG 후보:\n{cand_block}'
    raw    = llm(client, system, user, max_tokens=1500)
    m = re.search(r"\d+", raw or "")
    if m:
        idx = int(m.group()) - 1
        if 0 <= idx < len(candidates):
            return candidates[idx]
    return candidates[0]


def extract_head_entity(session, query: str, client: OpenAI) -> dict | None:
    """질문에서 head entity(고유명사) 추출 → KG 매칭."""
    system = ('한국어 질문에서 검색 대상의 기준이 되는 핵심 고유명사 하나만 추출하세요. '
              '반드시 JSON: {"entity": "..."}')
    raw  = llm(client, system, f"질문: {query}", max_tokens=1500)
    data = extract_json(raw)
    if not data or "entity" not in data:
        return None
    mention = str(data["entity"]).strip()
    return link_entity(session, mention, query, client)


# ── STEP 4: KG 경로 탐색 ─────────────────────────────────────────────────────
PathStep = tuple[str, str]   # (direction, rel_type)  direction: "out" | "in"

def find_path_1hop(session, src: str, dst: str) -> list[PathStep] | None:
    """1-hop 경로 탐색. 방향 포함."""
    # out: src → dst
    r = session.run("""
        MATCH (a:WikiPage {title:$src})-[e]->(b:WikiPage {title:$dst})
        RETURN type(e) AS rel LIMIT 1
    """, src=src, dst=dst).single()
    if r:
        return [("out", r["rel"])]

    # in: src ← dst
    r = session.run("""
        MATCH (a:WikiPage {title:$src})<-[e]-(b:WikiPage {title:$dst})
        RETURN type(e) AS rel LIMIT 1
    """, src=src, dst=dst).single()
    if r:
        return [("in", r["rel"])]
    return None


def find_path_2hop(session, src: str, dst: str) -> list[PathStep] | None:
    """2-hop 경로 탐색 (방향 모두 시도)."""
    patterns = [
        # (out, out)
        ("MATCH (a:WikiPage {title:$src})-[e1]->(m:WikiPage)-[e2]->(b:WikiPage {title:$dst})"
         " RETURN type(e1) AS r1, type(e2) AS r2 LIMIT 1",
         [("out","r1"),("out","r2")]),
        # (in, in)
        ("MATCH (a:WikiPage {title:$src})<-[e1]-(m:WikiPage)<-[e2]-(b:WikiPage {title:$dst})"
         " RETURN type(e1) AS r1, type(e2) AS r2 LIMIT 1",
         [("in","r1"),("in","r2")]),
        # (out, in)
        ("MATCH (a:WikiPage {title:$src})-[e1]->(m:WikiPage)<-[e2]-(b:WikiPage {title:$dst})"
         " RETURN type(e1) AS r1, type(e2) AS r2 LIMIT 1",
         [("out","r1"),("in","r2")]),
        # (in, out)
        ("MATCH (a:WikiPage {title:$src})<-[e1]-(m:WikiPage)-[e2]->(b:WikiPage {title:$dst})"
         " RETURN type(e1) AS r1, type(e2) AS r2 LIMIT 1",
         [("in","r1"),("out","r2")]),
    ]
    for cypher, dirs in patterns:
        r = session.run(cypher, src=src, dst=dst).single()
        if r:
            return [(d, r[k]) for d, k in dirs]
    return None


def find_path(session, src: str, dst: str, max_hops: int = MAX_HOPS) -> list[PathStep] | None:
    path = find_path_1hop(session, src, dst)
    if path:
        return path
    if max_hops >= 2:
        return find_path_2hop(session, src, dst)
    return None


# ── STEP 5: 경로 정규화 ───────────────────────────────────────────────────────
def normalize_path(path: list[PathStep]) -> str:
    """
    [(\"out\", \"DIRECTED_BY\"), ...] → \"→[DIRECTED_BY]→\"
    direction \"out\": 화살표 →  (src → m → dst)
    direction \"in\" : 화살표 ←  (src ← m ← dst)
    """
    parts = []
    for direction, rel in path:
        if direction == "out":
            parts.append(f"→[{rel}]")
        else:
            parts.append(f"←[{rel}]")
    return "".join(parts)


# ── STEP 5/6: LLM 템플릿 선택 ───────────────────────────────────────────────
def select_template_llm(query: str, templates: list[str],
                        path_pairs: list[tuple[str, str]],
                        client: OpenAI) -> str:
    """
    발견된 경로 템플릿 목록을 LLM에 보여주고 질문에 가장 적합한 것을 선택하게 한다.
    path_pairs: [(answer_candidate, template), ...] — 어떤 후보에서 나온 경로인지 context
    반환: 선택된 template 문자열
    """
    # 중복 제거 후 후보 목록 구성
    unique: list[str] = []
    seen: set[str] = set()
    for t in templates:
        if t not in seen:
            unique.append(t)
            seen.add(t)

    if len(unique) == 1:
        return unique[0]

    pairs_block = "\n".join(
        f"  {ans}  →  {tmpl}" for ans, tmpl in path_pairs
    )
    cands_block = "\n".join(f"  [{i+1}] {t}" for i, t in enumerate(unique))

    system = (
        "한국어 지식그래프(KG) 경로 분석기입니다.\n"
        "질문의 의도에 가장 잘 맞는 KG 경로 템플릿을 선택하세요.\n"
        "경로 기호: →[REL] = head에서 rel 방향으로, ←[REL] = head로 들어오는 방향\n"
        "반드시 번호만 출력하세요 (예: 2)."
    )
    user = (
        f"질문: {query}\n\n"
        f"(답변 후보 → 발견된 경로):\n{pairs_block}\n\n"
        f"경로 템플릿 후보:\n{cands_block}\n\n"
        "가장 적합한 번호를 출력하세요."
    )
    raw = llm(client, system, user, max_tokens=1500)
    m = re.search(r"\d+", raw or "")
    if m:
        idx = int(m.group()) - 1
        if 0 <= idx < len(unique):
            return unique[idx]
    return unique[0]


# ── STEP 7: 템플릿 → Cypher ───────────────────────────────────────────────────
def template_to_cypher(head_title: str, template: str, limit: int = 20) -> str | None:
    """
    경로 템플릿 문자열 + head 노드 → Cypher 쿼리 생성.

    예시:
      template = "←[DIRECTED_BY]"
        → MATCH (h {title:\"...\"})<-[:DIRECTED_BY]-(a) RETURN a ...

      template = "←[FEATURES]→[FEATURES]"
        → MATCH (h)<-[:FEATURES]-(m)-[:FEATURES]->(a) RETURN a ...
    """
    steps = re.findall(r"(←|→)\[([^\]]+)\]", template)
    if not steps:
        return None

    safe = head_title.replace('"', '\\"')
    node_chain = f'(h:WikiPage {{title: "{safe}"}})'
    for i, (arrow, rel) in enumerate(steps):
        var = f"m{i}" if i < len(steps) - 1 else "a"
        rel_s = rel.replace("`", "")
        if arrow == "→":
            node_chain += f"-[:`{rel_s}`]->({var}:WikiPage)"
        else:
            node_chain += f"<-[:`{rel_s}`]-({var}:WikiPage)"

    cypher = (
        f"MATCH {node_chain}\n"
        f"WHERE a <> h\n"
        f"RETURN DISTINCT a.title AS title, a.first_sentence AS sent,\n"
        f"       [l IN labels(a) WHERE l <> 'WikiPage'][0] AS label\n"
        f"LIMIT {limit}"
    )
    return cypher


def execute_cypher(session, cypher: str) -> list[dict]:
    try:
        return session.run(cypher).data()
    except Exception as e:
        return [{"error": str(e)}]


# ── LLM 최종 답변 ────────────────────────────────────────────────────────────
def generate_answer(query: str, results: list[dict], client: OpenAI) -> str:
    context = "\n".join(
        f"- {r['title']} [{r.get('label','?')}]: {r.get('sent','') or ''}"
        for r in results[:10]
    )
    system = "한국어 지식그래프 QA 시스템입니다. 검색 결과를 참고해 질문에 간결히 답하세요."
    user   = f"질문: {query}\n\nKG 검색 결과:\n{context}"
    return llm(client, system, user, max_tokens=3000)


# ── 메인 파이프라인 ───────────────────────────────────────────────────────────
def run(query: str, k: int, client: OpenAI, driver):
    header(f"쿼리: {query}")

    with driver.session() as session:

        # ── STEP 1: 답변 후보 생성 ───────────────────────────────────────────
        print(f"\n{bold(yellow('[ STEP 1 ]'))}  LLM 답변 후보 {k}개 샘플링  (temperature=0.7)")
        rule()
        candidates = generate_answer_candidates(query, k, client)
        for i, c in enumerate(candidates, 1):
            print(f"  {dim(str(i)+'.')}  {bold(c)}")

        # ── STEP 2: Head entity 추출 ─────────────────────────────────────────
        print(f"\n{bold(yellow('[ STEP 2 ]'))}  Head Entity 추출")
        rule()
        head_node = extract_head_entity(session, query, client)
        if head_node:
            print(f"  {green('▶')} {bold(head_node['title'])}  [{cyan(head_node.get('label','?'))}]")
            if head_node.get("sent"):
                print(f"    {dim(head_node['sent'][:80])}")
        else:
            print(f"  {red('(head entity 추출 실패)')}")
            return

        # ── STEP 3: 후보 → KG 엔티티 매칭 ───────────────────────────────────
        print(f"\n{bold(yellow('[ STEP 3 ]'))}  후보 → KG 엔티티 매칭")
        rule()
        linked: list[dict | None] = []
        for i, cand in enumerate(candidates, 1):
            node = link_entity(session, cand, query, client)
            linked.append(node)
            if node:
                status = green("✓")
                info   = f"{bold(node['title'])}  [{cyan(node.get('label','?'))}]"
                print(f"  {status}  {dim(repr(cand)):35}  →  {info}")
            else:
                print(f"  {red('✗')}  {dim(repr(cand)):35}  →  {red('KG 노드 없음')}")

        valid_pairs = [(cand, node) for cand, node
                       in zip(candidates, linked)
                       if node and node["title"] != head_node["title"]]

        if not valid_pairs:
            print(f"\n  {red('유효한 (head, answer) 쌍 없음 — 종료')}")
            return

        # ── STEP 4: 경로 탐색 ────────────────────────────────────────────────
        print(f"\n{bold(yellow('[ STEP 4 ]'))}  KG 경로 탐색  (최대 {MAX_HOPS}-hop)")
        rule()
        paths: list[list[PathStep]] = []
        for cand, node in valid_pairs:
            path = find_path(session, head_node["title"], node["title"])
            src  = head_node["title"]
            dst  = node["title"]
            if path:
                norm = normalize_path(path)
                paths.append(path)
                print(f"  {green('✓')}  {dim(src):20} {bold(norm)} {dim(dst)}")
            else:
                print(f"  {red('✗')}  {dim(src):20}  ↔  {dim(dst)}  {dim('(경로 없음)')}")

        if not paths:
            print(f"\n  {red('경로를 찾지 못했습니다 — 종료')}")
            return

        # ── STEP 5: 경로 정규화 ──────────────────────────────────────────────
        print(f"\n{bold(yellow('[ STEP 5 ]'))}  경로 정규화")
        rule()
        templates  = [normalize_path(p) for p in paths]
        path_pairs = [(cand, normalize_path(p))
                      for (cand, _node), p in zip(valid_pairs, paths)]
        for cand, tmpl in path_pairs:
            print(f"  {magenta(tmpl):30}  {dim(repr(cand))}")

        # ── STEP 6: LLM 템플릿 선택 ──────────────────────────────────────────
        print(f"\n{bold(yellow('[ STEP 6 ]'))}  LLM 템플릿 선택")
        rule()
        best_template = select_template_llm(query, templates, path_pairs, client)
        print(f"  {bold(cyan(best_template))}")

        # ── STEP 7: Cypher 생성 + 실행 ──────────────────────────────────────
        print(f"\n{bold(yellow('[ STEP 7 ]'))}  Cypher 생성 & KG 실행")
        rule()
        cypher = template_to_cypher(head_node["title"], best_template, limit=20)
        if not cypher:
            print(f"  {red('Cypher 생성 실패')}")
            return

        for line in cypher.split("\n"):
            print(f"  {cyan(line)}")
        print()

        results = execute_cypher(session, cypher)

        if results and "error" in results[0]:
            print(f"  {red('KG 실행 오류:')} {results[0]['error']}")
            return

        print(f"  {green(bold(str(len(results))+'건'))} 반환\n")
        for i, r in enumerate(results, 1):
            label = f"[{r.get('label','?')}]"
            sent  = r.get("sent") or ""
            print(f"  {bold(str(i)):>4}.  {bold(r.get('title','?')):<30}  {cyan(label)}")
            if sent:
                wrapped = textwrap.fill(sent[:120], width=60,
                                        initial_indent="         ",
                                        subsequent_indent="         ")
                print(dim(wrapped))

        # ── STEP 8: LLM 최종 답변 ────────────────────────────────────────────
        if results:
            print(f"\n{bold(yellow('[ STEP 8 ]'))}  LLM 최종 답변")
            rule("━", "35")
            answer = generate_answer(query, results, client)
            for line in answer.split("\n"):
                print(f"  {line}")
            rule("━", "35")

    print()


# ── 비-데모용 코어 함수 (search.py 통합용) ────────────────────────────────────
def search_core(query: str, k: int, client: OpenAI, session) -> dict:
    """
    Answer-guided Path Induction의 핵심 로직. 출력 없이 결과만 반환.

    Returns:
        {
          "head":     {"title", "label", "sent"} | None,
          "template": str | None,   # e.g. "←[DIRECTED_BY]"
          "cypher":   str | None,
          "results":  list[dict],   # [{"title","sent","label"}, ...]
          "votes":    Counter,      # template → vote count
          "candidates": list[str],  # LLM 생성 후보
        }
    """
    candidates = generate_answer_candidates(query, k, client)
    head_node  = extract_head_entity(session, query, client)

    if not head_node:
        return dict(head=None, template=None, cypher=None,
                    results=[], votes=Counter(), candidates=candidates)

    linked = [link_entity(session, cand, query, client) for cand in candidates]
    valid_pairs = [
        (cand, node) for cand, node in zip(candidates, linked)
        if node and node["title"] != head_node["title"]
    ]

    if not valid_pairs:
        return dict(head=head_node, template=None, cypher=None,
                    results=[], votes=Counter(), candidates=candidates)

    path_pairs: list[tuple[str, str]] = []  # (cand_text, template)
    paths = []
    for cand, node in valid_pairs:
        path = find_path(session, head_node["title"], node["title"])
        if path:
            paths.append(path)
            path_pairs.append((cand, normalize_path(path)))

    if not paths:
        return dict(head=head_node, template=None, cypher=None,
                    results=[], candidates=candidates)

    templates     = [normalize_path(p) for p in paths]
    best_template = select_template_llm(query, templates, path_pairs, client)
    cypher        = template_to_cypher(head_node["title"], best_template)

    results: list[dict] = []
    if cypher:
        rows = execute_cypher(session, cypher)
        if rows and "error" not in rows[0]:
            results = rows

    return dict(head=head_node, template=best_template, cypher=cypher,
                results=results, candidates=candidates)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Answer-guided Path Induction 검색")
    parser.add_argument("query", nargs="?", help="검색 쿼리")
    parser.add_argument("--k", type=int, default=K_CANDS, help=f"답변 후보 수 (default: {K_CANDS})")
    parser.add_argument("--interactive", "-i", action="store_true")
    args = parser.parse_args()

    client = OpenAI(base_url=LLM_URL, api_key=LLM_KEY)
    driver = GraphDatabase.driver(BOLT_URL, auth=AUTH)

    try:
        if args.interactive or not args.query:
            print(bold(cyan("\nAnswer-guided Path Induction 데모  (종료: q)")))
            while True:
                try:
                    q = input(bold("\n쿼리> ")).strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if q.lower() in ("q", "quit", "exit", ""):
                    break
                run(q, args.k, client, driver)
        else:
            run(args.query, args.k, client, driver)
    finally:
        driver.close()


if __name__ == "__main__":
    main()
