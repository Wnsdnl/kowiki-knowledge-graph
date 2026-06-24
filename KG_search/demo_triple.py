"""
Triple Parser 단계별 실행 데모
LLM + Memgraph만 사용 (Faiss/NER 모델 로딩 없음 → 빠른 실행)

Usage:
  python demo_triple.py "봉준호가 감독한 영화는?"
  python demo_triple.py --interactive
"""

import argparse
import json
import os
import sys
import textwrap
from pathlib import Path

from neo4j import GraphDatabase
from openai import OpenAI

LLM_URL   = "http://localhost:8002/v1"
LLM_MODEL = "openai/gpt-oss-120b"
LLM_KEY   = "token"
BOLT_URL  = "bolt://localhost:7687"
AUTH      = ("", "")

BASE_DIR  = Path(__file__).parent
sys.path.insert(0, str(BASE_DIR))

from triple_parser import RelationLinker, execute_triple

# ── 색상 출력 헬퍼 ────────────────────────────────────────────────────────────
def C(text, code): return f"\033[{code}m{text}\033[0m"
def bold(t):   return C(t, "1")
def cyan(t):   return C(t, "36")
def yellow(t): return C(t, "33")
def green(t):  return C(t, "32")
def magenta(t):return C(t, "35")
def red(t):    return C(t, "31")
def dim(t):    return C(t, "2")
def blue(t):   return C(t, "34")

W = 72

def rule(char="─", color="2"): print(C(char * W, color))
def header(title): rule("━", "36"); print(bold(cyan(f"  {title}"))); rule("━", "36")


# ── Memgraph 단순 BM25 (Pyserini 없이) ───────────────────────────────────────
def memgraph_title_search(session, keyword: str, k: int = 7) -> list[dict]:
    """title에 keyword 포함하는 노드 반환 (Memgraph 문자열 검색)."""
    rows = session.run("""
        MATCH (n:WikiPage)
        WHERE n.title CONTAINS $kw
        RETURN n.title AS title,
               [l IN labels(n) WHERE l <> 'WikiPage'][0] AS label,
               n.first_sentence AS sent
        LIMIT $k
    """, kw=keyword, k=k).data()
    return rows


def get_entity_candidates_simple(session, query: str, ner_entities: list) -> list[dict]:
    """NER 없이 간단한 Memgraph 문자열 검색으로 엔티티 후보 수집."""
    seen: dict[str, dict] = {}

    # NER 엔티티별 검색
    for ent_text, ent_type in ner_entities:
        rows = memgraph_title_search(session, ent_text, k=5)
        for r in rows:
            t = r["title"]
            if t not in seen:
                r["score"]  = 1.0 if t == ent_text else 0.8
                r["method"] = f"ner({ent_type})"
                seen[t] = r

    # 쿼리 내 주요 명사 추정 (2글자 이상 연속 한글)
    import re
    nouns = re.findall(r'[가-힣]{2,}', query)
    # 조사·어미 제거 휴리스틱: 마지막 1글자 strip 후 재시도
    candidates_to_try = list(dict.fromkeys(nouns))  # dedupe
    for noun in candidates_to_try[:6]:
        rows = memgraph_title_search(session, noun, k=3)
        for r in rows:
            t = r["title"]
            if t not in seen:
                r["score"]  = 0.6
                r["method"] = f"str({noun!r})"
                seen[t] = r

    return sorted(seen.values(), key=lambda x: -x["score"])[:7]


# ── LLM 기반 NER (간단) ───────────────────────────────────────────────────────
def _extract_json(text: str):
    """텍스트에서 JSON 블록 추출."""
    import re
    if text is None:
        return None
    # ```json ... ``` 코드블록
    m = re.search(r"```(?:json)?\s*(\{[\s\S]+?\}|\[[\s\S]+?\])\s*```", text)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            pass
    # 가장 바깥 { } 또는 [ ]
    for pattern in (r"(\{[\s\S]+\})", r"(\[[\s\S]+\])"):
        m = re.search(pattern, text)
        if m:
            try:
                return json.loads(m.group(1))
            except Exception:
                pass
    return None


def llm_ner(query: str, llm: OpenAI) -> list[tuple[str, str]]:
    """LLM으로 간단한 NER 수행."""
    system = ('한국어 문장에서 고유명사(인물, 작품, 장소, 단체 등)를 추출하세요.\n'
              '반드시 다음 JSON만 출력: {"entities":[{"text":"...","type":"..."}]}')
    resp = llm.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": query},
        ],
        max_tokens=1500,
        temperature=0.0,
    )
    raw = (resp.choices[0].message.content or "").strip()
    data = _extract_json(raw)
    if not data:
        return []
    if isinstance(data, list):
        return [(d["text"], d.get("type", "Entity")) for d in data if "text" in d]
    for v in data.values():
        if isinstance(v, list):
            return [(d["text"], d.get("type", "Entity")) for d in v if "text" in d]
    return []


# ── LLM Triple Resolver ───────────────────────────────────────────────────────
TRIPLE_SYSTEM = """\
당신은 한국어 지식그래프(KG) 질의 분석기입니다.
주어진 질문을 (Head, Relation, Tail) 트리플로 변환하세요.
- Head, Tail 중 하나는 질문이 묻는 대상이므로 null 로 설정합니다.
- Relation은 반드시 주어진 후보 목록 중 하나를 선택하거나, 가장 가까운 것을 선택합니다.
- Head/Tail은 반드시 주어진 엔티티 후보 목록 중 하나를 선택합니다.
- direction: "out"이면 (Head)-[Rel]->(Tail), "in"이면 (Head)<-[Rel]-(Tail)
반드시 아래 JSON 형식만 출력합니다(설명 없이):
{"head": "...", "relation": "...", "tail": null, "direction": "out"|"in"}
"""

TRIPLE_USER = """\
질문: {query}

엔티티 후보 (KG에 실제 존재하는 노드):
{entity_block}

관계 후보 (KG relation type):
{relation_block}

위 후보를 참고하여 트리플을 완성하세요. 질문의 답(모르는 쪽)은 null로 설정합니다.
"""


def resolve_triple(query, entity_cands, rel_cands, llm):
    entity_block = "\n".join(
        f"  [{i+1}] {c['title']}  (label={c.get('label','?')}, score={c['score']:.2f}, method={c['method']})"
        for i, c in enumerate(entity_cands)
    ) or "  (없음)"

    relation_block = "\n".join(
        f"  [{i+1}] {c['relation']}  (surface={c['surface']!r}, score={c['score']:.2f})"
        for i, c in enumerate(rel_cands)
    ) or "  (없음)"

    user_msg = TRIPLE_USER.format(
        query=query,
        entity_block=entity_block,
        relation_block=relation_block,
    )

    resp = llm.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": TRIPLE_SYSTEM},
            {"role": "user",   "content": user_msg},
        ],
        max_tokens=2000,
        temperature=0.0,
    )
    raw = (resp.choices[0].message.content or "").strip()
    data = _extract_json(raw)
    if data and isinstance(data, dict):
        return data
    return {"head": None, "relation": None, "tail": None, "direction": "out"}


# ── LLM 최종 답변 ────────────────────────────────────────────────────────────
def generate_answer(query, kg_results, llm):
    context = "\n".join(
        f"- {r['title']} [{r.get('label','?')}]: {r.get('sent','') or ''}"
        for r in kg_results[:10]
    )
    resp = llm.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content":
             "한국어 지식그래프 기반 QA 시스템입니다. 검색 결과를 참고해 질문에 간결하게 답하세요."},
            {"role": "user", "content": f"질문: {query}\n\nKG 검색 결과:\n{context}"},
        ],
        max_tokens=3000,
        temperature=0.2,
    )
    return resp.choices[0].message.content.strip()


# ── 메인 파이프라인 ───────────────────────────────────────────────────────────
def run_pipeline(query: str, llm: OpenAI, driver):
    header(f"쿼리: {query}")

    with driver.session() as session:

        # ── STEP 1: LLM NER ──────────────────────────────────────────────────
        print(f"\n{bold(yellow('[ STEP 1 ]'))}  LLM NER — 고유명사 추출")
        rule()
        ner_entities = llm_ner(query, llm)
        if ner_entities:
            for text, etype in ner_entities:
                print(f"  {green('▶')} {bold(text)}  ({dim(etype)})")
        else:
            print(f"  {dim('(감지된 고유명사 없음)')}")

        # ── STEP 2: Entity Candidates ─────────────────────────────────────────
        print(f"\n{bold(yellow('[ STEP 2 ]'))}  Entity Linking — KG 노드 후보 수집")
        rule()
        entity_cands = get_entity_candidates_simple(session, query, ner_entities)
        if entity_cands:
            for c in entity_cands:
                bar_w = int(c['score'] * 20)
                bar   = green("█" * bar_w) + dim("░" * (20 - bar_w))
                label = f"[{c.get('label','?')}]"
                print(f"  {bar}  {bold(c['title']):30}  {cyan(label):18}  {dim(c['method'])}")
        else:
            print(f"  {red('(KG 후보 없음)')}")

        # ── STEP 3: Relation Candidates ───────────────────────────────────────
        print(f"\n{bold(yellow('[ STEP 3 ]'))}  Relation Linking — 관계 타입 후보")
        rule()
        rel_linker = RelationLinker()
        rel_cands  = rel_linker.get_candidates(query, top_k=8)
        if rel_cands:
            for c in rel_cands:
                bar_w = int(c['score'] * 20)
                bar   = blue("█" * bar_w) + dim("░" * (20 - bar_w))
                print(f"  {bar}  {bold(c['relation']):28}  surface={magenta(repr(c['surface'])):20}  score={c['score']:.2f}")
        else:
            print(f"  {red('(관계 후보 없음)')}")

        # ── STEP 4: LLM Triple Resolution ─────────────────────────────────────
        print(f"\n{bold(yellow('[ STEP 4 ]'))}  LLM Triple 확정")
        rule()
        triple = resolve_triple(query, entity_cands, rel_cands, llm)

        head      = triple.get("head")
        relation  = triple.get("relation")
        tail      = triple.get("tail")
        direction = triple.get("direction", "out")
        arrow     = "→" if direction == "out" else "←"
        unknown   = tail if head else head

        print(f"\n  {dim('Head')}  :  {bold(green(head or '?'))}")
        print(f"  {dim('Rel ')}  :  {bold(cyan(relation or '?'))}")
        print(f"  {dim('Tail')}  :  {bold(green(tail or '?'))}")
        print(f"  {dim('방향')}  :  ({head or '?'})  [{relation or '?'}]  {arrow}  ({tail or '?'})")
        print(f"\n  {dim('→ 미지수(답): ')} {bold(magenta('null  =  ' + ('tail' if tail is None else 'head')))}")

        # ── STEP 5: Cypher 생성 ───────────────────────────────────────────────
        print(f"\n{bold(yellow('[ STEP 5 ]'))}  Cypher 쿼리 생성")
        rule()

        rel_safe = (relation or "").replace("`", "")
        if head and not tail:
            if direction == "out":
                cypher = f'MATCH (h:WikiPage {{title: "{head}"}})-[:`{rel_safe}`]->(t:WikiPage)\nRETURN t.title, t.first_sentence, labels(t)'
            else:
                cypher = f'MATCH (h:WikiPage {{title: "{head}"}})<-[:`{rel_safe}`]-(t:WikiPage)\nRETURN t.title, t.first_sentence, labels(t)'
        elif tail and not head:
            cypher = f'MATCH (h:WikiPage)-[:`{rel_safe}`]->(t:WikiPage {{title: "{tail}"}})\nRETURN h.title, h.first_sentence, labels(h)'
        else:
            cypher = "(트리플 불완전 — Cypher 생성 불가)"

        for line in cypher.split("\n"):
            print(f"  {cyan(line)}")

        # ── STEP 6: KG 실행 ───────────────────────────────────────────────────
        print(f"\n{bold(yellow('[ STEP 6 ]'))}  KG 실행 결과")
        rule()

        if relation and (head or tail):
            kg_results = execute_triple(driver, triple, limit=15)
        else:
            kg_results = []

        if kg_results:
            print(f"  {green(bold(str(len(kg_results)) + '건'))} 반환\n")
            for i, r in enumerate(kg_results, 1):
                label = f"[{r.get('label','?')}]"
                sent  = r.get("sent") or ""
                print(f"  {bold(str(i)):>4}.  {bold(r['title']):<30}  {cyan(label)}")
                if sent:
                    wrapped = textwrap.fill(sent, width=60,
                                            initial_indent="         ",
                                            subsequent_indent="         ")
                    print(dim(wrapped))
        else:
            print(f"  {red('결과 없음')}  — 트리플 미완성 또는 KG에 해당 관계 없음")

        # ── STEP 7: LLM 최종 답변 ─────────────────────────────────────────────
        if kg_results:
            print(f"\n{bold(yellow('[ STEP 7 ]'))}  LLM 최종 답변")
            rule("━", "35")
            answer = generate_answer(query, kg_results, llm)
            for line in answer.split("\n"):
                print(f"  {line}")
            rule("━", "35")

        print()


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Triple Parser 단계별 데모")
    parser.add_argument("query", nargs="?", help="검색 쿼리")
    parser.add_argument("--interactive", "-i", action="store_true")
    args = parser.parse_args()

    llm    = OpenAI(base_url=LLM_URL, api_key=LLM_KEY)
    driver = GraphDatabase.driver(BOLT_URL, auth=AUTH)

    try:
        if args.interactive or not args.query:
            print(bold(cyan("\nTriple Parser 데모  (종료: q)")))
            while True:
                try:
                    q = input(bold("\n쿼리> ")).strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if q.lower() in ("q", "quit", "exit", ""):
                    break
                run_pipeline(q, llm, driver)
        else:
            run_pipeline(args.query, llm, driver)
    finally:
        driver.close()


if __name__ == "__main__":
    main()
