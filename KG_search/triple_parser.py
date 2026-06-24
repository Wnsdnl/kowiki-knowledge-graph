"""
triple_parser.py
Query → (Head, Relation, Tail) 트리플 변환 모듈

Pipeline:
  1. EntityLinker  : NER + BM25/string-match → entity candidates
  2. RelationLinker: GazetteerMatcher(predicate_synonyms) → relation candidates
  3. TripleResolver: LLM → 최종 triple {"head": ..., "relation": ..., "tail": null}

Usage (standalone):
  from triple_parser import TripleParser
  parser = TripleParser(...)
  result = parser.resolve("봉준호가 감독한 영화는?")
  # {"head": "봉준호", "relation": "DIRECTED_BY", "tail": null, "direction": "out"}
"""

from __future__ import annotations

import bisect
import json
import os
import sys
from pathlib import Path
from typing import Optional

PREDICATES_DIR = Path(__file__).parent / "KG" / "predicates"
sys.path.insert(0, str(PREDICATES_DIR))
from predicate_matcher import GazetteerMatcher  # noqa: E402

# ── 상수 ─────────────────────────────────────────────────────────────────────
MAX_ENTITY_CANDS  = 7   # 엔티티 후보 최대 수
MAX_REL_CANDS     = 8   # 관계 후보 최대 수
STR_MATCH_K       = 30  # string match 후보 pool

SYNONYMS_PATH = PREDICATES_DIR / "predicate_synonyms.json"

TRIPLE_SYSTEM = """\
당신은 한국어 지식그래프(KG) 질의 분석기입니다.
주어진 질문을 (Head, Relation, Tail) 트리플로 변환하세요.
- Head, Tail 중 하나는 질문이 묻는 대상이므로 null 로 설정합니다.
- Relation은 반드시 주어진 후보 목록 중 하나를 선택하거나, 가장 가까운 것을 선택합니다.
- Head/Tail은 반드시 주어진 엔티티 후보 목록 중 하나를 선택합니다.
- direction은 "out"(Head→Tail) 또는 "in"(Tail→Head 방향) 을 명시하세요.
반드시 아래 JSON 형식만 출력합니다(설명 없이):
{"head": "...", "relation": "...", "tail": null|"...", "direction": "out"|"in"}
"""

TRIPLE_USER = """\
질문: {query}

엔티티 후보:
{entity_block}

관계 후보:
{relation_block}

위 후보를 참고하여 트리플을 완성하세요. 모르는 쪽은 null로 설정합니다.
"""


# ── EntityLinker ─────────────────────────────────────────────────────────────

class EntityLinker:
    def __init__(
        self,
        sorted_titles: list[str],
        title_set: set[str],
        title2idx: dict[str, int],
        titles: list[str],
        bm25_searchers,   # (s_title, s_sent, s_para) Pyserini searchers
        ner,              # HuggingFace NER pipeline
    ):
        self.sorted_titles = sorted_titles
        self.title_set     = title_set
        self.title2idx     = title2idx
        self.titles        = titles
        self.bm25_searchers = bm25_searchers
        self.ner            = ner

    def _string_match(self, query: str, k: int = STR_MATCH_K) -> list[dict]:
        hits: list[tuple[int, int, str]] = []  # (priority, length, title)
        if query in self.title_set:
            hits.append((0, len(query), query))
        lo = bisect.bisect_left(self.sorted_titles, query)
        hi = bisect.bisect_right(self.sorted_titles, query + "￿")
        for t in self.sorted_titles[lo:hi]:
            if t != query:
                hits.append((1, len(t), t))
        prefix_set = {t for _, _, t in hits}
        for t in self.sorted_titles:
            if len(hits) >= k * 2:
                break
            if query in t and t not in prefix_set:
                hits.append((2, len(t), t))

        results = []
        for priority, _, title in hits[:k]:
            score = 1.0 if priority == 0 else (0.8 if priority == 1 else 0.5)
            results.append({"title": title, "score": score, "method": "str"})
        return results

    def _bm25_search(self, text: str, k: int = 5) -> list[dict]:
        s_title, s_sent, s_para = self.bm25_searchers
        seen: dict[str, float] = {}
        for searcher in (s_title, s_sent, s_para):
            for hit in searcher.search(text, k=k):
                seen[hit.docid] = max(seen.get(hit.docid, 0.0), hit.score)
        results = sorted(seen.items(), key=lambda x: -x[1])
        return [{"title": title, "score": score, "method": "bm25"}
                for title, score in results[:k]]

    def _ner_entities(self, query: str) -> list[tuple[str, str]]:
        try:
            results = self.ner(query)
            return [(r["word"].strip(), r["entity_group"])
                    for r in results if r["score"] > 0.7 and len(r["word"].strip()) > 1]
        except Exception:
            return []

    def _merge(self, lists: list[list[dict]], max_k: int) -> list[dict]:
        seen: dict[str, dict] = {}
        for lst in lists:
            for item in lst:
                t = item["title"]
                if t not in seen or item["score"] > seen[t]["score"]:
                    seen[t] = item
        return sorted(seen.values(), key=lambda x: -x["score"])[:max_k]

    def get_candidates(self, query: str, top_k: int = MAX_ENTITY_CANDS) -> list[dict]:
        """
        반환: [{"title": ..., "label": ..., "score": ..., "method": ...}]
        """
        entities = self._ner_entities(query)

        all_cands: list[list[dict]] = []

        # NER 엔티티별 string match
        for ent_text, ent_type in entities:
            cands = self._string_match(ent_text, k=5)
            for c in cands:
                c["ner_type"] = ent_type
            all_cands.append(cands)

        # 쿼리 전체 BM25
        all_cands.append(self._bm25_search(query, k=5))

        # 쿼리 전체 string match (짧은 쿼리 보조)
        if len(query) <= 20:
            all_cands.append(self._string_match(query, k=5))

        merged = self._merge(all_cands, max_k=top_k * 3)

        # KG에 실제 존재하는 것만, label 보강
        final = []
        for item in merged:
            if item["title"] in self.title_set:
                final.append(item)
                if len(final) >= top_k:
                    break

        return final


# ── RelationLinker ────────────────────────────────────────────────────────────

class RelationLinker:
    def __init__(self, synonyms_path: str | Path = SYNONYMS_PATH):
        self.matcher = GazetteerMatcher(synonyms_path)

    def get_candidates(self, query: str, top_k: int = MAX_REL_CANDS) -> list[dict]:
        """
        반환: [{"relation": ..., "surface": ..., "score": float}]
        """
        matches = self.matcher.find_all_matches(query)

        seen: dict[str, float] = {}
        surface_map: dict[str, str] = {}
        for m in matches:
            for rel in m["all_predicates"]:
                length_score = (m["end"] - m["start"]) / max(len(query), 1)
                if rel not in seen or length_score > seen[rel]:
                    seen[rel] = length_score
                    surface_map[rel] = m["surface"]

        results = sorted(seen.items(), key=lambda x: -x[1])
        return [
            {"relation": rel, "surface": surface_map[rel], "score": score}
            for rel, score in results[:top_k]
        ]


# ── TripleResolver ────────────────────────────────────────────────────────────

class TripleResolver:
    def __init__(self, llm, model_name: str):
        self.llm   = llm
        self.model = model_name

    def resolve(
        self,
        query: str,
        entity_cands: list[dict],
        rel_cands: list[dict],
    ) -> dict:
        """
        반환: {"head": str|None, "relation": str|None, "tail": str|None, "direction": "out"|"in"}
        """
        entity_block = "\n".join(
            f"  - {c['title']}  (score={c['score']:.2f}, method={c['method']})"
            for c in entity_cands
        ) or "  (없음)"

        relation_block = "\n".join(
            f"  - {c['relation']}  (surface=\"{c['surface']}\", score={c['score']:.2f})"
            for c in rel_cands
        ) or "  (없음)"

        user_msg = TRIPLE_USER.format(
            query=query,
            entity_block=entity_block,
            relation_block=relation_block,
        )

        import re as _re

        def _extract_json(text):
            if not text:
                return None
            m = _re.search(r"```(?:json)?\s*(\{[\s\S]+?\})\s*```", text)
            if m:
                try:
                    return json.loads(m.group(1))
                except Exception:
                    pass
            m = _re.search(r"(\{[\s\S]+\})", text)
            if m:
                try:
                    return json.loads(m.group(1))
                except Exception:
                    pass
            return None

        try:
            resp = self.llm.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": TRIPLE_SYSTEM},
                    {"role": "user",   "content": user_msg},
                ],
                max_tokens=2000,
                temperature=0.0,
            )
            raw   = (resp.choices[0].message.content or "").strip()
            triple = _extract_json(raw) or {}
            return {
                "head":      triple.get("head"),
                "relation":  triple.get("relation"),
                "tail":      triple.get("tail"),
                "direction": triple.get("direction", "out"),
            }
        except Exception as e:
            return {"head": None, "relation": None, "tail": None, "direction": "out",
                    "error": str(e)}


# ── TripleParser (통합) ───────────────────────────────────────────────────────

class TripleParser:
    def __init__(
        self,
        sorted_titles: list[str],
        title_set: set[str],
        title2idx: dict[str, int],
        titles: list[str],
        bm25_searchers,
        ner,
        llm,
        llm_model: str,
        synonyms_path: str | Path = SYNONYMS_PATH,
    ):
        self.entity_linker   = EntityLinker(
            sorted_titles, title_set, title2idx, titles, bm25_searchers, ner
        )
        self.relation_linker = RelationLinker(synonyms_path)
        self.resolver        = TripleResolver(llm, llm_model)

    def parse(
        self,
        query: str,
        max_entity_cands: int = MAX_ENTITY_CANDS,
        max_rel_cands:    int = MAX_REL_CANDS,
        verbose:          bool = False,
    ) -> dict:
        """
        query → {
            "head": str|None,
            "relation": str|None,
            "tail": str|None,
            "direction": "out"|"in",
            "entity_candidates": [...],
            "relation_candidates": [...],
        }
        """
        entity_cands = self.entity_linker.get_candidates(query, top_k=max_entity_cands)
        rel_cands    = self.relation_linker.get_candidates(query, top_k=max_rel_cands)

        if verbose:
            print(f"\n[TripleParser] query: {query!r}")
            print(f"  엔티티 후보 ({len(entity_cands)}):")
            for c in entity_cands:
                print(f"    {c['title']}  score={c['score']:.2f}  method={c['method']}")
            print(f"  관계 후보 ({len(rel_cands)}):")
            for c in rel_cands:
                print(f"    {c['relation']}  surface={c['surface']!r}  score={c['score']:.2f}")

        triple = self.resolver.resolve(query, entity_cands, rel_cands)
        triple["entity_candidates"]   = entity_cands
        triple["relation_candidates"] = rel_cands
        return triple


# ── KG Cypher 실행 ────────────────────────────────────────────────────────────

def execute_triple(driver, triple: dict, limit: int = 20) -> list[dict]:
    """
    triple {"head", "relation", "tail", "direction"} → Memgraph 결과 목록
    null 인 쪽이 반환 대상.
    """
    head     = triple.get("head")
    relation = triple.get("relation")
    tail     = triple.get("tail")
    direction = triple.get("direction", "out")

    if not relation:
        return []

    rel_safe = relation.replace("`", "")

    with driver.session() as s:
        if head is not None and tail is None:
            if direction == "out":
                cypher = f"""
                    MATCH (h:WikiPage {{title: $h}})-[:`{rel_safe}`]->(t:WikiPage)
                    RETURN t.title AS title, t.first_sentence AS sent,
                           [l IN labels(t) WHERE l <> 'WikiPage'][0] AS label
                    LIMIT {limit}
                """
            else:
                cypher = f"""
                    MATCH (h:WikiPage {{title: $h}})<-[:`{rel_safe}`]-(t:WikiPage)
                    RETURN t.title AS title, t.first_sentence AS sent,
                           [l IN labels(t) WHERE l <> 'WikiPage'][0] AS label
                    LIMIT {limit}
                """
            rows = s.run(cypher, h=head).data()

        elif tail is not None and head is None:
            if direction == "out":
                cypher = f"""
                    MATCH (h:WikiPage)-[:`{rel_safe}`]->(t:WikiPage {{title: $t}})
                    RETURN h.title AS title, h.first_sentence AS sent,
                           [l IN labels(h) WHERE l <> 'WikiPage'][0] AS label
                    LIMIT {limit}
                """
            else:
                cypher = f"""
                    MATCH (h:WikiPage)-[:`{rel_safe}`]->(t:WikiPage {{title: $t}})
                    RETURN h.title AS title, h.first_sentence AS sent,
                           [l IN labels(h) WHERE l <> 'WikiPage'][0] AS label
                    LIMIT {limit}
                """
            rows = s.run(cypher, t=tail).data()

        else:
            return []

    return [r for r in rows if r.get("title")]
