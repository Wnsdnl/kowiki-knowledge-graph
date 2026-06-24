"""
predicate_matcher.py
Trie-based Gazetteer matcher for Korean KG predicates.

Loads predicate_synonyms.json and builds a character-level Trie so that
any query text can be scanned for predicate surface forms (Korean + English).
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

DEFAULT_SYNONYMS_PATH = Path(__file__).parent / "predicate_synonyms.json"
MIN_COVERAGE_THRESHOLD: float = 0.5


# ──────────────────────────────────────────────────────────────────────────────
# TrieNode
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class TrieNode:
    children: dict[str, "TrieNode"] = field(default_factory=dict)
    is_end: bool = False
    # Multiple predicates may share the same surface form (e.g. "belongs to" → 13 predicates)
    predicates: list[str] = field(default_factory=list)


# ──────────────────────────────────────────────────────────────────────────────
# PredicateTrie
# ──────────────────────────────────────────────────────────────────────────────

class PredicateTrie:
    def __init__(self) -> None:
        self.root = TrieNode()

    @staticmethod
    def _normalize(text: str) -> str:
        """Lowercase and collapse consecutive whitespace to a single space."""
        return re.sub(r"[ \t]+", " ", text.lower()).strip()

    @staticmethod
    def _requires_boundary_check(surface: str) -> bool:
        """Return True only for ASCII-alphabetic (+ space) surfaces.

        Korean characters and canonical names with underscores bypass boundary
        checking because Korean text has no reliable word delimiters, and
        underscores make a surface non-ASCII-alpha anyway.
        """
        return all(c == " " or (c.isascii() and c.isalpha()) for c in surface)

    @staticmethod
    def _is_word_boundary(text: str, start: int, end: int) -> bool:
        """Check that the match at [start, end) is surrounded by non-word characters."""
        left_ok = start == 0 or not (text[start - 1].isalnum() or text[start - 1] == "_")
        right_ok = end == len(text) or not (text[end].isalnum() or text[end] == "_")
        return left_ok and right_ok

    def insert(self, surface: str, predicate: str) -> None:
        normalized = self._normalize(surface)
        if not normalized:
            return
        node = self.root
        for ch in normalized:
            if ch not in node.children:
                node.children[ch] = TrieNode()
            node = node.children[ch]
        node.is_end = True
        if predicate not in node.predicates:
            node.predicates.append(predicate)

    def search_all(self, text: str) -> list[dict]:
        """Sliding-window greedy longest-match scan over normalized text.

        Returns non-overlapping matches ordered by position.
        """
        normalized = self._normalize(text)
        n = len(normalized)
        results: list[dict] = []
        pos = 0

        while pos < n:
            node = self.root
            last_match_end = -1
            last_match_preds: list[str] = []

            j = pos
            while j < n:
                ch = normalized[j]
                if ch not in node.children:
                    break
                node = node.children[ch]
                j += 1
                if node.is_end:
                    surface_candidate = normalized[pos:j]
                    if (
                        not self._requires_boundary_check(surface_candidate)
                        or self._is_word_boundary(normalized, pos, j)
                    ):
                        last_match_end = j
                        last_match_preds = list(node.predicates)
                    # Continue to find a longer match

            if last_match_end != -1:
                results.append(
                    {
                        "start": pos,
                        "end": last_match_end,
                        "surface": normalized[pos:last_match_end],
                        "predicate": last_match_preds[0],
                        "all_predicates": last_match_preds,
                    }
                )
                pos = last_match_end
            else:
                pos += 1

        return results


# ──────────────────────────────────────────────────────────────────────────────
# GazetteerMatcher
# ──────────────────────────────────────────────────────────────────────────────

class GazetteerMatcher:
    """Load predicate_synonyms.json, build a Trie, and expose match APIs."""

    def __init__(
        self,
        synonyms_path: str | Path = DEFAULT_SYNONYMS_PATH,
        min_coverage: float = MIN_COVERAGE_THRESHOLD,
    ) -> None:
        self._min_coverage = min_coverage
        self._synonyms: dict[str, list[str]] = {}
        # normalized surface → [predicates] for O(1) exact lookup
        self._surface_to_preds: dict[str, list[str]] = {}
        self._trie = PredicateTrie()
        self._load_and_build(Path(synonyms_path))

    def _load_and_build(self, path: Path) -> None:
        with open(path, encoding="utf-8") as f:
            raw: dict[str, list[str]] = json.load(f)

        self._synonyms = raw
        for predicate, synonym_list in raw.items():
            for surface in synonym_list:
                norm = PredicateTrie._normalize(surface)
                if not norm:
                    continue
                self._trie.insert(surface, predicate)
                if norm not in self._surface_to_preds:
                    self._surface_to_preds[norm] = []
                if predicate not in self._surface_to_preds[norm]:
                    self._surface_to_preds[norm].append(predicate)

        total_syns = sum(len(v) for v in raw.values())
        print(
            f"[GazetteerMatcher] Loaded {len(raw)} predicates, {total_syns} synonyms",
            file=sys.stderr,
        )

    def find_all_matches(self, query: str) -> list[dict]:
        """Find all non-overlapping predicate mentions in *query*.

        Returns a list of dicts with keys:
          start, end, surface, predicate, all_predicates
        """
        return self._trie.search_all(query)

    def find_best_match(self, query: str) -> Optional[str]:
        """Return the canonical predicate for a short relation phrase.

        Strategy:
          1. Exact lookup in the flat surface→predicate table (O(1)).
          2. Fall back to scanning: pick the longest match that covers
             at least *min_coverage* of the normalized query.
        """
        norm = PredicateTrie._normalize(query)
        if norm in self._surface_to_preds:
            return self._surface_to_preds[norm][0]

        matches = self.find_all_matches(query)
        if not matches:
            return None

        best = max(matches, key=lambda m: m["end"] - m["start"])
        coverage = (best["end"] - best["start"]) / max(len(norm), 1)
        if coverage >= self._min_coverage:
            return best["predicate"]
        return None

    def get_candidates(self, surface: str) -> list[str]:
        """Return all predicates that map to this surface form."""
        norm = PredicateTrie._normalize(surface)
        return list(self._surface_to_preds.get(norm, []))


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Gazetteer predicate matcher")
    parser.add_argument(
        "--synonyms",
        default=str(DEFAULT_SYNONYMS_PATH),
        help="Path to predicate_synonyms.json",
    )
    parser.add_argument(
        "--min-coverage",
        type=float,
        default=MIN_COVERAGE_THRESHOLD,
        help="Minimum coverage threshold for find_best_match (default: 0.5)",
    )
    parser.add_argument("query", nargs="?", help="Query string to match")
    args = parser.parse_args()

    matcher = GazetteerMatcher(args.synonyms, min_coverage=args.min_coverage)

    if args.query:
        result = {
            "matches": matcher.find_all_matches(args.query),
            "best": matcher.find_best_match(args.query),
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        # REPL mode: one query per line from stdin
        for line in sys.stdin:
            line = line.rstrip("\n")
            if line:
                print(matcher.find_best_match(line))
