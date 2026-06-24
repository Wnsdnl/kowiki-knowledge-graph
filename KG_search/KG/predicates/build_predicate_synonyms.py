import json
import re
import sys
from collections import defaultdict
from omegaconf import OmegaConf
from async_vllm_client import AsyncVLLMClient, GPT_STOP_TOKENS

PREDICATE_FILE = "Predicate_lists.json"
TRIPLE_SAMPLES_FILE = "predicate_triple_samples.json"
OUTPUT_FILE = "predicate_synonyms.json"
MAX_EXAMPLES = 3

SYSTEM_PROMPT = (
    """You are an expert in knowledge graphs, natural language processing, and linguistics for Korean and English.
    Your task is to build a gazetteer dictionary by extracting distinct synonyms and surface-form variants for given KG relation predicates.
    Crucially, you must focus on lexical diversity. Provide conceptually equivalent words, not just the original word with added prepositions, suffixes, or verbs (e.g., If the predicate is "시군구", output "지자체", "행정구역" instead of "시군구에 있는").
    Always respond with ONLY a valid JSON object — no explanation, no markdown formatting (like ```json)."""
)

USER_TEMPLATE = (
    """Given the knowledge graph predicate "{predicate}", list the top 5 to 10 highly distinct synonyms, paraphrases, and surface-form variants (in both Korean and English) that might appear in natural language text to express this relation.

    Constraints:
    1. Include lowercased, spaced, and natural-language forms.
    2. DO NOT include forms that simply append suffixes, particles, or common verbs to the exact "{predicate}" string. We need alternative vocabulary.

    Examples:
    {examples}

    Output ONLY a JSON object strictly in this format: {{"synonyms": ["term1", "term2", ...]}}"""
)


def load_predicates(path: str) -> list[str]:
    predicates = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                predicates.append(json.loads(line)["edge_types"])
    return predicates


def load_triple_samples(path: str, max_per_predicate: int = MAX_EXAMPLES) -> dict[str, list[tuple[str, str]]]:
    samples: dict[str, list[tuple[str, str]]] = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                triple = json.loads(line)
                label = triple["Predicate"]["label"]
                if len(samples[label]) >= max_per_predicate:
                    continue
                subj = triple["Subject"].get("properties", {}).get("title", "")
                obj = triple["Object"].get("properties", {}).get("title", "")
                if subj and obj:
                    samples[label].append((subj, obj))
            except (KeyError, json.JSONDecodeError):
                continue
    return dict(samples)


def format_examples(examples: list[tuple[str, str]], predicate: str) -> str:
    if not examples:
        return ""
    lines = [f"  - ({subj}) --[{predicate}]--> ({obj})" for subj, obj in examples]
    return "Example triples using this predicate:\n" + "\n".join(lines) + "\n"


def main():
    predicates = load_predicates(PREDICATE_FILE)
    print(f"Loaded {len(predicates)} predicates.")

    triple_samples = load_triple_samples(TRIPLE_SAMPLES_FILE)
    print(f"Loaded triple samples for {len(triple_samples)} predicates.")

    cfg = OmegaConf.create({
        "api_url": "http://localhost:18001/v1/chat/completions",
        "model_name": "openai/gpt-oss-120b",
        "stop": GPT_STOP_TOKENS,
        "concurrency_limit": 64,
    })

    client = AsyncVLLMClient(cfg)
    inputs = [
        {
            "predicate": p,
            "examples": format_examples(triple_samples.get(p, []), p),
        }
        for p in predicates
    ]

    responses = client.run(
        inputs,
        system_prompt=SYSTEM_PROMPT,
        user_template=USER_TEMPLATE,
        max_tokens=4096,
        temperature=0.0,
        response_format={"type": "json_object"},
        show_progress=True,
    )

    result = {}
    parse_errors = 0
    for predicate, response in zip(predicates, responses):
        if response.startswith("[Error") or response.startswith("[Exception"):
            print(f"[WARN] API error for '{predicate}': {response}", file=sys.stderr)
            result[predicate] = [predicate]
            parse_errors += 1
            continue

        try:
            data = json.loads(response)
            synonyms = data.get("synonyms", [])
            if not isinstance(synonyms, list):
                raise ValueError("'synonyms' is not a list")
            # Ensure canonical predicate is always included
            if predicate not in synonyms:
                synonyms.insert(0, predicate)
            result[predicate] = synonyms
        except (json.JSONDecodeError, ValueError) as e:
            # Partial JSON rescue: extract complete quoted strings from truncated response
            rescued = re.findall(r'"((?:[^"\\]|\\.)+)"', response)
            rescued = [s for s in rescued if s != "synonyms"]
            if rescued:
                print(f"[WARN] Truncated JSON for '{predicate}', rescued {len(rescued)} terms | {e}", file=sys.stderr)
                if predicate not in rescued:
                    rescued.insert(0, predicate)
                result[predicate] = rescued
            else:
                print(f"[WARN] Parse error for '{predicate}': {e} | response: {response[:200]}", file=sys.stderr)
                result[predicate] = [predicate]
            parse_errors += 1

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"\nSaved {len(result)} entries to '{OUTPUT_FILE}'. Parse errors: {parse_errors}/{len(predicates)}")


if __name__ == "__main__":
    main()
