"""
Wikipedia 각 페이지의 첫 문단 / 첫 문장을 추출해
Memgraph 노드의 first_paragraph, first_sentence 프로퍼티로 업데이트.
"""

import os
import xml.etree.ElementTree as ET
import re
import csv
from collections import defaultdict
from neo4j import GraphDatabase

# ── 설정 ─────────────────────────────────────────────────────────────────────
_KG_DIR   = os.path.dirname(os.path.abspath(__file__))
XML_PATH  = os.path.join(_KG_DIR, "dump", "kowiki-20250901-pages-articles-multistream.xml")
NODES_CSV = os.path.join(_KG_DIR, "out", "nodes.csv")
BOLT_URL  = "bolt://localhost:7687"
AUTH      = ("", "")
BATCH     = 500

NS = "{http://www.mediawiki.org/xml/export-0.11/}"

# ── wikitext 클린업 ───────────────────────────────────────────────────────────

def remove_templates(text: str) -> str:
    """{{ }} 블록을 재귀적으로 제거 (중첩 지원)."""
    result = []
    depth = 0
    i = 0
    while i < len(text):
        if text[i:i+2] == '{{':
            depth += 1
            i += 2
        elif text[i:i+2] == '}}':
            depth = max(0, depth - 1)
            i += 2
        elif depth == 0:
            result.append(text[i])
            i += 1
        else:
            i += 1
    return ''.join(result)


def clean_wikitext(text: str) -> str:
    """wikitext → 순수 텍스트."""
    # 파일/이미지 링크 제거
    text = re.sub(r'\[\[(?:파일|File|Image|그림):[^\]]+\]\]', '', text, flags=re.IGNORECASE)
    # [[링크|표시]] → 표시
    text = re.sub(r'\[\[[^\]|]+\|([^\]]+)\]\]', r'\1', text)
    # [[링크]] → 링크
    text = re.sub(r'\[\[([^\]]+)\]\]', r'\1', text)
    # 외부 링크 [URL 텍스트] → 텍스트
    text = re.sub(r'\[https?://\S+\s+([^\]]+)\]', r'\1', text)
    text = re.sub(r'\[https?://\S+\]', '', text)
    # HTML 태그
    text = re.sub(r'<[^>]+>', '', text)
    # 볼드/이탤릭
    text = re.sub(r"'{2,3}", '', text)
    # 남은 템플릿 잔재
    text = re.sub(r'\{\{[^}]*\}\}', '', text)
    # ref 각주
    text = re.sub(r'<ref[^/]*/?>.*?</ref>', '', text, flags=re.DOTALL)
    text = re.sub(r'<ref[^/]*/?>', '', text)
    # 특수문자
    text = re.sub(r'&\w+;', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def extract_first_paragraph(wikitext: str) -> str:
    """infobox 이후 첫 산문 문단 추출."""
    # 인포박스/앞부분 블록 템플릿 제거
    text = remove_templates(wikitext)

    # 섹션 헤딩 이전 텍스트만 사용
    heading = re.search(r'\n==', text)
    if heading:
        text = text[:heading.start()]

    # 줄 단위 처리
    paragraph_lines = []
    in_paragraph = False

    for line in text.split('\n'):
        line = line.strip()

        # 빈 줄: 문단 구분
        if not line:
            if in_paragraph and paragraph_lines:
                break  # 첫 문단 끝
            continue

        # 위키마크업 헤더·목록·표 건너뜀
        if re.match(r'^[=*#|!{<\[]', line):
            if in_paragraph:
                break
            continue

        # 너무 짧은 줄(링크 잔재 등) 건너뜀
        cleaned = clean_wikitext(line)
        if len(cleaned) < 10:
            continue

        paragraph_lines.append(cleaned)
        in_paragraph = True

    return ' '.join(paragraph_lines).strip()


def extract_first_sentence(paragraph: str) -> str:
    """첫 문단에서 첫 문장 추출."""
    if not paragraph:
        return ''
    # 마침표·느낌표·물음표 + 공백 or 끝
    m = re.search(r'[.!?][)\s]', paragraph)
    if m:
        return paragraph[:m.start() + 1].strip()
    # 없으면 전체 반환 (단, 200자 제한)
    return paragraph[:200]


# ── 메인 ─────────────────────────────────────────────────────────────────────

def main():
    # 노드 CSV에서 대상 title 수집
    print("Loading known titles from nodes.csv ...")
    known_titles: set[str] = set()
    with open(NODES_CSV, encoding='utf-8') as f:
        for row in csv.DictReader(f):
            known_titles.add(row['title'])
    print(f"  {len(known_titles):,} titles to process")

    # XML 파싱 → {title: (first_paragraph, first_sentence)}
    print("Parsing XML dump ...")
    descriptions: dict[str, tuple[str, str]] = {}
    total = 0

    with open(XML_PATH, encoding='utf-8') as f:
        for event, elem in ET.iterparse(f, events=('end',)):
            if elem.tag != f'{NS}page':
                continue
            ns_tag = elem.find(f'{NS}ns')
            if ns_tag is None or ns_tag.text != '0':
                elem.clear()
                continue

            title = elem.find(f'{NS}title').text.strip()
            if title not in known_titles:
                elem.clear()
                continue

            text_elem = elem.find(f'.//{NS}text')
            wikitext = text_elem.text if text_elem is not None else ''
            if wikitext:
                para  = extract_first_paragraph(wikitext)
                sent  = extract_first_sentence(para)
                if para or sent:
                    descriptions[title] = (para[:1000], sent[:300])

            elem.clear()
            total += 1
            if total % 20000 == 0:
                print(f"  parsed {total:,} / {len(known_titles):,}  "
                      f"(descriptions: {len(descriptions):,})", flush=True)
            if len(descriptions) == len(known_titles):
                break

    print(f"\nExtracted {len(descriptions):,} descriptions")

    # Memgraph 업데이트
    print("Updating Memgraph nodes ...")
    driver = GraphDatabase.driver(BOLT_URL, auth=AUTH)
    batch = []
    updated = 0

    def flush(session, batch):
        session.run("""
            UNWIND $batch AS row
            MATCH (n:WikiPage {title: row.title})
            SET n.first_paragraph = row.para,
                n.first_sentence   = row.sent
        """, batch=batch)

    with driver.session() as session:
        for title, (para, sent) in descriptions.items():
            batch.append({'title': title, 'para': para, 'sent': sent})
            if len(batch) >= BATCH:
                flush(session, batch)
                updated += len(batch)
                batch = []
                print(f"  updated {updated:,}", end='\r', flush=True)
        if batch:
            flush(session, batch)
            updated += len(batch)

    driver.close()
    print(f"\nDone: {updated:,} nodes updated")

    # 샘플 출력
    samples = ['구글', '레오나르도 다 빈치', '이웃집 토토로', '방탄소년단', '서울특별시']
    print("\n=== 샘플 확인 ===")
    for t in samples:
        if t in descriptions:
            para, sent = descriptions[t]
            print(f"\n[{t}]")
            print(f"  first_sentence : {sent}")
            print(f"  first_paragraph: {para[:150]}...")


if __name__ == '__main__':
    main()
