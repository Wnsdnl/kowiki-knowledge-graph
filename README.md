# KoWiki-Knowledge-Graph

Korean Wikipedia-based Knowledge Graph construction pipeline: infobox triple extraction, property normalization, and Memgraph-based graph building.

## Overview

한국어 위키피디아 덤프(XML)에서 인포박스 정보를 파싱하여 S-P-O 트리플을 추출하고, 이를 정제·정규화한 뒤 Memgraph 그래프 데이터베이스에 적재하는 전체 파이프라인입니다.

- **노드**: 499,669개 (WikiPage)
- **엣지**: 1,629,251개
- **노드 레이블**: 14개 클래스 (Person, Film, Place, Organization 등)
- **관계 타입**: 인포박스 필드 기반 자동 추출

## Pipeline

```
Wikipedia XML Dump
       ↓
  preprocessing.py       # 인포박스 파싱 → nodes.csv / edges.csv
       ↓
  import_memgraph.py     # Memgraph 적재 (노드 → 스텁 → 엣지)
       ↓
  build_index.py         # Faiss 벡터 인덱스 빌드 (kanana-nano-2.1b-embedding)
  build_corpus.py        # BM25 말뭉치 생성
       ↓
  search.py              # KG 검색·질의 (triple / answer / hybrid 모드)
```

## Directory Structure

```
KG_search/
├── KG/
│   ├── dump/
│   │   └── preprocessing.py        # XML 덤프 파싱 → 트리플 추출
│   ├── out/                         # 생성 파일 (nodes.csv, edges.csv, Faiss 인덱스)
│   ├── predicates/
│   │   ├── predicate_matcher.py    # GazetteerMatcher (관계 후보 검색)
│   │   ├── predicate_synonyms.json # 관계 동의어 사전
│   │   └── build_predicate_synonyms.py
│   ├── import_memgraph.py          # Memgraph 적재 스크립트
│   └── build_index.py              # Faiss 인덱스 빌드
├── search.py                        # 메인 검색 파이프라인
├── triple_parser.py                 # Triple 모드 파서
├── answer_path_search.py           # Answer-path 모드
├── stats.py                         # 그래프 통계 대시보드
├── demo_triple.py                   # Triple 파싱 단계별 데모
├── build_corpus.py                  # BM25 말뭉치 생성
├── corpus/                          # BM25 말뭉치 (para / sent / title)
└── indexes/                         # Lucene BM25 인덱스
```

## Requirements

### Memgraph

```bash
docker run -p 7687:7687 -p 7444:7444 memgraph/memgraph
```

### Python 환경

```bash
conda create -n ktl_retriever python=3.10
conda activate ktl_retriever
pip install neo4j openai faiss-cpu pyserini transformers torch
```

## Usage

### 1. 트리플 추출

위키피디아 XML 덤프(`kowiki-YYYYMMDD-pages-articles-multistream.xml`)를 `KG_search/KG/dump/`에 위치시킨 후 실행:

```bash
python KG_search/KG/dump/preprocessing.py
# 출력: KG_search/KG/out/nodes.csv, edges.csv
```

### 2. Memgraph 적재

```bash
python KG_search/KG/import_memgraph.py
```

4단계로 실행됨:
1. 인덱스 생성 (`CREATE INDEX ON :WikiPage(title)`)
2. 노드 import (클래스 레이블별 배치 처리)
3. 스텁 노드 생성 (엣지 대상 중 인포박스 없는 엔티티)
4. 엣지 import (관계 타입별 배치 처리, resume 지원)

### 3. Faiss 인덱스 빌드

```bash
conda run -n ktl_retriever python KG_search/KG/build_index.py
```

### 4. BM25 말뭉치 및 인덱스 빌드

```bash
conda run -n ktl_retriever python KG_search/build_corpus.py
conda run -n ktl_retriever python -m pyserini.index.lucene \
  --collection JsonCollection \
  --input KG_search/corpus/para \
  --index KG_search/indexes/lucene-para \
  --generator DefaultLuceneDocumentGenerator \
  --threads 4 --storePositions --storeDocvectors --storeRaw
```

### 5. 그래프 검색

```bash
conda run -n ktl_retriever python KG_search/search.py "봉준호가 감독한 영화는?" --mode triple
conda run -n ktl_retriever python KG_search/search.py "기생충의 장르는?" --mode answer
conda run -n ktl_retriever python KG_search/search.py "박찬욱 감독 작품" --mode hybrid
```

| 모드 | 설명 |
|------|------|
| `triple` | NER → 관계 후보 매칭 → LLM → Cypher 실행 |
| `answer` | LLM 답변 후보 샘플링 → KG 경로 유도 → LLM 템플릿 선택 → Cypher 실행 |
| `hybrid` | Faiss(×3) + BM25(×3) + 문자열 매칭 6-way RRF 후 LLM 답변 생성 |

### 6. 그래프 통계 확인

```bash
conda run -n ktl_retriever python KG_search/stats.py
```

### 7. Triple 파싱 단계별 데모

```bash
conda run -n ktl_retriever python KG_search/demo_triple.py "봉준호가 감독한 영화는?"
conda run -n ktl_retriever python KG_search/demo_triple.py --interactive
```

## Data

대용량 데이터 파일은 GitHub에 포함되지 않습니다. 아래 파일은 직접 생성하거나 별도 경로에서 받아야 합니다:

| 파일 | 생성 방법 |
|------|-----------|
| `KG/dump/*.xml` | [Wikimedia 덤프 다운로드](https://dumps.wikimedia.org/kowiki/) |

## LLM 설정

`search.py`, `demo_triple.py`, `answer_path_search.py` 내 상단 상수를 환경에 맞게 수정:

```python
LLM_URL   = "http://localhost:8002/v1"
LLM_MODEL = "openai/gpt-oss-120b"
LLM_KEY   = "token"
BOLT_URL  = "bolt://localhost:7687"
```
