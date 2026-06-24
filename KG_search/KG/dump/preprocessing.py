"""
Korean Wikipedia XML dump → Memgraph KG preprocessing
- Infobox field에 [[링크]] 있으면 → Edge (CSV)
- 나머지 값 → Node property (CSV)

Output:
  out/nodes.csv   : page_id, title, label, props (JSON)
  out/edges.csv   : src_title, rel_type, dst_title, field
"""

import xml.etree.ElementTree as ET
import re
import csv
import json
from pathlib import Path

# ── 경로 설정 ──────────────────────────────────────────────────────────────────
XML_PATH = str(Path(__file__).parent / "kowiki-20250901-pages-articles-multistream.xml")
OUT_DIR  = Path(__file__).parent.parent / "out"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Infobox 템플릿명 → 노드 레이블 ────────────────────────────────────────────
LABEL_MAP = {
    # Person
    "인물 정보":        "Person",
    "축구 선수 정보":   "Person",
    "영화인 정보":      "Person",
    "음악가 정보":      "Person",
    "정치인 정보":      "Person",
    "과학자 정보":      "Person",
    "배우 정보":        "Person",
    "작가 정보":        "Person",
    "야구 선수 정보":   "Person",
    "성우 정보":        "Person",
    "공직자 정보":      "Person",
    "군인 정보":        "Person",
    "왕족 정보":        "Person",
    "예술가 정보":      "Person",
    "Infobox scientist":          "Person",
    "Infobox football biography": "Person",
    "Infobox musical artist":     "Person",
    # Organization
    "회사 정보":        "Organization",
    "기업 정보":        "Organization",
    "학교 정보":        "Organization",
    "대학 정보":        "Organization",
    "정부 기관 정보":   "Organization",
    "단체 정보":        "Organization",
    "정당 정보":        "Organization",
    "축구 클럽팀 정보": "Organization",
    "음악 그룹 정보":   "Organization",
    "축구팀 정보":      "Organization",
    "Infobox company":      "Organization",
    "Infobox organization": "Organization",
    # Place
    "도시 정보":        "Place",
    "철도역 정보":      "Place",
    "문화재 정보":      "Place",
    "경기장 정보":      "Place",
    "대한민국 읍면동 정보": "Place",
    "일본 행정구역 정보 (폐지)": "Place",
    "Infobox settlement": "Place",
    # Film / Media
    "영화 정보":        "Film",
    "텔레비전 방송 프로그램 정보": "TVShow",
    "텔레비전 프로그램 정보":     "TVShow",
    "Infobox film": "Film",
    # Music
    "음반 정보":  "Album",
    "싱글 정보":  "Song",
    "노래 정보":  "Song",
    # Event
    "축구 경기 정보":  "Event",
    "축구 경기 정보2": "Event",
    "전쟁 정보":       "Event",
    "선거 정보":       "Event",
    # Etc
    "비디오 게임 정보": "VideoGame",
    "Infobox video game": "VideoGame",
    "책 정보":   "Book",
    "도로 정보": "Road",
    "자동차 정보": "Vehicle",
    "생물 분류": "Organism",
}

# ── 필드명 → Relation type ─────────────────────────────────────────────────────
RELATION_MAP = {
    # Person – birth / death
    "출생지":       "BORN_IN",
    "출생 장소":    "BORN_IN",
    "사망지":       "DIED_IN",
    "출신지":       "FROM",
    # Person – family
    "배우자":       "SPOUSE_OF",
    "부모":         "CHILD_OF",
    "자녀":         "PARENT_OF",
    "형제":         "SIBLING_OF",
    # Person – career
    "학력":         "EDUCATED_AT",
    "직업":         "HAS_OCCUPATION",
    "소속":         "AFFILIATED_WITH",
    "국적":         "NATIONALITY",
    "종교":         "RELIGION",
    "정당":         "MEMBER_OF_PARTY",
    "지도교수":     "SUPERVISED_BY",
    "지도학생":     "SUPERVISED",
    "출신 대학":    "GRADUATED_FROM",
    # Sports
    "포지션":       "PLAYS_POSITION",
    "클럽":         "PLAYED_FOR",
    "현 소속팀":    "CURRENT_CLUB",
    "청소년 클럽":  "YOUTH_CLUB",
    "감독 클럽":    "MANAGED_CLUB",
    "국가대표팀":   "REPRESENTED",
    # Organization
    "창립자":       "FOUNDED_BY",
    "설립자":       "FOUNDED_BY",
    "모기업":       "SUBSIDIARY_OF",
    "자회사":       "HAS_SUBSIDIARY",
    "관할관청":     "UNDER_JURISDICTION",
    "학교법인":     "OPERATED_BY",
    "산업":         "IN_INDUSTRY",
    "주주":         "HAS_SHAREHOLDER",
    # Film / TV / Media
    "감독":         "DIRECTED_BY",
    "제작":         "PRODUCED_BY",
    "프로듀서":     "PRODUCED_BY",
    "각본":         "WRITTEN_BY",
    "주연":         "STARS",
    "출연":         "FEATURES",
    "출연자":       "FEATURES",
    "배급":         "DISTRIBUTED_BY",
    "음악":         "MUSIC_BY",
    "촬영":         "CINEMATOGRAPHY_BY",
    "방송 채널":    "BROADCAST_ON",
    "방송_채널":    "BROADCAST_ON",
    "스튜디오":     "DEVELOPED_BY",  # game studio
    # Music
    "레이블":       "SIGNED_TO",
    "장르":         "HAS_GENRE",
    "전 음반":      "PREVIOUS_ALBUM",
    "후 음반":      "NEXT_ALBUM",
    "전제목":       "PREVIOUS_WORK",
    "후제목":       "NEXT_WORK",
    # Location
    "장소":         "LOCATED_IN",
    "위치":         "LOCATED_IN",
    "소재지":       "LOCATED_IN",
    "국가":         "IN_COUNTRY",
    "개교":         "OPENED_IN",
    "형태":         "HAS_TYPE",
    "언어":         "IN_LANGUAGE",
    "종류":         "HAS_TYPE",
    # Road / Transport
    "주요교차도로": "INTERSECTS",
    "주요경유지":   "PASSES_THROUGH",
    "노선1":        "ON_LINE",
    "노선2":        "ON_LINE",
    "노선3":        "ON_LINE",
    "전역1":        "PREV_STATION",
    "후역1":        "NEXT_STATION",
    # Biology taxonomy
    "계":  "KINGDOM",
    "문":  "PHYLUM",
    "강":  "CLASS",
    "목":  "ORDER",
    "과":  "FAMILY",
    "속":  "GENUS",
    "종":  "SPECIES",
    # TV / broadcast
    "방송 시간":    "BROADCAST_ON",
    "방송_시간":    "BROADCAST_ON",
    "방송 기간":    "BROADCAST_PERIOD",
    "방송_기간":    "BROADCAST_PERIOD",
    "방송 채널":    "BROADCAST_ON",
    # Sports – detailed
    "수비 위치":    "PLAYS_POSITION",
    "수비_위치":    "PLAYS_POSITION",
    "드래프트_순위": "DRAFTED_BY",
    "첫 출장":      "DEBUT_FOR",
    "첫_출장":      "DEBUT_FOR",
    "마지막 경기":  "LAST_MATCH_FOR",
    "마지막_경기":  "LAST_MATCH_FOR",
    "경력":         "CAREER_AT",
    "직책":         "HAS_ROLE",
    # Organization / Place
    "상징":         "HAS_SYMBOL",
    "관할":         "UNDER_JURISDICTION",
    "행정구역":     "IN_REGION",
    "지역":         "IN_REGION",
    "거주지":       "RESIDES_IN",
    "이념":         "HAS_IDEOLOGY",
    "소속사":       "SIGNED_TO",
    "구성원":       "HAS_MEMBER",
    "관련활동":     "RELATED_ACTIVITY",
    # Music
    "악기":         "PLAYS_INSTRUMENT",
    "음악가":       "PERFORMED_BY",
    "가수명":       "PERFORMED_BY",
    "원작":         "BASED_ON",
    # Film / etc
    "해설":         "NARRATED_BY",
    "편집":         "EDITED_BY",
    # Biology (subspecies)
    "아과":         "SUBFAMILY",
    "아목":         "SUBORDER",
    "미분류_문":    "UNRANKED_PHYLUM",
    "미분류_강":    "UNRANKED_CLASS",
    # Road / Transport
    "기점":         "STARTS_AT",
    "종점":         "ENDS_AT",
    "개통년":       "OPENED_IN",
    "폐지일":       "ABOLISHED_IN",
    "도로종류":     "HAS_TYPE",
    # Person – 역할/가계/계보
    "작위":         "HAS_TITLE",
    "아버지":       "CHILD_OF",
    "어머니":       "CHILD_OF",
    "부친":         "CHILD_OF",
    "모친":         "CHILD_OF",
    "왕가":         "MEMBER_OF_DYNASTY",
    "후임자":       "SUCCEEDED_BY",
    "전임자":       "PRECEDED_BY",
    "주요_업적":    "KNOWN_FOR",
    "주요업적":     "KNOWN_FOR",
    "분야":         "WORKS_IN",
    # Person – Infobox scientist 한국어 변형
    "태어난_곳":    "BORN_IN",
    "태어난_날":    "BORN_IN",
    "죽은_곳":      "DIED_IN",
    "출신학교":     "EDUCATED_AT",
    # Organization
    "상급기관":     "UNDER_JURISDICTION",
    "중앙_당사":    "HEADQUARTERED_IN",
    "스펙트럼":     "HAS_IDEOLOGY",
    "의석1_제목":   "HAS_LEGISLATURE",
    "지도자1_이름": "HAS_LEADER",
    "지도자2_이름": "HAS_LEADER",
    "지도자3_이름": "HAS_LEADER",
    # Film / TV
    "나라":         "IN_COUNTRY",
    "후편":         "NEXT_WORK",
    "전편":         "PREVIOUS_WORK",
    "속편":         "NEXT_WORK",
    "추가_편성":    "BROADCAST_ON",
    "기획":         "CREATED_BY",
    "여는_곡":      "MUSIC_BY",
    "연출":         "DIRECTED_BY",
    "원작":         "BASED_ON",
    # Event (sports/war)
    "경기장":       "HELD_AT",
    "심판":         "REFEREED_BY",
    "팀1":          "COMPETING_TEAM",
    "팀2":          "COMPETING_TEAM",
    "전체":         "PART_OF",
    "골1":          "SCORED_BY",
    "골2":          "SCORED_BY",
    # 전쟁 infobox
    "교전국1":      "FIGHTING_SIDE",
    "교전국2":      "FIGHTING_SIDE",
    "지휘관1":      "COMMANDED_BY",
    "지휘관2":      "COMMANDED_BY",
    "지휘관3":      "COMMANDED_BY",
    # Film 개봉 국가
    "개봉":         "RELEASED_IN",
    # VideoGame
    "개발사":       "DEVELOPED_BY",
    "배급사":       "PUBLISHED_BY",
    "시리즈":       "PART_OF_SERIES",
    "플랫폼":       "AVAILABLE_ON",
    "출시":         "PUBLISHED_BY",
    # Book
    "저자":         "WRITTEN_BY",
    "출판사":       "PUBLISHED_BY",
    "역자":         "TRANSLATED_BY",
    # Vehicle
    "제조사":       "MANUFACTURED_BY",
    "조립":         "ASSEMBLED_IN",
    "선행차량":     "PRECEDED_BY",
    "후속차량":     "SUCCEEDED_BY",
    "관련차량":     "RELATED_VEHICLE",
    # English Infobox fields (scientist, musical artist, etc.)
    "birth_place":        "BORN_IN",
    "death_place":        "DIED_IN",
    "alma_mater":         "EDUCATED_AT",
    "doctoral_advisor":   "SUPERVISED_BY",
    "doctoral_students":  "SUPERVISED",
    "work_institution":   "AFFILIATED_WITH",
    "known_for":          "KNOWN_FOR",
    "nationality":        "NATIONALITY",
    "genre":              "HAS_GENRE",
    "label":              "SIGNED_TO",
    "instrument":         "PLAYS_INSTRUMENT",
    "associated_acts":    "ASSOCIATED_WITH",
    "occupation":         "HAS_OCCUPATION",
    "spouse":             "SPOUSE_OF",
    "children":           "PARENT_OF",
    "parents":            "CHILD_OF",
    "employer":           "EMPLOYED_BY",
    "religion":           "RELIGION",
    "party":              "MEMBER_OF_PARTY",
    "founded":            "FOUNDED_IN",
    "founder":            "FOUNDED_BY",
    "hq_location":        "LOCATED_IN",
    "location":           "LOCATED_IN",
    "country":            "IN_COUNTRY",
    "industry":           "IN_INDUSTRY",
    "parent":             "SUBSIDIARY_OF",
    "subsidiaries":       "HAS_SUBSIDIARY",
    "director":           "DIRECTED_BY",
    "producer":           "PRODUCED_BY",
    "writer":             "WRITTEN_BY",
    "distributor":        "DISTRIBUTED_BY",
    "language":           "IN_LANGUAGE",
    "studio":             "PRODUCED_BY_STUDIO",
    "developer":          "DEVELOPED_BY",
    "publisher":          "PUBLISHED_BY",
    "subdivision_name":   "IN_REGION",
    "leader_name":        "HAS_LEADER",
    # Misc
    "인물":         "ASSOCIATED_PERSON",
    "창립":         "FOUNDED_IN",
    "해지":         "ABOLISHED_IN",
    "폐지상세":     "MERGED_INTO",
    "다른이름":     "ALSO_KNOWN_AS",
    "학명_명명":    "NAMED_BY",
    "족":           "TRIBE",
    "미분류_목":    "UNRANKED_ORDER",
}

# ── 필드명 → 정규 속성명 (키 정규화) ─────────────────────────────────────────────
# 같은 의미의 다양한 인포박스 필드명을 단일 canonical key로 통일
PROP_MAP: dict[str, str] = {
    # ── 날짜 ──
    "출생일":           "birth_date",
    "생년월일":         "birth_date",
    "출생":             "birth_date",
    "birthdate":        "birth_date",
    "birth_date":       "birth_date",
    "사망일":           "death_date",
    "사망":             "death_date",
    "death_date":       "death_date",
    "창립일":           "founded_date",
    "설립일":           "founded_date",
    "해산일":           "dissolved_date",
    "폐업일":           "dissolved_date",
    "출시일":           "release_date",
    "발매일":           "release_date",
    "개봉":             "release_date",
    "release_date":     "release_date",
    "개업일":           "opened_date",
    "개통년":           "opened_date",
    "날짜":             "date",
    "date":             "date",
    # ── 인물 신체 ──
    "신장":             "height",
    "키":               "height",
    "height":           "height",
    "체중":             "weight",
    "몸무게":           "weight",
    "weight":           "weight",
    # ── 출생/사망 장소 (링크 없을 때 텍스트) ──
    "출생지":           "birth_place",
    "출생 장소":        "birth_place",
    "birth_place":      "birth_place",
    "birthplace":       "birth_place",
    "출생 이름":        "birth_name",
    "출생명":           "birth_name",
    "출생이름":         "birth_name",
    "birth_name":       "birth_name",
    "Birth_name":       "birth_name",
    "birthname":        "birth_name",
    "사망지":           "death_place",
    "사망 장소":        "death_place",
    "사망장소":         "death_place",
    "death_place":      "death_place",
    "deathplace":       "death_place",
    "|사망지":          "death_place",
    "사망원인":         "death_cause",
    "사망 원인":        "death_cause",
    "사망사인":         "death_cause",
    "사망 이유":        "death_cause",
    "death_cause":      "death_cause",
    "cause_death":      "death_cause",
    "사망일자":         "death_date",
    "사망년":           "death_date",
    "사망년도":         "death_date",
    "deathdate":        "death_date",
    # ── 인물 신원 ──
    "성별":             "gender",
    "gender":           "gender",
    "본명":             "full_name",
    "full_name":        "full_name",
    "별명":             "nickname",
    "예명":             "stage_name",
    "다른이름":         "also_known_as",
    "also_known_as":    "also_known_as",
    # ── 인물 경력 (링크 없을 때) ──
    "국적":             "nationality",
    "nationality":      "nationality",
    "직업":             "occupation",
    "occupation":       "occupation",
    "학력":             "education",
    "수상":             "awards",
    "awards":           "awards",
    # ── 조직 ──
    "직원수":           "num_employees",
    "종업원수":         "num_employees",
    "num_employees":    "num_employees",
    "자본금":           "capital",
    "매출":             "revenue",
    "revenue":          "revenue",
    # ── 장소 ──
    "면적":             "area",
    "area":             "area",
    "인구":             "population",
    "인구_전체":        "population",
    "population":       "population",
    "고도":             "elevation",
    "elevation":        "elevation",
    # ── 미디어 ──
    "러닝타임":         "runtime",
    "재생시간":         "runtime",
    "상영시간":         "runtime",
    "runtime":          "runtime",
    "예산":             "budget",
    "budget":           "budget",
    "수익":             "box_office",
    "box_office":       "box_office",
    "언어":             "language",
    "language":         "language",
    # ── 음악 ──
    "트랙 수":          "track_count",
    "트랙수":           "track_count",
    # ── 도로 ──
    "길이":             "length",
    "총길이":           "length",
    "length":           "length",
    # ── 생물 ──
    "학명":             "scientific_name",
    "scientific_name":  "scientific_name",
    # ── 인물/엔티티 이름 ──
    "이름":             "name",
    "원어명":           "original_name",
    "원제":             "original_title",
    "제목":             "alt_title",
    "음반명":           "album_name",
    "로마자 표기":      "romanization",
    "로마자표기":       "romanization",
    "영문표기":         "english_name",
    "영문명":           "english_name",
    "한자표기":         "hanja",
    "한자":             "hanja",
    # ── 활동/경력 ──
    "활동기간":         "active_period",
    "활동 기간":        "active_period",
    "active_period":    "active_period",
    "education":        "education",
    # ── 미디어/음악 ──
    "장르":             "genre",
    "genre":            "genre",
    "시간":             "runtime",
    "유형":             "type",
    "종류":             "type",
    "형태":             "type",
    "국가":             "country",
    "나라":             "country",
    "country":          "country",
    # ── 관계 (링크 없을 때 텍스트) ──
    "배우자":           "spouse",
    "spouse":           "spouse",
    # ── 공통 ──
    "색상":             "color",
    "색":               "color",
    "상징색":           "color",
    "웹사이트":         "website",
    "website":          "website",
    "url":              "website",
}

# ── 엣지로 만들지 않을 필드 (이미지 캡션·URL 등 순수 메타데이터) ────────────────
SKIP_FIELDS = {
    # 이미지/캡션
    "그림", "그림크기", "그림설명", "그림 설명", "그림_설명", "사진", "사진설명", "설명", "캡션",
    "image", "caption", "image_caption", "image_flag", "image_map",
    "image_seal", "image_coat", "image_shield", "image_skyline",
    "logo", "로고", "배경색",
    # URL/웹
    "웹사이트", "website", "url", "홈페이지",
    # 서명/기타 시각 요소
    "서명", "signature", "지도", "map",
    # 숫자/통계 (링크 포함돼도 엔티티 아님)
    "병력1", "병력2", "사상자1", "사상자2",
    "학생수", "교직원수", "총원수", "기타학생", "학부", "대학원",
    "면적", "인구", "길이", "높이", "무게", "속도",
    # 날짜 단독 필드
    "녹음일", "발매일", "개업일", "폐지일", "방송 기간", "방송_기간",
    "첫 출장", "첫_출장", "마지막 경기", "마지막_경기",
    "개통년", "영업거리1", "영업거리2",
    # 방송 기술 규격 (속성값)
    "고화질_방송여부", "고화질 방송여부", "음성",
    # 차량 속성
    "구동방식", "차체형식", "차종", "연료", "엔진",
    # 색상/시각
    "상징색", "배경색",
    # 분류 헬퍼 링크
    "하위_링크", "상태_기준", "상태_출처",
    # 시간대
    "시간", "시간대",
}

# ── 날짜/요일/단순 수치 페이지 필터 ──────────────────────────────────────────────
DATE_PAGE_RE = re.compile(
    r"^\d{1,4}년$"                             # 연도: 1995년
    r"|^\d{1,2}월\s?\d{1,2}일$"               # 월일: 7월 14일
    r"|^\d{1,4}년\s?\d{1,2}월$"               # 연월: 2001년 5월
    r"|^\d{1,4}년\s?\d{1,2}월\s?\d{1,2}일$"  # 연월일
    r"|^(월|화|수|목|금|토|일)요일$"           # 요일
    r"|^\d{1,2}시\s?\d{0,2}분?$"              # 시간: 4시 35분
    r"|^오전$|^오후$"                          # 오전/오후
)

# ── Description 추출 ─────────────────────────────────────────────────────────

def _remove_templates(text: str) -> str:
    """{{ }} 블록 재귀 제거."""
    result = []
    depth = 0
    i = 0
    while i < len(text):
        if text[i:i+2] == '{{':
            depth += 1; i += 2
        elif text[i:i+2] == '}}':
            depth = max(0, depth - 1); i += 2
        elif depth == 0:
            result.append(text[i]); i += 1
        else:
            i += 1
    return ''.join(result)


def _clean_wikitext(text: str) -> str:
    text = re.sub(r'\[\[(?:파일|File|Image|그림):[^\]]+\]\]', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\[\[[^\]|]+\|([^\]]+)\]\]', r'\1', text)
    text = re.sub(r'\[\[([^\]]+)\]\]', r'\1', text)
    text = re.sub(r'\[https?://\S+\s+([^\]]+)\]', r'\1', text)
    text = re.sub(r'\[https?://\S+\]', '', text)
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r"'{2,3}", '', text)
    text = re.sub(r'\{\{[^}]*\}\}', '', text)
    text = re.sub(r'<ref[^/]*/?>.*?</ref>', '', text, flags=re.DOTALL)
    text = re.sub(r'<ref[^/]*/?>', '', text)
    text = re.sub(r'&\w+;', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def extract_description(wikitext: str) -> tuple[str, str]:
    """wikitext → (first_paragraph[:1000], first_sentence[:300])."""
    text = _remove_templates(wikitext)
    heading = re.search(r'\n==', text)
    if heading:
        text = text[:heading.start()]

    paragraph_lines: list[str] = []
    in_paragraph = False
    for line in text.split('\n'):
        line = line.strip()
        if not line:
            if in_paragraph and paragraph_lines:
                break
            continue
        if re.match(r'^[=*#|!{<\[]', line):
            if in_paragraph:
                break
            continue
        cleaned = _clean_wikitext(line)
        if len(cleaned) < 10:
            continue
        paragraph_lines.append(cleaned)
        in_paragraph = True

    para = ' '.join(paragraph_lines).strip()[:1000]

    # 첫 문장
    sent = ''
    if para:
        m = re.search(r'[.!?][)\s]', para)
        sent = para[:m.start() + 1].strip() if m else para[:200]

    return para, sent


# ── 정규식 ────────────────────────────────────────────────────────────────────
NS     = "{http://www.mediawiki.org/xml/export-0.11/}"
# 인포박스 블록 전체 (중첩 {{ 고려 안 함 - 단순 버전)
IB_START = re.compile(
    r"\{\{(" + "|".join(re.escape(k) for k in LABEL_MAP) + r")\s*\n",
    re.IGNORECASE,
)
# 필드 파싱: | key = value
# \s*=[ \t]* 로 등호 뒤 개행을 허용하지 않아 빈 값 필드가 다음 필드를 먹는 버그 방지
FIELD_RE = re.compile(r"^\|\s*([^=\n]+?)\s*=[ \t]*(.+)$", re.MULTILINE)
# 링크 추출: [[Title]] 또는 [[Title|표시]]
LINK_RE  = re.compile(r"\[\[([^\]|#\n]+?)(?:\|[^\]\n]*)?\]\]")
# 날짜/숫자 템플릿 → 값 추출
DATE_RE  = re.compile(r"\{\{(?:출생일|사망일과 나이|시작 날짜와 나이|출생일과 나이)\|([^}]+)\}\}")
# wikitext 클린업
CLEAN_RE = re.compile(r"\{\{[^}]*\}\}|\[\[[^\]]*\]\]|<[^>]+>|'{2,3}|&\w+;")


def extract_infobox_block(text: str, start_m: re.Match) -> str:
    """{{ 로 시작하는 infobox 블록을 중첩 고려하며 추출."""
    depth = 0
    pos = start_m.start()
    end = pos
    i = pos
    while i < len(text):
        if text[i:i+2] == "{{":
            depth += 1
            i += 2
        elif text[i:i+2] == "}}":
            depth -= 1
            i += 2
            if depth == 0:
                end = i
                break
        else:
            i += 1
    return text[pos:end]


def clean_value(val: str) -> str:
    """wikitext 마크업 제거 후 순수 텍스트 반환."""
    # 날짜 템플릿 처리
    val = DATE_RE.sub(lambda m: "-".join(m.group(1).split("|")[:3]), val)
    # 중첩 템플릿 ({{flatlist| ... }}, {{단순값|...}}) → 내용만 추출하거나 제거
    # {{ 로 시작하는 값이면 템플릿 전체 제거 (prop으로 의미 없음)
    val = re.sub(r"\{\{[^{}]*\}\}", "", val)   # 단일 중첩 제거
    val = re.sub(r"\{\{[^{}]*\}\}", "", val)   # 한 번 더 (2단 중첩)
    # 링크 → 표시 텍스트만
    val = re.sub(r"\[\[[^\]|]+\|([^\]]+)\]\]", r"\1", val)
    val = re.sub(r"\[\[([^\]]+)\]\]", r"\1", val)
    # 나머지 템플릿/태그/특수문자 제거
    val = re.sub(r"\{\{[^}]*\}\}", "", val)
    val = re.sub(r"<[^>]+>", "", val)
    val = re.sub(r"'{2,3}", "", val)
    val = re.sub(r"&\w+;", "", val)
    val = re.sub(r"\s+", " ", val).strip()
    return val


# ── 타입 파싱 정규식 ──────────────────────────────────────────────────────────────
_KO_DATE_RE  = re.compile(r"(\d{1,4})년\s*(\d{1,2})월\s*(\d{1,2})일?")
_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})$")
_YEAR_RE     = re.compile(r"^(\d{4})년$")
_YEAR_NUM_RE = re.compile(r"^(\d{4})$")
_INT_RE      = re.compile(r"^-?[\d,]+$")
_FLOAT_RE    = re.compile(r"^-?[\d,]+\.\d+$")
_NUM_UNIT_RE = re.compile(
    r"^(-?[\d,]+\.?\d*)\s*"
    r"(cm|kg|km|m|mm|g|t|명|개|원|달러|억|만|천|년|개월|시간|분|초)$"
)


def parse_typed_value(val: str):
    """정제된 문자열 값을 적절한 Python 타입으로 변환.
    - 한국어 날짜 → ISO 문자열 "YYYY-MM-DD"
    - 연도 → int
    - 정수 / 실수 → int / float
    - 숫자+단위 → (float/int, unit) tuple 대신 "{num} {unit}" 그대로 (단위 보존)
    - 나머지 → str 그대로
    """
    if not isinstance(val, str) or not val:
        return val

    # 한국어 날짜: 1985년 3월 21일
    m = _KO_DATE_RE.search(val)
    if m and len(val) < 40:
        y  = m.group(1).zfill(4)
        mo = m.group(2).zfill(2)
        d  = m.group(3).zfill(2)
        return f"{y}-{mo}-{d}"

    # ISO 날짜 zero-padding: "1932-7-20" → "1932-07-20"
    m = _ISO_DATE_RE.match(val)
    if m:
        return f"{m.group(1)}-{m.group(2).zfill(2)}-{m.group(3).zfill(2)}"

    # 연도만: 1985년
    m = _YEAR_RE.match(val)
    if m:
        return int(m.group(1))

    # 순수 4자리 연도 숫자 (예: "1995")
    m = _YEAR_NUM_RE.match(val)
    if m:
        yr = int(m.group(1))
        if 1000 <= yr <= 2100:
            return yr

    # 숫자+단위: "180 cm", "75.5 kg"  → 문자열 유지(단위 보존), 숫자 부분만 float 변환 생략
    m = _NUM_UNIT_RE.match(val.replace(",", ""))
    if m:
        return val  # 단위 포함 문자열 그대로

    # 정수: "1,234" 또는 "1234" — Bolt int64 범위 초과 시 문자열 유지
    if _INT_RE.match(val):
        try:
            n = int(val.replace(",", ""))
            if -(1 << 63) <= n <= (1 << 63) - 1:
                return n
        except ValueError:
            pass

    # 실수: "3.14"
    if _FLOAT_RE.match(val):
        try:
            return float(val.replace(",", ""))
        except ValueError:
            pass

    return val


def extract_links(val: str) -> list[str]:
    """값에서 [[링크]] 타겟 타이틀 목록 반환.
    - {{템플릿}} 내부 링크 제외 (각주·출처 등 오염 방지)
    - 파일/분류/틀 등 네임스페이스 제외
    - 날짜/요일 전용 페이지 제외
    """
    # 템플릿 내부 링크 제거: {{ ... }} 블록을 먼저 blank 처리
    cleaned = re.sub(r"\{\{[^{}]*\}\}", " ", val)   # 단일 중첩
    cleaned = re.sub(r"\{\{[^{}]*\}\}", " ", cleaned)  # 2단 중첩
    # <ref>...</ref> 각주 제거
    cleaned = re.sub(r"<ref[^>]*>.*?</ref>", " ", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"<ref[^/]*/?>", " ", cleaned)

    links = []
    for m in LINK_RE.finditer(cleaned):
        title = m.group(1).strip()
        if not title:
            continue
        if ":" in title:
            continue
        if DATE_PAGE_RE.match(title):
            continue
        links.append(title)
    return links


def infobox_to_label(name: str) -> str:
    """대소문자 무시 레이블 조회."""
    for k, v in LABEL_MAP.items():
        if k.lower() == name.lower():
            return v
    return "Entity"


def field_to_relation(field: str) -> str:
    """필드명 → 관계 타입.
    - RELATION_MAP 직접 조회
    - 숫자 suffix 제거 후 재조회 (노선1 → 노선, 교전국2 → 교전국)
    - 없으면 대문자 정규화
    """
    if field in RELATION_MAP:
        return RELATION_MAP[field]
    # 숫자 suffix 제거 후 재시도 (노선1→노선, 지휘관3→지휘관)
    stripped = re.sub(r"\d+$", "", field).strip()
    if stripped and stripped in RELATION_MAP:
        return RELATION_MAP[stripped]
    # 대문자 정규화 fallback
    norm = re.sub(r"[^A-Za-z가-힣0-9]+", "_", field).upper().strip("_")
    return norm or "RELATED_TO"


# ── 메인 파싱 ────────────────────────────────────────────────────────────────
def parse(xml_path: str):
    nodes = []  # (page_id, title, label, props_dict)
    edges = []  # (src_title, rel_type, dst_title, field)

    seen_titles = set()  # 중복 방지

    with open(xml_path, "r", encoding="utf-8") as f:
        context = ET.iterparse(f, events=("end",))
        for i, (event, elem) in enumerate(context):
            if elem.tag != f"{NS}page":
                continue
            ns_tag = elem.find(f"{NS}ns")
            if ns_tag is None or ns_tag.text != "0":
                elem.clear()
                continue

            title_elem = elem.find(f"{NS}title")
            id_elem    = elem.find(f"{NS}id")
            text_elem  = elem.find(f".//{NS}text")

            if title_elem is None or text_elem is None or not text_elem.text:
                elem.clear()
                continue

            title   = title_elem.text.strip()
            page_id = id_elem.text if id_elem is not None else ""
            text    = text_elem.text

            # infobox 탐지
            m = IB_START.search(text)
            if m is None:
                elem.clear()
                continue

            ib_name  = m.group(1).strip()
            ib_block = extract_infobox_block(text, m)
            label    = infobox_to_label(ib_name)

            if title in seen_titles:
                elem.clear()
                continue
            seen_titles.add(title)

            # 필드 파싱
            props = {"_infobox": ib_name}
            page_edges = []

            _PLACEHOLDER = {"값찾기", "알수없음", "알 수 없음", "미정", "불명", "?", "??"}

            for fm in FIELD_RE.finditer(ib_block):
                field = fm.group(1).strip()
                val   = fm.group(2).strip()

                if not val or val in ("–", "-", "없음", "미상"):
                    continue

                cv = clean_value(val)
                if not cv or cv in _PLACEHOLDER:
                    continue

                # 키 정규화: PROP_MAP에 있으면 canonical 이름 사용
                prop_key = PROP_MAP.get(field, PROP_MAP.get(field.lower(), field))

                # 이미지/캡션/URL 필드는 property만 저장하고 엣지 생략
                if field in SKIP_FIELDS or field.lower() in SKIP_FIELDS:
                    props[prop_key] = parse_typed_value(cv)
                    continue

                links = extract_links(val)
                if links:
                    rel = field_to_relation(field)
                    for dst in links:
                        page_edges.append((title, rel, dst, field))
                    props[prop_key] = parse_typed_value(cv)
                else:
                    props[prop_key] = parse_typed_value(cv)

            # description 추출
            para, sent = extract_description(text)
            if para:
                props["first_paragraph"] = para
            if sent:
                props["first_sentence"] = sent

            nodes.append((page_id, title, label, props))
            edges.extend(page_edges)

            elem.clear()
            if (len(nodes)) % 10000 == 0:
                print(f"  processed {len(nodes):,} nodes, {len(edges):,} edges ...", flush=True)

    return nodes, edges


def write_csv(nodes, edges):
    node_path = OUT_DIR / "nodes.csv"
    edge_path = OUT_DIR / "edges.csv"

    print(f"Writing {len(nodes):,} nodes → {node_path}")
    with open(node_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["page_id", "title", "label", "props"])
        for page_id, title, label, props in nodes:
            w.writerow([page_id, title, label, json.dumps(props, ensure_ascii=False)])

    print(f"Writing {len(edges):,} edges → {edge_path}")
    with open(edge_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["src_title", "rel_type", "dst_title", "field"])
        for src, rel, dst, field in edges:
            w.writerow([src, rel, dst, field])


if __name__ == "__main__":
    print("Parsing XML dump ...")
    nodes, edges = parse(XML_PATH)

    print(f"\nDone: {len(nodes):,} nodes, {len(edges):,} edges")

    # 레이블 분포
    from collections import Counter
    label_cnt = Counter(label for _, _, label, _ in nodes)
    print("\nNode label distribution:")
    for label, cnt in label_cnt.most_common():
        print(f"  {cnt:8,}  {label}")

    # 관계 분포
    rel_cnt = Counter(rel for _, rel, _, _ in edges)
    print("\nTop 30 relation types:")
    for rel, cnt in rel_cnt.most_common(30):
        print(f"  {cnt:8,}  {rel}")

    write_csv(nodes, edges)
    print("\nOutput written to:", OUT_DIR)
