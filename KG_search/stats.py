"""
Memgraph KG 통계 대시보드
Usage: python stats.py
"""

from neo4j import GraphDatabase
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.columns import Columns
from rich.text import Text
from rich import box
from rich.rule import Rule

BOLT_URL = "bolt://localhost:7687"
AUTH     = ("", "")

console = Console()


def query(session, cypher, **params):
    return session.run(cypher, **params).data()


def single(session, cypher, **params):
    return session.run(cypher, **params).single()


def bar(value, max_value, width=20):
    filled = round(value / max_value * width) if max_value else 0
    return "█" * filled + "░" * (width - filled)


def main():
    console.print()
    console.rule("[bold cyan]  Memgraph KG 통계 대시보드  ", style="cyan")
    console.print()

    driver = GraphDatabase.driver(BOLT_URL, auth=AUTH)
    with driver.session() as s:

        # ── 1. 전체 규모 ──────────────────────────────────────────────────────
        total_nodes = single(s, "MATCH (n:WikiPage) RETURN count(n) AS c")["c"]
        total_edges = single(s, "MATCH ()-[e]->() RETURN count(e) AS c")["c"]
        total_rtypes = single(s, "MATCH ()-[e]->() RETURN count(DISTINCT type(e)) AS c")["c"]
        has_para    = single(s, """
            MATCH (n:WikiPage)
            WHERE n.first_paragraph IS NOT NULL AND n.first_paragraph <> ''
            RETURN count(n) AS c
        """)["c"]
        isolated = single(s, """
            MATCH (n:WikiPage)
            WITH n, size([(n)-[r]->() | r]) AS deg
            WHERE deg = 0
            RETURN count(n) AS c
        """)["c"]
        avg_deg = single(s, """
            MATCH (n:WikiPage)
            WITH size([(n)-[r]->() | r]) AS deg
            RETURN avg(deg) AS a
        """)["a"]

        summary_table = Table(box=box.ROUNDED, show_header=False, padding=(0, 2))
        summary_table.add_column(style="bold cyan", no_wrap=True)
        summary_table.add_column(justify="right", style="bold white")
        summary_table.add_column(style="dim")

        summary_table.add_row("노드 수",        f"{total_nodes:,}",  "WikiPage 전체")
        summary_table.add_row("엣지 수",        f"{total_edges:,}",  "전체 관계")
        summary_table.add_row("관계 타입 수",   f"{total_rtypes:,}", "distinct relation types")
        summary_table.add_row("설명 보유 노드", f"{has_para:,}",     f"{has_para/total_nodes*100:.1f}% (first_paragraph)")
        summary_table.add_row("stub 노드",       f"{total_nodes-has_para:,}", f"{(total_nodes-has_para)/total_nodes*100:.1f}% (설명 없음)")
        summary_table.add_row("고립 노드",       f"{isolated:,}",    f"{isolated/total_nodes*100:.1f}% (out-degree=0)")
        summary_table.add_row("평균 out-degree", f"{avg_deg:.2f}",   "엣지/노드")

        console.print(Panel(summary_table, title="[bold white]전체 규모", border_style="cyan"))
        console.print()

        # ── 2. 노드 레이블 분포 ───────────────────────────────────────────────
        rows = query(s, """
            MATCH (n:WikiPage)
            WITH [lbl IN labels(n) WHERE lbl <> 'WikiPage'][0] AS label, count(*) AS cnt
            RETURN label, cnt ORDER BY cnt DESC
        """)
        max_cnt = rows[0]["cnt"] if rows else 1

        label_table = Table(box=box.SIMPLE, padding=(0, 1), show_header=True)
        label_table.add_column("레이블",   style="bold yellow", no_wrap=True, min_width=14)
        label_table.add_column("노드 수",  justify="right",  style="white",  min_width=10)
        label_table.add_column("비율",     justify="right",  style="cyan",   min_width=6)
        label_table.add_column("분포",     style="green",    min_width=22)

        for row in rows:
            lbl  = row["label"] or "Unknown"
            cnt  = row["cnt"]
            pct  = cnt / total_nodes * 100
            label_table.add_row(
                lbl,
                f"{cnt:,}",
                f"{pct:.1f}%",
                bar(cnt, max_cnt, 22),
            )

        console.print(Panel(label_table, title="[bold white]노드 레이블 분포", border_style="yellow"))
        console.print()

        # ── 3. 관계 타입 상위 25 ─────────────────────────────────────────────
        rel_rows = query(s, """
            MATCH ()-[e]->() RETURN type(e) AS rel, count(*) AS cnt
            ORDER BY cnt DESC LIMIT 25
        """)
        max_rel = rel_rows[0]["cnt"] if rel_rows else 1

        rel_table = Table(box=box.SIMPLE, padding=(0, 1), show_header=True)
        rel_table.add_column("#",       justify="right", style="dim",       width=3)
        rel_table.add_column("관계 타입", style="bold magenta", min_width=22)
        rel_table.add_column("엣지 수",  justify="right", style="white",   min_width=10)
        rel_table.add_column("비율",     justify="right", style="cyan",    min_width=6)
        rel_table.add_column("분포",     style="blue",    min_width=20)

        for i, row in enumerate(rel_rows, 1):
            rel_table.add_row(
                str(i),
                row["rel"],
                f"{row['cnt']:,}",
                f"{row['cnt']/total_edges*100:.1f}%",
                bar(row["cnt"], max_rel, 20),
            )

        console.print(Panel(rel_table, title="[bold white]관계 타입 상위 25", border_style="magenta"))
        console.print()

        # ── 4. out-degree / in-degree 상위 10 ────────────────────────────────
        out_rows = query(s, """
            MATCH (n:WikiPage)
            WITH n, size([(n)-[r]->() | r]) AS deg
            ORDER BY deg DESC LIMIT 10
            RETURN n.title AS title,
                   [l IN labels(n) WHERE l <> 'WikiPage'][0] AS label,
                   deg
        """)
        in_rows = query(s, """
            MATCH (n:WikiPage)
            WITH n, size([(n)<-[r]-() | r]) AS deg
            ORDER BY deg DESC LIMIT 10
            RETURN n.title AS title,
                   [l IN labels(n) WHERE l <> 'WikiPage'][0] AS label,
                   deg
        """)

        def degree_table(rows, col_label, max_d):
            t = Table(box=box.SIMPLE, padding=(0, 1), show_header=True)
            t.add_column("#",       justify="right", style="dim", width=3)
            t.add_column("타이틀",  style="white",   min_width=18)
            t.add_column("레이블",  style="yellow",  min_width=12)
            t.add_column(col_label, justify="right", style="bold green", min_width=6)
            for i, row in enumerate(rows, 1):
                t.add_row(str(i), row["title"], row["label"] or "?", str(row["deg"]))
            return t

        max_out = out_rows[0]["deg"] if out_rows else 1
        max_in  = in_rows[0]["deg"]  if in_rows  else 1

        out_panel = Panel(degree_table(out_rows, "out", max_out),
                          title="[bold white]out-degree 상위 10", border_style="green")
        in_panel  = Panel(degree_table(in_rows, "in", max_in),
                          title="[bold white]in-degree 상위 10 (많이 참조)", border_style="green")

        console.print(Columns([out_panel, in_panel], equal=True))
        console.print()

        # ── 5. 관계 타입 수 by 노드 레이블 ───────────────────────────────────
        cross_rows = query(s, """
            MATCH (n:WikiPage)-[e]->()
            WITH [l IN labels(n) WHERE l <> 'WikiPage'][0] AS lbl, type(e) AS rel
            RETURN lbl, count(DISTINCT rel) AS rel_types, count(e) AS edges
            ORDER BY edges DESC
        """)

        cross_table = Table(box=box.SIMPLE, padding=(0, 1), show_header=True)
        cross_table.add_column("레이블",   style="bold yellow", min_width=14)
        cross_table.add_column("관계 종류", justify="right", style="cyan",  min_width=10)
        cross_table.add_column("총 엣지",   justify="right", style="white", min_width=10)
        cross_table.add_column("엣지 비율", justify="right", style="dim",   min_width=8)

        for row in cross_rows:
            cross_table.add_row(
                row["lbl"] or "?",
                f"{row['rel_types']:,}",
                f"{row['edges']:,}",
                f"{row['edges']/total_edges*100:.1f}%",
            )

        console.print(Panel(cross_table, title="[bold white]레이블별 관계 현황", border_style="blue"))
        console.print()

    driver.close()
    console.rule("[dim]끝[/dim]", style="dim")
    console.print()


if __name__ == "__main__":
    main()
