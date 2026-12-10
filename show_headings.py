"""显示解析器在一份财报里认出了哪些标题，以及每个部分为什么从那里开始。

用法（在 analyst-copilot-v34 根目录、激活 .venv 后运行）：
  python show_headings.py <accession号>

读的是 store/cache 里已经下载好的原文，不会连 SEC，也不会改数据库。
"""
import sys

from copilot import config
from copilot.data import sections as S
from copilot.data.http import DiskCache
from copilot.store import db


def short(t, n=150):
    t = " ".join(str(t).split())
    return t if len(t) <= n else t[:n] + "..."


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return
    acc = sys.argv[1]
    con = db.connect(str(config.DB_PATH))
    row = con.execute("SELECT form, url, ticker, report_date FROM filings WHERE accession_no = ?", [acc]).fetchone()
    if not row:
        print(f"数据库里没有 {acc}")
        return
    form, url, ticker, date = row
    html = DiskCache(config.CACHE_DIR).get(url)
    if html is None:
        print("缓存里没有这份原文（可能还没下载）。")
        return

    base = form.replace("/A", "")
    items = S.TEN_K_ITEMS if base == "10-K" else S.TEN_Q_ITEMS
    lines = [x for x in S.html_to_lines(html, []) if not x.startswith(S.TABLE_MARK)]
    boundaries, candidates = S._find_headings(lines, items)
    print(f"{ticker} {form} {date}：共 {len(lines)} 行\n")

    print("== 被当成 Item 标题的行（这些行是各部分的边界）")
    name_at = {i: n for n, idx in candidates.items() for i in idx}
    for i in boundaries:
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        print(f"  第 {i:>5} 行  [{name_at.get(i, '-')}]  {short(lines[i], 120)}")
        print(f"             下一行：{short(nxt, 100)}")

    print("\n== 每个部分的候选起点（会选字数最多的那个）")
    for name, starts in candidates.items():
        for s in starts:
            a, e = S._span(s, boundaries, len(lines))
            chars = sum(len(x) for x in lines[a + 1:e])
            print(f"  {name:22} 第 {a:>5} 行 到 第 {e:>5} 行   约 {chars:>9,} 字符")

    print("\n== 后备规则用的标题（相邻的同名标题合并显示）")
    heads = [(i, n) for i, n in S._heading_positions(lines, boundaries) if n != "__item__"]
    groups = []
    for i, n in heads:
        if groups and groups[-1][0] == n:
            groups[-1][2] = i
            groups[-1][3] += 1
        else:
            groups.append([n, i, i, 1])
    for n, first, last, k in groups:
        where = f"第 {first} 行" if k == 1 else f"第 {first} 到 {last} 行，{k} 次"
        print(f"  {str(n):22} {where:28} {short(lines[first], 90)}")


if __name__ == "__main__":
    main()
