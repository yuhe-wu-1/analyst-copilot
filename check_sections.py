"""检查一份财报被切成各部分（sections）是否正确。

用法（在 analyst-copilot-v34 根目录、激活 .venv 后运行）：
  python check_sections.py 2018-03-31                  # 找出这个日期的财报，显示 accession 号
  python check_sections.py <accession号>               # 每个部分的段数、开头、结尾，以及重叠检查
  python check_sections.py <accession号> risk_factors  # 在这个部分里均匀抽样，看边界从哪里开始跑偏
"""
import sys
from collections import Counter

from copilot.store import db

DB = "store/copilot.duckdb"


def short(t, n=110):
    t = " ".join(str(t).split())
    return t if len(t) <= n else t[:n] + "..."


def find_filings(con, text):
    f = con.execute("SELECT * FROM filings").df()
    rows = f[f.astype(str).apply(lambda r: text in " ".join(r), axis=1)]
    if rows.empty:
        print(f"没有找到包含 {text} 的财报。")
        return
    print(rows.to_string(index=False, max_colwidth=40))
    print("\n把上面的 accession 号作为参数再运行一次。")


def overview(secs):
    where = {}
    for name, paras in secs.items():
        print(f"\n== {name}: {len(paras)} 段")
        print("   开头:", short(paras[0]) if paras else "(空)")
        if len(paras) > 1:
            print("   结尾:", short(paras[-1]))
        for p in paras:
            key = " ".join(str(p).split())
            if len(key) > 80:  # 只比较长段落，短的标题重复很正常
                where.setdefault(key, set()).add(name)

    pairs = Counter(tuple(sorted(v)) for v in where.values() if len(v) > 1)
    examples = {}
    for text, v in where.items():
        if len(v) > 1:
            examples.setdefault(tuple(sorted(v)), []).append(text)
    print("\n== 重叠检查（同一段长文字出现在多个部分里）")
    if not pairs:
        print("   没有重叠")
    for k, n in pairs.most_common():
        print(f"   {' + '.join(k)}: {n} 段，例如：")
        for text in examples[k][:3]:
            print(f"      - {short(text, 130)}")


def sample(paras, name, k=15):
    print(f"== {name}: 共 {len(paras)} 段，均匀抽 {k} 段")
    step = max(1, len(paras) // k)
    for i in range(0, len(paras), step):
        print(f"  [{i:>4}] {short(paras[i], 140)}")
    if paras:
        print(f"  [{len(paras) - 1:>4}] {short(paras[-1], 140)}")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    con = db.connect(DB)
    arg = sys.argv[1]
    secs = db.load_sections(con, arg)
    if not secs:
        find_filings(con, arg)
        return
    if len(sys.argv) >= 3:
        name = sys.argv[2]
        if name not in secs:
            print(f"没有 {name}，可选：{', '.join(secs)}")
            return
        sample(secs[name], name)
    else:
        overview(secs)


if __name__ == "__main__":
    main()
