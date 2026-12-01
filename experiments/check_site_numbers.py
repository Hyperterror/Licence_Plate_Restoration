"""Check every number on ``site/index.html`` against its source.

* Tables marked ``data-check="summary"``: each row's numbers (all cells but the
  row label, in order) must equal the numbers of one table row of
  ``docs/RESULTS_SUMMARY.md``.
* Every other number in the page text must occur in RESULTS_SUMMARY.md, in
  ``site/img/assets.json`` (values computed by ``make_site_assets``), or in the
  short list of non-result numbers below (section labels, sizes of fixed
  operators, the course code, dates).

    python -m experiments.check_site_numbers
"""

from __future__ import annotations

import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NUM = re.compile(r"[+\-]?\d[\d,]*(?:\.\d+)?")

# numbers that are labels or fixed definitions, not results
NON_RESULT = {
    "1", "2", "3", "4", "5", "6", "7", "8",          # stage numbers, Q1-Q3, list items
    "9", "11", "12",                                  # E9, E11, E12 experiment labels
    "7.404", "2026", "2014",                          # course code, year, Pan et al. 2014
    "0", "100", "1000",                               # "0 when ...", "100%", 1000 resamples
    "95",                                             # 95% CIs
    "50",                                             # "--pilot 50" in the commands
    "20",                                             # "--workers 20" in the commands
    "3.12",                                           # Python version
}


def norm(s: str) -> str:
    return (s.replace("−", "-").replace(" ", " ").replace("\xa0", " ")
            .replace("**", "").replace("`", ""))


def nums(s: str) -> list[str]:
    out = []
    for t in NUM.findall(norm(s)):
        t = t.replace(",", "")
        out.append(t)
    return out


def canon(t: str) -> str:
    t = t.lstrip("+")
    try:
        v = float(t)
    except ValueError:
        return t
    return repr(round(v, 6))


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tables: list[list[list[str]]] = []
        self.text: list[str] = []
        self._check = 0          # depth inside a data-check div
        self._depth = 0
        self._row: list[str] | None = None
        self._cell: list[str] | None = None
        self._skip = 0           # inside <script>/<style>/<pre>/<thead>/<code>

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "div":
            self._depth += 1
            if a.get("data-check") == "summary":
                self._check = self._depth
                self.tables.append([])
        if tag in ("script", "style", "pre", "thead", "code", "svg"):
            self._skip += 1
        if self._check and tag == "tr":
            self._row = []
        if self._check and tag in ("td",) and self._row is not None:
            self._cell = []

    def handle_endtag(self, tag):
        if tag in ("script", "style", "pre", "thead", "code", "svg"):
            self._skip -= 1
        if self._check and tag == "td" and self._cell is not None:
            self._row.append("".join(self._cell))
            self._cell = None
        if self._check and tag == "tr" and self._row is not None:
            if self._row:
                self.tables[-1].append(self._row)
            self._row = None
        if tag == "div":
            if self._check == self._depth:
                self._check = 0
            self._depth -= 1

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)
        elif not self._skip and not self._check:
            self.text.append(data)


def summary_rows(md: str) -> list[list[str]]:
    rows = []
    for line in md.splitlines():
        if line.startswith("|") and not re.match(r"^\|[-| ]+\|$", line):
            rows.append([c.strip() for c in line.strip().strip("|").split("|")])
    return rows


def flatten(x, out: set[str]) -> None:
    if isinstance(x, dict):
        for v in x.values():
            flatten(v, out)
    elif isinstance(x, list):
        for v in x:
            flatten(v, out)
    else:
        for t in nums(str(x)):
            out.add(canon(t))
            try:                                   # also its 1- and 2-decimal forms
                v = float(t)
                out.update({canon(f"{v:.1f}"), canon(f"{v:.2f}"), canon(f"{v:.3f}")})
            except ValueError:
                pass


def main() -> int:
    html = (ROOT / "site" / "index.html").read_text(encoding="utf-8")
    md = (ROOT / "docs" / "RESULTS_SUMMARY.md").read_text(encoding="utf-8")
    assets = json.loads((ROOT / "site" / "img" / "assets.json").read_text(encoding="utf-8"))
    page = Page()
    page.feed(html)

    srows = [[canon(t) for c in r[1:] for t in nums(c)] for r in summary_rows(md)]
    bad_rows, n_rows = [], 0
    for ti, table in enumerate(page.tables):
        for row in table:
            n_rows += 1
            key = [canon(t) for c in row[1:] for t in nums(c)]
            if key not in srows:
                bad_rows.append((ti, row))

    md_nums = {canon(t) for t in nums(md)}
    asset_nums: set[str] = set()
    flatten(assets, asset_nums)
    text = norm(" ".join(page.text))
    prose = [canon(t) for t in nums(text)]
    unmatched = sorted({t for t in prose if t not in md_nums and t not in asset_nums
                        and t not in {canon(x) for x in NON_RESULT}})

    print(f"summary tables: {len(page.tables)}, rows checked: {n_rows}, "
          f"rows without an exact summary match: {len(bad_rows)}")
    for ti, row in bad_rows:
        print(f"  table {ti}: {row}")
    print(f"prose numbers: {len(prose)} tokens, {len(set(prose))} distinct; "
          f"not found in summary / assets / label list: {len(unmatched)}")
    for t in unmatched:
        i = text.find(t.rstrip("0").rstrip(".") if "." in t else t)
        print(f"  {t}: ...{text[max(0, i - 60):i + 40]}...")
    return 1 if bad_rows or unmatched else 0


if __name__ == "__main__":
    sys.exit(main())
