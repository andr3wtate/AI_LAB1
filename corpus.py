"""Rebuild the PostgreSQL 17 chapter 5 snapshot from the official HTML."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from urllib.parse import urljoin
from urllib.request import urlopen

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
BASE = "https://www.postgresql.org/docs/17/"
HTML = ROOT / ".cache/html"


def fetch(page):
    path = HTML / page
    if not path.exists():
        with urlopen(BASE + page, timeout=60) as response:
            path.write_bytes(response.read())
    return BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")


def clean(node):
    return " ".join(node.get_text().split())


def extract(page):
    soup = fetch(page)
    version = soup.select_one('a[accesskey="h"]')["title"]
    for noise in soup.select(".toc, a.id_link, .indexterm"):
        noise.decompose()
    # Process leaves first, so that a parent's text never repeats its descendants.
    rows = []
    for node in reversed(soup.select("div.sect1, div.sect2, div.sect3")):
        header = node.select_one(".titlepage")
        number, title = clean(header).split(". ", 1)
        header.decompose()
        url = BASE + page
        if number.count(".") > 1:
            url += "#" + node["id"]
        links = [urljoin(BASE + page, a["href"]) for a in node.select("a[href]")]
        for br in node.select("br"):
            br.replace_with(" ")
        for block in node.select("p, pre, li, dt, dd, td, th, h5, h6"):
            block.insert_after(" ")
        rows.append(dict(id=number, title=title, url=url, text=clean(node), links=links))
        node.extract()
    return version, rows[::-1]


def main():
    HTML.mkdir(exist_ok=True, parents=True)
    DATA.mkdir(exist_ok=True)
    chapter = fetch("ddl.html")
    pages = [a["href"] for a in chapter.select(".toc .sect1 a")]
    with ThreadPoolExecutor(max_workers=4) as pool:
        documents = list(pool.map(extract, pages))
    versions = {v for v, _ in documents}
    if len(versions) != 1 or len(pages) != 15:
        raise ValueError("Check chapter structure and versions before updating")
    rows = [row for _, sections in documents for row in sections]
    by_url = {row["url"]: row["id"] for row in rows}
    for row in rows:
        row["references"] = sorted({by_url[u] for u in row.pop("links") if u in by_url})
    corpus = dict(version=versions.pop(), source=BASE + "ddl.html", sections=rows)
    notice = fetch("legalnotice.html").select_one(".legalnotice")
    license_text = "\n\n".join(clean(p) for p in notice.select("p"))
    (DATA / "POSTGRESQL-LICENSE.txt").write_text(license_text + "\n", encoding="utf-8")
    (DATA / "corpus.json").write_text(
        json.dumps(corpus, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(corpus["version"], len(rows), "sections")


if __name__ == "__main__":
    main()
