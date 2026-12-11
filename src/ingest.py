"""Parse the official GDPR XHTML (EU Publications Office, CELEX 32016R0679) into
structure-aware chunks.

Chunking strategy
-----------------
* Articles: one chunk per numbered paragraph (e.g. Art. 17(1)); articles without
  numbered paragraphs become one chunk. A unit longer than MAX_CHUNK_WORDS is split
  into windows of whole lines (points (a), (b), ...), and every window repeats the
  paragraph's lead sentence so it stays understandable on its own.
* Recitals: one chunk per recital.
* Every chunk carries a header "Article 17 - Right to erasure ('right to be forgotten')"
  so that both BM25 and the embedding model see the article title.

Run:  python -m src.ingest
"""
import json
import re
import warnings

from bs4 import BeautifulSoup, Tag, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

from src import config

ART_ID = re.compile(r"^art_(\d+)$")
RCT_ID = re.compile(r"^rct_(\d+)$")
PARA_ID = re.compile(r"^(\d{3})\.(\d{3})$")


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()


def lines_of(elem: Tag) -> list[str]:
    """Text lines of an element in document order; a table row becomes one line."""
    lines = []
    for node in elem.find_all(["p", "tr"]):
        if node.name == "p" and node.find_parent("tr") is not None:
            continue  # handled with its row
        if node.name == "tr":
            if node.find("tr"):  # nested table: inner rows are handled separately
                cells = [clean(td.get_text(" ")) for td in node.find_all("td", recursive=False)]
                text = clean(cells[0]) if cells else ""
            else:
                text = clean(" ".join(td.get_text(" ") for td in node.find_all("td")))
        else:
            cls = " ".join(node.get("class", []))
            if "oj-ti-art" in cls or "oj-sti-art" in cls:
                continue
            text = clean(node.get_text(" "))
        if text:
            lines.append(text)
    return lines


def window(lines: list[str], max_words: int, repeat_lead: bool = True) -> list[str]:
    """Pack whole lines into windows of <= max_words; optionally repeat the lead line."""
    if sum(len(l.split()) for l in lines) <= max_words:
        return [" ".join(lines)]
    lead, rest = lines[0], lines[1:]
    base = [lead] if repeat_lead else []
    out, cur = [], [lead]
    for line in rest:
        if len(cur) > len(base) and sum(len(l.split()) for l in cur + [line]) > max_words:
            out.append(" ".join(cur))
            cur = list(base)
        cur.append(line)
    out.append(" ".join(cur))
    return out


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.;])\s+(?=[A-Z(])", text) if s]


def chapter_of(article: Tag) -> str:
    cpt = article.find_parent("div", id=re.compile(r"^cpt_[A-Z]+$"))
    if not cpt:
        return ""
    heads = [clean(p.get_text(" ")) for p in cpt.find_all("p", class_=["oj-ti-section-1", "oj-ti-section-2"], limit=2)]
    return " - ".join(heads)


def parse(path=config.RAW_GDPR) -> list[dict]:
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "lxml")
    for tag in soup.select(".oj-note-tag"):
        tag.decompose()  # footnote markers
    chunks = []

    for rct in soup.find_all("div", id=RCT_ID):
        n = int(RCT_ID.match(rct["id"]).group(1))
        text = " ".join(lines_of(rct))
        text = re.sub(r"^\(\d+\)\s*", "", text)
        for w, part in enumerate(window(sentences(text), config.MAX_CHUNK_WORDS, repeat_lead=False)):
            chunks.append({
                "id": f"rct{n}" + (f"_w{w}" if w else ""), "type": "recital", "article": None, "recital": n,
                "paragraph": None, "ref": f"Recital {n}", "title": f"Recital {n}",
                "chapter": "", "text": part,
            })

    for art in soup.find_all("div", id=ART_ID):
        n = int(ART_ID.match(art["id"]).group(1))
        title = clean(art.find("p", class_="oj-sti-art").get_text(" "))
        chapter = chapter_of(art)
        paras = [d for d in art.find_all("div", id=PARA_ID, recursive=False)]
        units = []
        if paras:
            for d in paras:
                p = int(PARA_ID.match(d["id"]).group(2))
                units.append((p, lines_of(d)))
        else:
            units.append((None, lines_of(art)))
        for p, lines in units:
            if not lines:
                continue
            ref = f"Art. {n}({p})" if p else f"Art. {n}"
            for w, part in enumerate(window(lines, config.MAX_CHUNK_WORDS)):
                cid = f"art{n}" + (f"_p{p}" if p else "") + (f"_w{w}" if w else "")
                chunks.append({
                    "id": cid, "type": "article", "article": n, "recital": None,
                    "paragraph": p, "ref": ref, "title": f"Article {n} - {title}",
                    "chapter": chapter, "text": part,
                })
    return chunks


def main():
    chunks = parse()
    config.CHUNKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(config.CHUNKS_PATH, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    arts = {c["article"] for c in chunks if c["type"] == "article"}
    rcts = {c["recital"] for c in chunks if c["type"] == "recital"}
    words = [len(c["text"].split()) for c in chunks]
    print(f"{len(chunks)} chunks | {len(arts)} articles | {len(rcts)} recitals | "
          f"words/chunk mean={sum(words)/len(words):.0f} max={max(words)}")


if __name__ == "__main__":
    main()
