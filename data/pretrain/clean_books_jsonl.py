#!/usr/bin/env python3
"""
clean_books_jsonl.py
--------------------
Cleans BOOKS that are already extracted from PDF into JSONL (page-level or
whole-book records) -- the book equivalent of clean_finance_jsonl.py.

Put this file next to your book .jsonl files and run:

    python clean_books_jsonl.py

Every *.jsonl in the folder is processed. Results:
    ./cleaned_books/<same name>.jsonl      cleaned books (one record per book)
    ./cleaned_books/report.csv             per-book status, reason, word counts
    ./cleaned_books/removed/<name>.txt     (with --debug) every removed paragraph + reason

KEEPS   : chapters (headings + body), equations, worked examples, tables' text,
          preface / foreword / introduction, appendices, glossaries
REMOVES : cover / title / half-title pages, copyright & ISBN pages, dedication,
          table of contents, acknowledgements, "about the author", "also by",
          praise / endorsements, index, bibliography / references / further
          reading, end-notes & footnotes, page numbers, running headers/footers,
          publisher / pirate-site watermarks & ads, URL-only lines, scan garbage,
          duplicated paragraphs, hyphenation / line-wrap artefacts.

How records are turned into books
  1. records sharing url / doc_id / file / filename / path / title are one book
     (pages ordered by "page");
  2. otherwise, consecutive records are one book until "page" goes back down
     (page 1 starts a new book);
  3. records with no page and no id are treated as a whole book each.

Output record: same fields as the first record of the book (minus "page"),
with text, n_words, lang, lang_confidence, text_hash recomputed and n_pages added.
"""
import argparse
import csv
import hashlib
import json
import math
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


class Reject(Exception):
    pass


# --------------------------------------------------------------------------
# Generic helpers
# --------------------------------------------------------------------------
LIGATURES = str.maketrans({
    "ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st",
    "\u00ad": "", "\u200b": "", "\u200c": "", "\u200d": "", "\ufeff": "", "\u00a0": " ",
})
CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
MATH = re.compile(r"[=+−×÷∑∏∫√∞≈≠≤≥±∂∇∈∀∃αβγδεθλμπσφωΔΣΩ^_]")


def normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFC", text).translate(LIGATURES)   # NFC keeps math symbols intact
    text = CTRL.sub("", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    return text


def words(t: str) -> int:
    return len(t.split())


def sha(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def alpha_ratio(s: str) -> float:
    ns = re.sub(r"\s", "", s)
    return sum(c.isalpha() for c in ns) / len(ns) if ns else 0.0


def norm_edge(l: str) -> str:
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", l.strip().lower()))


def join_lines(lines):
    """Join wrapped lines of one paragraph, repairing hyphenation."""
    out = ""
    for t in lines:
        t = t.strip()
        if not t:
            continue
        if not out:
            out = t
        elif out.endswith("-") and len(out) > 1 and out[-2].isalpha() and t[:1].islower():
            out = out[:-1] + t
        else:
            out += " " + t
    return out


def lang_guess(text: str):
    toks = re.findall(r"[a-zà-ÿ']+", text[:200000].lower())
    if not toks:
        return "unknown", 0.0
    EN = {"the", "and", "of", "to", "in", "is", "that", "for", "with", "as", "are", "this", "by", "on", "be", "which"}
    FR = {"le", "la", "les", "de", "des", "du", "et", "en", "un", "une", "est", "que", "pour", "dans", "qui", "au", "sur", "pas"}
    en = sum(t in EN for t in toks)
    fr = sum(t in FR for t in toks)
    if (en + fr) / len(toks) < 0.08:
        return "other", 0.0
    return ("en", en / (en + fr)) if en >= fr else ("fr", fr / (en + fr))


# --------------------------------------------------------------------------
# Patterns
# --------------------------------------------------------------------------
PAGE_NUM_LINES = [
    re.compile(r"^\s*[-–—]\s*\d{1,4}\s*[-–—]\s*$"),
    re.compile(r"^\s*(page|p\.|pág\.?)\s*\d+(\s*(of|/|sur|de)\s*\d+)?\s*$", re.I),
    re.compile(r"^\s*\d{1,4}\s*(/|of)\s*\d{1,4}\s*$", re.I),
]
EDGE_NUM = re.compile(r"^\s*(\d{1,4}|[ivxlc]{1,6})\s*$")
LEADER = re.compile(r".*(\.{4,}|(\. ){4,})\s*(\d+|[ivxlc]+)?\s*$", re.I)

# heading vocabularies ------------------------------------------------------
SECTION_SKIP = {"references", "reference", "bibliography", "works cited", "further reading",
                "suggested reading", "recommended reading", "notes", "endnotes", "footnotes",
                "bibliographie", "références", "références bibliographiques", "pour aller plus loin",
                "lectures complémentaires", "reference list"}
SHORT_SKIP = {"acknowledgements", "acknowledgments", "acknowledgement", "acknowledgment", "remerciements",
              "dedication", "dédicace", "about this book", "disclaimer", "legal notice", "copyright",
              "copyright page", "title page", "half title", "about the series", "praise for",
              "endorsements", "what people are saying", "about the author", "about the authors",
              "about the editor", "about the editors", "about the publisher", "about the contributors",
              "list of contributors", "contributors", "also by", "other books by", "books by",
              "colophon", "advertisement", "a note on the type"}
TOEND = {"index", "subject index", "author index", "name index", "index of names", "about the author",
         "about the authors", "about the editor", "about the editors", "about the publisher",
         "about the contributors", "also by", "other books by", "books by", "colophon", "praise for",
         "endorsements", "list of contributors", "contributors"}
TOC_HEADS = {"contents", "table of contents", "table des matières", "sommaire", "brief contents",
             "detailed contents", "list of figures", "list of tables", "list of abbreviations",
             "liste des figures", "liste des tableaux", "abbreviations", "list of acronyms"}
CONTENT_HEADS = {"introduction", "preface", "foreword", "conclusion", "conclusions", "prologue", "epilogue",
                 "overview", "summary", "préface", "avant-propos", "postface", "afterword"}
REPEAT_OK = {"exercises", "summary", "key terms", "problems", "review questions", "questions",
             "learning objectives", "key points", "key takeaways", "examples", "example", "solutions"}

NUM_PREFIX = re.compile(r"^(?:\d+(?:\.\d+)*|[IVXLC]+|[A-Z])[.)]?\s+")
CHAPTER_RE = re.compile(
    r"^(chapter|chapitre|part|partie|section|unit|unité|module|lesson|leçon|appendix|annex|annexe|book|livre)"
    r"\s+([0-9]+|[ivxlc]+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|[a-z])\b.{0,70}$", re.I)
NUM_HEAD = re.compile(r"^\d{1,2}(\.\d{1,2})*\.?\s+[A-ZÀ-Ý][^.!?]{2,70}$")


def heading_key(s: str):
    s = s.strip().lstrip("#*_ ").rstrip("*_ ")
    if not s or len(s) > 70 or "\n" in s:
        return None
    s = NUM_PREFIX.sub("", s, count=1)
    return s.strip(" :.-—").lower() or None


def is_chapter_heading(s: str) -> bool:
    s = s.strip()
    if "\n" in s or len(s) > 90 or s.endswith((".", ",", ";")):
        return False
    if CHAPTER_RE.match(s) or NUM_HEAD.match(s) or heading_key(s) in CONTENT_HEADS:
        return True
    return s.isupper() and 1 <= words(s) <= 8 and bool(re.search(r"[A-ZÀ-Ý]{3}", s))


def is_toc_like(p: str) -> bool:
    if any(LEADER.match(l) for l in p.split("\n")):
        return True
    if words(p) > 25:
        return False
    return not re.search(r"[.!?]\s*$", p) or bool(re.search(r"\s\d{1,4}$", p))


# boilerplate -----------------------------------------------------------------
COPY_STRONG = re.compile(
    r"(©|\(c\)\s*\d{4}|copyright\s*(©|\(c\)|\d{4}|by\b)|all rights reserved|tous droits réservés|\bisbn\b|"
    r"library of congress|cataloguing[- ]in[- ]publication|cataloging[- ]in[- ]publication|"
    r"no part of this (book|publication|work)|first (published|edition|printing)|printed in|"
    r"british library|\bissn\b|\bdoi:\s*10\.|set in [A-Z]|typeset|cover design|moral rights|"
    r"printing history|imprint)", re.I)
PIRATE_AD = re.compile(
    r"(scanned by|downloaded from|z-?library|libgen|library genesis|t\.me/|telegram|this (e-?book|ebook) is "
    r"licensed|\bdrm\b|free ebooks?|ebooks? for free|pdf drive|bookzz|b-ok|vk\.com|"
    r"www\.\S+\.\S+|https?://\S+|\S+@\S+\.\S+)", re.I)
WEAK_AD = re.compile(
    r"(published by|publisher|typeset|kindle|newsletter|subscribe|sign up|follow us|visit our|"
    r"join our|get in touch|your feedback|errata|support the author|leave a review|buy the)", re.I)

YEAR = re.compile(r"\b(1[89]|20)\d{2}[a-z]?\b")
VENUE = re.compile(
    r"\b(Journal|Review|Quarterly|Working Paper|Press|Bulletin|Proceedings|Vol\.|No\.|pp?\.\s*\d|doi|eds?\.|"
    r"Mimeo|Discussion Paper|Staff Papers|Economic Papers|Washington|Cambridge|Basel|Oxford|NBER|SSRN|"
    r"Econometrica|Wiley|Springer|Routledge|Elsevier|Palgrave|Princeton|Harvard|Chicago|Sage)\b", re.I)
REF_START = re.compile(r"^\s*(\[\d+\]|\d+[.)]\s+)?[A-ZÀ-Ý][\w'’\-]+,\s+([A-Z]\.|[A-Z][a-z]+)")
REF_DASH = re.compile(r"^\s*[,_—–\-]{1,}\s*,?\s*(1[89]|20)\d{2}")


def is_ref_para(p: str) -> bool:
    return (words(p) < 130 and bool(YEAR.search(p)) and bool(VENUE.search(p))
            and bool(REF_START.match(p) or REF_DASH.match(p)))


# --------------------------------------------------------------------------
# Book-level cleaning
# --------------------------------------------------------------------------
def process_book(docs, kind, a, par_seen, removed, page_level=True):
    n = len(docs)
    front_n = min(12, max(3, int(n * 0.10))) if kind == "pdf" else 6
    back_n = 5 if kind == "pdf" else 3
    toc_zone = max(front_n, int(n * 0.15)) if kind == "pdf" else 6

    # ---- 1) page/chapter-level drops (cover, copyright, TOC, stubs) --------
    kept_docs = []
    for i, (label, paras) in enumerate(docs):
        if not paras:
            continue
        text = "\n\n".join(paras)
        w = words(text)
        why = None
        if page_level and (i < front_n or i >= n - back_n):
            if w < (40 if kind == "pdf" else 25):
                why = "stub_page"
            elif len(COPY_STRONG.findall(text)) >= 2 and w < 600:
                why = "copyright_page"
        if why is None and page_level and i < toc_zone:
            leaders = sum(1 for l in text.split("\n") if LEADER.match(l))
            if leaders >= 5:
                why = "toc_page"
            elif len(paras) >= 10 and all(words(p) <= 30 for p in paras) \
                    and sum(words(p) <= 10 for p in paras) / len(paras) >= 0.85:
                why = "toc_page"
        if why:
            removed.append((why, text[:300].replace("\n", " ")))
            continue
        kept_docs.append((label, paras))

    # ---- 2) flatten (join paragraphs broken across pages) ------------------
    flat = []
    for label, paras in kept_docs:
        for j, p in enumerate(paras):
            if (kind == "pdf" and j == 0 and flat and not is_chapter_heading(p)
                    and words(flat[-1]) >= 8 and not re.search(r"[.!?:;”\"')\]]\s*$", flat[-1])
                    and p[:1].islower() and "\n" not in flat[-1]):
                flat[-1] = join_lines([flat[-1], p])
            else:
                flat.append(p)

    # ---- 3) structural removal (references, notes, index, about-the-author...) ----
    N = len(flat)
    out, skip = [], None
    for idx, p in enumerate(flat):
        s = p.strip()
        key = heading_key(s)
        if skip == "end":
            removed.append(("back_matter", s[:200]))
            continue
        if skip == "toc":
            if is_toc_like(s):
                removed.append(("toc", s[:200]))
                continue
            skip = None
        elif skip == "chapter":
            if is_chapter_heading(s) and key not in SECTION_SKIP:
                skip = None
            else:
                removed.append(("references_or_notes", s[:200]))
                continue
        elif isinstance(skip, int):
            if is_chapter_heading(s):
                skip = None
            elif skip > 0:
                skip -= 1
                removed.append(("front_back_section", s[:200]))
                continue
            else:
                skip = None
        if key in TOEND:
            if idx > 0.6 * N:
                skip = "end"
                removed.append(("back_matter_heading", s))
                continue
            if key not in ("index", "subject index"):
                skip = 8
                removed.append(("front_back_section", s))
                continue
        if key in SECTION_SKIP:
            skip = "chapter"
            removed.append(("references_or_notes_heading", s))
            continue
        if key in SHORT_SKIP:
            skip = 8
            removed.append(("front_back_section", s))
            continue
        if key in TOC_HEADS:
            skip = "toc"
            removed.append(("toc_heading", s))
            continue
        out.append((idx, p))

    # ---- 4) paragraph-level noise ----------------------------------------
    repeated = Counter(norm_edge(p) for _, p in out if words(p) <= 10 and len(p) <= 80 and "\n" not in p)
    rep_thr = max(8, int(0.05 * n))
    final = []
    for idx, p in out:
        pos = idx / max(1, N)
        lines = [l for l in p.split("\n") if not LEADER.match(l)]          # dotted-leader residue
        p = "\n".join(lines).strip()
        if not p:
            continue
        w = words(p)
        why = None
        if EDGE_NUM.match(p) or any(r.match(p) for r in PAGE_NUM_LINES):
            why = "page_number"
        elif alpha_ratio(p) < 0.30 and not MATH.search(p):
            why = "non_text"
        elif w < 80 and COPY_STRONG.search(p) and (pos < 0.12 or pos > 0.85):
            why = "copyright_text"
        elif w < 40 and PIRATE_AD.search(p):
            why = "url_or_watermark"
        elif w < 50 and WEAK_AD.search(p) and (pos < 0.08 or pos > 0.92):
            why = "promo_or_publisher_text"
        elif is_ref_para(p):
            why = "reference_entry"
        elif (repeated[norm_edge(p)] >= rep_thr and "\n" not in p and not p.rstrip().endswith(".")
              and not is_chapter_heading(p) and heading_key(p) not in REPEAT_OK):
            why = "repeated_header"
        elif w >= 20 and a.dedupe:
            k = sha(re.sub(r"[^a-z0-9]", "", p.lower()))
            if k in par_seen:
                why = "duplicate_paragraph"
            else:
                par_seen.add(k)
        if why:
            removed.append((why, p[:200]))
        else:
            final.append(p)

    text = re.sub(r"\n{3,}", "\n\n", "\n\n".join(final)).strip()
    return text


def chunk_text(text, limit):
    if limit <= 0:
        return [text]
    chunks, cur, cw = [], [], 0
    for p in text.split("\n\n"):
        pw = words(p)
        if cur and cw + pw > limit:
            chunks.append("\n\n".join(cur))
            cur, cw = [], 0
        cur.append(p)
        cw += pw
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks




# --------------------------------------------------------------------------
# JSONL -> books
# --------------------------------------------------------------------------
HEAD_VOCAB = SECTION_SKIP | SHORT_SKIP | TOEND | TOC_HEADS | CONTENT_HEADS
CAPTION = re.compile(r"^(table|figure|fig\.|exhibit|chart|box|example|exercise|graph|schedule)\s*#", re.I)
FOOTNOTE_RE = re.compile(
    r"^\s*(\d{1,3}|[*†‡§])\s+(See|Cf\.?|Ibid|Id\.|Op\.? cit|Source|Note|For (a|an|example|details|more)|"
    r"Compare|Translated|Voir|Cf\b)", re.I)


def edge_lines(text):
    ls = [l.strip() for l in text.split("\n") if l.strip()]
    return ls[:3] + ls[-3:]


def is_isolated_heading(s: str) -> bool:
    s = s.strip()
    if not s or len(s) > 90:
        return False
    return heading_key(s) in HEAD_VOCAB or bool(CHAPTER_RE.match(s) and not s.endswith("."))


def soft_breaks(lines):
    """Page text with no blank lines: break paragraphs at 'short line ending a sentence'."""
    mx = max((len(l) for l in lines), default=0)
    out = []
    for i, l in enumerate(lines):
        out.append(l)
        if i + 1 < len(lines) and l.strip() and lines[i + 1].strip():
            if re.search(r"[.!?:”\"')]\s*$", l) and len(l) < 0.75 * mx and lines[i + 1].lstrip()[:1].isupper():
                out.append("")
    return out


def build_paragraphs(lines):
    if sum(1 for l in lines if not l.strip()) < len(lines) / 40:
        lines = soft_breaks(lines)
    paras, cur = [], []

    def flush():
        nonlocal cur
        if cur:
            avg = sum(len(x) for x in cur) / len(cur)
            paras.append("\n".join(cur) if len(cur) >= 3 and avg < 35 else join_lines(cur))
            cur = []

    for ln in lines:
        s = ln.strip()
        if not s:
            flush()
        elif is_isolated_heading(s):
            flush()
            paras.append(s)
        else:
            cur.append(s)
    flush()
    return paras


def header_set(book):
    c = Counter()
    for r in book:
        c.update(set(norm_edge(x) for x in edge_lines(r["_t"]) if 6 <= len(x) <= 90))
    thr = max(4, math.ceil(0.02 * len(book)))
    return {k for k, v in c.items() if v >= thr and heading_key(k) not in REPEAT_OK and not CAPTION.match(k)}


def page_to_paras(text, hf, a):
    lines = text.split("\n")
    ne = [i for i, l in enumerate(lines) if l.strip()]
    if not ne:
        return []
    edge = set(ne[:3] + ne[-3:])
    drop = set()
    for i in ne:
        s = lines[i]
        if any(p.match(s) for p in PAGE_NUM_LINES):
            drop.add(i)
        elif i in edge and (EDGE_NUM.match(s) or (6 <= len(s.strip()) <= 90 and norm_edge(s) in hf)):
            drop.add(i)
    if not a.keep_footnotes:
        cutoff = ne[int(len(ne) * 0.55)]
        for i in ne:
            if i >= cutoff and i not in drop and FOOTNOTE_RE.match(lines[i]):
                j = i
                while j < len(lines) and lines[j].strip():
                    drop.add(j)
                    j += 1
    return build_paragraphs([l for i, l in enumerate(lines) if i not in drop])


def whole_text_to_paras(text, a):
    lines = text.split("\n")
    c = Counter(norm_edge(l) for l in lines if 6 <= len(l.strip()) <= 80)
    thr = max(8, words(text) // 2500)
    hf = {k for k, v in c.items() if v >= thr and heading_key(k) not in REPEAT_OK
          and not CAPTION.match(k) and not k.endswith(".")}
    kept = [l for l in lines if not any(p.match(l) for p in PAGE_NUM_LINES)
            and not (len(l.strip()) >= 6 and norm_edge(l) in hf)]
    return build_paragraphs(kept)


def split_books(recs, gkeys):
    """-> list of (book_label, [records])"""
    keyed, order, unkeyed = defaultdict(list), [], []
    for r in recs:
        key = next((f"{k}={r[k]}" for k in gkeys if r.get(k)), None)
        if key:
            if key not in keyed:
                order.append(key)
            keyed[key].append(r)
        else:
            unkeyed.append(r)
    books = []
    for key in order:
        g = keyed[key]
        if all(isinstance(r.get("page"), int) for r in g):
            g = sorted(g, key=lambda r: (r["page"], r["_n"]))
        books.append((key, g))
    cur, prev = [], None
    for r in unkeyed:
        pg = r.get("page") if isinstance(r.get("page"), int) else None
        if pg is None:
            if cur:
                books.append((f"seq@{cur[0]['_n']}", cur))
                cur, prev = [], None
            books.append((f"record@{r['_n']}", [r]))
            continue
        if prev is not None and pg <= prev:
            books.append((f"seq@{cur[0]['_n']}", cur))
            cur = []
        cur.append(r)
        prev = pg
    if cur:
        books.append((f"seq@{cur[0]['_n']}", cur))
    return books


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=".", help="folder with the .jsonl files (default: current directory)")
    ap.add_argument("--glob", default="*.jsonl", help="which files to process (default: *.jsonl)")
    ap.add_argument("--out-dir", default="cleaned_books")
    ap.add_argument("--group-keys", default="url,doc_id,file,filename,path,title",
                    help="fields identifying one book (pages of a book share the same value)")
    ap.add_argument("--page-level", choices=["auto", "yes", "no"], default="auto",
                    help="treat records as pages (front/back-matter page rules). auto = >=4 records of <1500 words")
    ap.add_argument("--min-words", type=int, default=3000, help="reject books shorter than this after cleaning")
    ap.add_argument("--langs", default="en,fr", help="comma list of languages to keep ('' = all)")
    ap.add_argument("--chunk-words", type=int, default=0, help="split each book into chunks of ~N words (0 = whole book)")
    ap.add_argument("--keep-footnotes", action="store_true")
    ap.add_argument("--no-dedupe", dest="dedupe", action="store_false", help="keep duplicate paragraphs")
    ap.add_argument("--debug", action="store_true", help="write every removed paragraph to removed/<file>.txt")
    a = ap.parse_args()

    root = Path(a.dir).resolve()
    out_dir = root / a.out_dir
    out_dir.mkdir(exist_ok=True)
    if a.debug:
        (out_dir / "removed").mkdir(exist_ok=True)
    files = sorted(p for p in root.glob(a.glob) if p.is_file() and out_dir not in p.parents)
    if not files:
        sys.exit(f"No files matching {a.glob} in {root}")
    gkeys = [k for k in a.group_keys.split(",") if k]
    langs = {l.strip() for l in a.langs.split(",") if l.strip()}

    par_seen, seen_hash, report, total = set(), set(), [], Counter()
    for fi, path in enumerate(files, 1):
        print(f"[{fi}/{len(files)}] {path.name}", file=sys.stderr)
        recs = []
        with open(path, encoding="utf-8") as f:
            for n, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    total["bad_json"] += 1
                    continue
                if not isinstance(r, dict) or not isinstance(r.get("text"), str):
                    total["no_text"] += 1
                    continue
                r["_t"] = normalize(r["text"])
                r["_n"] = n
                recs.append(r)
        books = split_books(recs, gkeys)
        removed_all = []
        with open(out_dir / path.name, "w", encoding="utf-8") as out:
            for label, book in books:
                row = {"file": path.name, "book": label[:120], "status": "", "reason": "", "records": len(book),
                       "words_in": sum(words(r["_t"]) for r in book), "words_out": 0, "lang": ""}
                removed = []
                try:
                    wpr = sorted(words(r["_t"]) for r in book)[len(book) // 2]
                    page_level = (a.page_level == "yes" or
                                  (a.page_level == "auto" and len(book) >= 4 and wpr < 1500))
                    if page_level:
                        hf = header_set(book)
                        docs = [(f"rec {r['_n']}", page_to_paras(r["_t"], hf, a)) for r in book]
                    else:
                        docs = [(f"rec {r['_n']}", whole_text_to_paras(r["_t"], a)) for r in book]
                    text = process_book(docs, "pdf", a, par_seen, removed, page_level)
                    row["words_out"] = words(text)
                    lang, conf = lang_guess(text)
                    row["lang"] = lang
                    if row["words_out"] < a.min_words:
                        raise Reject("too_short_after_cleaning")
                    if langs and lang not in langs:
                        raise Reject(f"language:{lang}")
                    h = sha(text)
                    if h in seen_hash:
                        raise Reject("duplicate_book")
                    seen_hash.add(h)
                    base = {k: v for k, v in book[0].items() if not k.startswith("_") and k not in ("page",)}
                    for ci, c in enumerate(chunk_text(text, a.chunk_words)):
                        rec = dict(base)
                        rec.update({"text": c, "n_words": words(c), "lang": lang,
                                    "lang_confidence": round(conf, 3), "n_pages": len(book), "text_hash": sha(c)})
                        if a.chunk_words > 0:
                            rec["chunk"] = ci
                        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    row["status"] = "kept"
                    total["kept"] += 1
                    total["words_out"] += row["words_out"]
                except Reject as e:
                    row["status"], row["reason"] = "rejected", str(e)
                    total["rejected"] += 1
                except Exception as e:
                    row["status"], row["reason"] = "error", f"{e.__class__.__name__}: {e}"
                    total["error"] += 1
                removed_all += [(label, w, t) for w, t in removed]
                report.append(row)
                print(f"    {row['book'][:60]:60s} {row['status']:9s} {row['words_in']:>9,} -> {row['words_out']:>9,} "
                      f"{row['reason']}", file=sys.stderr)
        if a.debug:
            with open(out_dir / "removed" / (path.stem + ".txt"), "w", encoding="utf-8") as f:
                for label, why, t in removed_all:
                    f.write(f"[{why}] {t}\n")

    if report:
        with open(out_dir / "report.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(report[0].keys()))
            w.writeheader()
            w.writerows(report)
    print(f"\nkept={total['kept']} rejected={total['rejected']} errors={total['error']} "
          f"words_out={total['words_out']:,}\nOutput: {out_dir}", file=sys.stderr)


if __name__ == "__main__":
    main()
