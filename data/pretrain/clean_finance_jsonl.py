#!/usr/bin/env python3
"""
clean_finance_jsonl.py
----------------------
Cleans a JSONL corpus of financial research papers for LLM pretraining.

KEEPS   : title, abstract, introduction, literature review, methodology,
          equations, results, discussion, conclusion, (useful) appendices
REMOVES : reference lists, author names, affiliations, copyright/licence
          notices, page numbers, running headers/footers, table of contents,
          acknowledgements, funding statements, publisher info, repeated
          abstracts / duplicated paragraphs, extraction noise.

Input record  : {"url","text","n_words","source","lang","lang_confidence",
                 "page","source_type","text_hash", ...}
Output record : same fields, with "text", "n_words", "text_hash" recomputed.

Usage
-----
Put this file in the folder containing your .jsonl files and run:

    python clean_finance_jsonl.py

Every *.jsonl in the current directory is cleaned. Results go to ./cleaned/<name>.jsonl
and removed records (with the reason) to ./cleaned/rejects/<name>.jsonl.
Options: --merge-pages (one record per paper), --appendix keep|drop|auto, --langs "en,fr",
         --dir PATH (another folder), --out-dir NAME, --keep-authors
"""
import argparse
import hashlib
import json
import math
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

# --------------------------------------------------------------------------
# Text normalisation
# --------------------------------------------------------------------------
LIGATURES = str.maketrans({
    "ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st",
    "\u00ad": "", "\u200b": "", "\u200c": "", "\u200d": "", "\ufeff": "", "\u00a0": " ",
})
CTRL = re.compile(r"[\x00-\x08\x0b\x0e-\x1f\x7f]")


def normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x0c", "\n")
    text = unicodedata.normalize("NFC", text).translate(LIGATURES)  # NFC keeps math symbols intact
    text = CTRL.sub("", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    return text


def words(text: str) -> int:
    return len(text.split())


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def alpha_ratio(s: str) -> float:
    ns = re.sub(r"\s", "", s)
    return sum(c.isalpha() for c in ns) / len(ns) if ns else 0.0


# --------------------------------------------------------------------------
# Section headings
# --------------------------------------------------------------------------
REF_HEADS = {"references", "reference", "bibliography", "works cited", "literature cited",
             "références", "bibliographie", "références bibliographiques", "reference list"}
SKIP_HEADS = {"acknowledgements", "acknowledgments", "acknowledgement", "acknowledgment",
              "remerciements", "funding", "funding statement", "funding information",
              "financial support", "conflict of interest", "conflicts of interest",
              "declaration of competing interest", "declaration of interest",
              "declarations of interest", "competing interests", "author contributions",
              "authors' contributions", "disclosure statement", "data availability statement",
              "ethics statement"}
TOC_HEADS = {"table of contents", "contents", "table des matières", "sommaire"}
ABSTRACT_HEADS = {"abstract", "résumé", "resume", "summary", "executive summary"}
INTRO_HEADS = {"introduction", "i. introduction", "1 introduction", "overview"}
KNOWN_HEADS = (REF_HEADS | SKIP_HEADS | TOC_HEADS | ABSTRACT_HEADS | INTRO_HEADS |
               {"conclusion", "conclusions", "discussion", "results", "methodology", "methods",
                "data", "literature review", "model", "empirical results", "notes", "footnotes",
                "conclusion and policy implications", "policy implications", "limitations"})

NUM_PREFIX = re.compile(r"^(?:\d+(?:\.\d+)*|[IVXLC]+|[A-Z])[.)]?\s+")
ABSTRACT_INLINE = re.compile(r"^\s*(abstract|résumé)\s*[:.\-—]\s*\S", re.I)
APPENDIX_HEAD = re.compile(r"^\s*(appendix|appendices|annex|annexe|appendice)\b.{0,70}$", re.I)


def heading_key(s: str):
    s = s.strip().lstrip("#*_ ").rstrip("*_ ")
    if not s or len(s) > 70:
        return None
    s = NUM_PREFIX.sub("", s, count=1)
    return s.strip(" :.-—").lower() or None


def looks_like_heading(s: str) -> bool:
    if len(s) > 70 or s.endswith((".", ",", ";")):
        return False
    if heading_key(s) in KNOWN_HEADS or APPENDIX_HEAD.match(s):
        return True
    return bool(re.match(r"^\d+(\.\d+)*\.?\s+[A-ZÀ-Ý]", s)) or (s.isupper() and len(s.split()) <= 8)


# --------------------------------------------------------------------------
# Noise patterns
# --------------------------------------------------------------------------
PAGE_NUM_LINES = [
    re.compile(r"^\s*[-–—]\s*\d{1,4}\s*[-–—]\s*$"),                       # - 45 -
    re.compile(r"^\s*(page|p\.|pág\.?)\s*\d+(\s*(of|/|sur|de)\s*\d+)?\s*$", re.I),
    re.compile(r"^\s*\d{1,4}\s*(/|of)\s*\d{1,4}\s*$", re.I),
]
EDGE_ONLY_NUM = re.compile(r"^\s*(\d{1,4}|[ivxlc]{1,6})\s*$")             # only used on page edges
LEADER = re.compile(r".*(\.{4,}|(\. ){4,})\s*\d+\s*$")                    # TOC dotted leaders
EMAIL = re.compile(r"\S+@\S+\.\S+")

BOILER = re.compile(
    r"(©|\(c\)\s*\d{4}|copyright\s*(©|\(c\)|\d{4}|by\b)|all rights reserved|tous droits réservés|"
    r"creative commons|licen[sc]ed under|downloaded from|this content downloaded|"
    r"electronic copy available|ssrn\.com/abstract|\bissn\b|\bisbn\b|journal homepage|"
    r"contents lists available|article history|jel (classification|codes?)|corresponding author|"
    r"views expressed|do not necessarily (represent|reflect)|doi\.org/|"
    r"^\s*(received|accepted|revised|available online)\b.*\d{4}|"
    r"^\s*(published|printed) (by|in)\b|^\s*WP/\d|^\s*(nber )?working paper( series| no\.?)\b|"
    r"\S+@\S+\.\S+)",
    re.I | re.M)

AFFIL = re.compile(
    r"\b(universit|université|college|department|département|school of|institute|institut|"
    r"faculty|faculté|laborator|business school|research (center|centre|department)|"
    r"center for|centre for|economics department)\b", re.I)
MARKER_LINE = re.compile(r"^\s*[\*†‡§¶\d]+\s+\S")                          # "1 University of ..."
CONNECTORS = {"and", "&", "et", "de", "van", "von", "der", "del", "da", "la", "le", "jr", "jr."}


def author_like(s: str) -> bool:
    toks = [t for t in re.findall(r"[^\s,]+", s) if t.lower() not in CONNECTORS]
    if not toks or len(toks) > 7 or re.search(r"[:;=%$]|\d{3,}", s):
        return False
    return all(t[0].isupper() or re.fullmatch(r"[A-Z]\.", t) for t in toks)


# --------------------------------------------------------------------------
# Reference-list detection (for pages whose heading is on a previous page)
# --------------------------------------------------------------------------
YEAR = re.compile(r"\b(1[89]|20)\d{2}[a-z]?\b")
VENUE = re.compile(
    r"\b(Journal|Review|Quarterly|Working Paper|Press|Bulletin|Proceedings|Vol\.|No\.|pp?\.\s*\d|"
    r"doi|eds?\.|Mimeo|Discussion Paper|Staff Papers|Economic Papers|Washington|Cambridge|Basel|"
    r"Oxford|NBER|SSRN|Econometrica)\b", re.I)
REF_START = re.compile(r"^\s*(\[\d+\]|\d+\.\s+)?[A-ZÀ-Ý][\w'’\-]+,\s+([A-Z]\.|[A-Z][a-z]+)")
REF_DASH = re.compile(r"^\s*[,_—–\-]{1,}\s*,?\s*(1[89]|20)\d{2}")


def is_reference_page(text: str) -> bool:
    paras = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(paras) >= 3:
        hits = sum(1 for p in paras
                   if YEAR.search(p) and VENUE.search(p) and (REF_START.match(p) or REF_DASH.match(p)))
        if hits / len(paras) >= 0.5:
            return True
    w = words(text)
    if w >= 40:
        return len(YEAR.findall(text)) / w > 0.04 and len(VENUE.findall(text)) / w > 0.02
    return False


def appendix_ok(text: str, min_words: int = 40) -> bool:
    """Keep appendices that are prose/derivations; drop pure data tables."""
    if words(text) < min_words:
        return False
    ns = re.sub(r"\s", "", text)
    digits = sum(c.isdigit() for c in ns)
    return digits / max(1, len(ns)) <= 0.35 and alpha_ratio(text) >= 0.45


# --------------------------------------------------------------------------
# Layout helpers
# --------------------------------------------------------------------------
def norm_edge(l: str) -> str:
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", l.strip().lower()))


def edge_lines(text: str):
    ls = [l.strip() for l in text.split("\n") if l.strip()]
    return ls[:3] + ls[-3:]


def joinable(prev: str, nxt: str) -> bool:
    p, n = prev.rstrip(), nxt.lstrip()
    if len(p) < 30 or not n or p[-1] in ".:;?!]}%" or not n[0].islower():
        return False
    return alpha_ratio(p) > 0.7 and alpha_ratio(n) > 0.7


def unwrap(lines):
    out = []
    for ln in lines:
        if out and joinable(out[-1], ln):
            prev = out[-1].rstrip()
            if prev.endswith("-") and len(prev) > 1 and prev[-2].isalpha():
                out[-1] = prev[:-1] + ln.lstrip()          # de-hyphenate line breaks
            else:
                out[-1] = prev + " " + ln.lstrip()
        else:
            out.append(ln)
    return out


def strip_front_matter(lines):
    """Remove author / affiliation / e-mail lines between the title and abstract (first page)."""
    idx = None
    for i, l in enumerate(lines[:80]):
        s = l.strip()
        if heading_key(s) in ABSTRACT_HEADS | INTRO_HEADS or ABSTRACT_INLINE.match(s):
            idx = i
            break
    if not idx:
        return lines
    out, seen_title, after = [], False, False
    for l in lines[:idx]:
        s = l.strip()
        if not s:
            out.append(l)
            continue
        if after:
            if author_like(s) or AFFIL.search(s) or EMAIL.search(s) or MARKER_LINE.match(s) or len(s) <= 3:
                continue
            out.append(l)
            continue
        if EMAIL.search(s) or (seen_title and (author_like(s) or AFFIL.search(s))):
            after = True
            continue
        out.append(l)
        seen_title = True
    return out + lines[idx:]


# --------------------------------------------------------------------------
# Per-page processing
# --------------------------------------------------------------------------
def process_page(text, st, a, hf_set, par_seen):
    """Returns (clean_text | None, reject_reason | None). `st` is the per-document state."""
    lines = text.split("\n")
    nonempty = [i for i, l in enumerate(lines) if l.strip()]
    if not nonempty:
        return None, "empty"

    # 1) table-of-contents page
    leaders = sum(1 for l in lines if LEADER.match(l))
    if leaders >= 5 and leaders / len(nonempty) >= 0.3:
        return None, "toc_page"

    # 2) reference-list page (no heading on this page)
    if not st["in_refs"] and is_reference_page(text):
        st["in_refs"] = True
        return None, "reference_page"

    # 3) page numbers + running headers/footers
    edge = set(nonempty[:3] + nonempty[-3:])
    drop = set()
    for i in nonempty:
        s = lines[i]
        if any(p.match(s) for p in PAGE_NUM_LINES):
            drop.add(i)
        elif i in edge and (EDGE_ONLY_NUM.match(s) or (len(s.strip()) >= 6 and norm_edge(s) in hf_set)):
            drop.add(i)
        elif LEADER.match(s):
            drop.add(i)

    # 4) section state machine (references / acknowledgements / appendix)
    kept, app = [], []
    for i, l in enumerate(lines):
        if i in drop:
            continue
        s = l.strip()
        if st["in_refs"]:
            if APPENDIX_HEAD.match(s):
                st["in_refs"], st["in_appendix"] = False, True
                app.append(l)
            continue
        if st["skip_left"] > 0:
            if s and looks_like_heading(s):
                st["skip_left"] = 0
            else:
                if s:
                    st["skip_left"] -= 1
                continue
        key = heading_key(s)
        if key in REF_HEADS:
            st["in_refs"] = True
            continue
        if key in SKIP_HEADS:
            st["skip_left"] = a.skip_lines
            continue
        if key in TOC_HEADS:
            continue
        if APPENDIX_HEAD.match(s):
            st["in_appendix"] = True
        (app if st["in_appendix"] else kept).append(l)

    if app:
        if a.appendix == "keep" or (a.appendix == "auto" and appendix_ok("\n".join(app))):
            kept += app

    # 5) author / affiliation block (first page of a document only)
    if st["first"] and not a.keep_authors:
        kept = strip_front_matter(kept)

    # 6) paragraph-level clean-up
    paras = [p for p in re.split(r"\n\s*\n", "\n".join(kept)) if p.strip()]
    out = []
    for p in paras:
        pl = [x for x in p.split("\n") if x.strip()]
        if any(BOILER.search(x) for x in pl):
            if words(p) < 70:
                continue                                            # whole boilerplate paragraph
            pl = [x for x in pl if not BOILER.search(x)]
            if not pl:
                continue
        pl = unwrap(pl)
        para = "\n".join(x.strip() for x in pl)
        if words(para) >= 25:                                       # repeated abstracts / duplicate paragraphs
            k = sha(re.sub(r"[^a-z0-9]", "", para.lower()))
            if k in par_seen:
                continue
            par_seen.add(k)
        out.append(para)

    result = re.sub(r"\n{3,}", "\n\n", "\n\n".join(out)).strip()
    st["first"] = False
    if not result:
        return None, "empty_after_cleaning"
    return result, None


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def clean_file(in_path, out_path, rej_path, a, gkeys, langs, global_par_seen, total):
    stats, rejects = Counter(), []

    # ---- load -------------------------------------------------------------
    recs = []
    with open(in_path, encoding="utf-8") as f:
        for n, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                stats["bad_json"] += 1
                continue
            if not isinstance(r, dict) or not isinstance(r.get("text"), str):
                stats["no_text"] += 1
                continue
            r["_t"] = normalize(r["text"])
            key = next((f"{k}:{r[k]}" for k in gkeys if r.get(k)), None)
            r["_g"] = key or f"__single__{n}"
            r["_grouped"] = key is not None
            r["_n"] = n
            recs.append(r)
    stats["input"] = len(recs)

    groups = defaultdict(list)
    for r in recs:
        groups[r["_g"]].append(r)
    for g in groups.values():
        g.sort(key=lambda r: (r.get("page") if isinstance(r.get("page"), int) else 10**9, r["_n"]))

    # ---- header/footer statistics ----------------------------------------
    global_edges = Counter()
    for r in recs:
        if not r["_grouped"]:
            for l in set(norm_edge(x) for x in edge_lines(r["_t"]) if len(x) >= 6):
                global_edges[l] += 1
    global_hf = {k for k, c in global_edges.items() if c >= a.global_hf_min}

    group_hf = {}
    for gk, g in groups.items():
        if not g[0]["_grouped"] or len(g) < 4:
            continue
        c = Counter()
        for r in g:
            for l in set(norm_edge(x) for x in edge_lines(r["_t"]) if len(x) >= 6):
                c[l] += 1
        thr = max(3, math.ceil(0.4 * len(g)))
        group_hf[gk] = {k for k, v in c.items() if v >= thr}

    # ---- clean --------------------------------------------------------------
    results = {}
    for gk, g in groups.items():
        st = {"in_refs": False, "in_appendix": False, "skip_left": 0, "first": True}
        par_seen = global_par_seen if a.dedupe_scope == "global" else set()
        hf = group_hf.get(gk, set()) | global_hf
        for r in g:
            reason, cleaned = None, None
            if langs and r.get("lang") and r["lang"] not in langs:
                reason = "language"
            elif langs and r.get("lang_confidence") is not None and r["lang_confidence"] < a.min_lang_conf:
                reason = "low_lang_conf"
            if reason is None:
                cleaned, reason = process_page(r["_t"], st, a, hf, par_seen)
            if reason is None and not a.merge_pages:
                if words(cleaned) < a.min_words:
                    reason = "too_short"
                elif alpha_ratio(cleaned) < a.min_alpha:
                    reason = "low_alpha_ratio"
            if reason:
                stats["rejected_" + reason] += 1
                rejects.append({"reason": reason, **{k: v for k, v in r.items() if not k.startswith("_")}})
                continue
            results[r["_n"]] = (gk, r, cleaned)

    # ---- assemble output ----------------------------------------------------
    outputs = []
    if a.merge_pages:
        merged = defaultdict(list)
        for n in sorted(results):
            gk, r, c = results[n]
            merged[gk].append((r, c))
        for gk, items in merged.items():
            first = items[0][0]
            text = "\n\n".join(c for _, c in items)
            if words(text) < a.min_words or alpha_ratio(text) < a.min_alpha:
                stats["rejected_doc_quality"] += 1
                continue
            rec = {k: v for k, v in first.items() if not k.startswith("_") and k != "page"}
            outputs.append((first["_n"], rec, text))
    else:
        for n in sorted(results):
            _, r, c = results[n]
            rec = {k: v for k, v in r.items() if not k.startswith("_")}
            outputs.append((n, rec, c))

    seen_hash = set()
    with open(out_path, "w", encoding="utf-8") as out:
        for _, rec, text in sorted(outputs, key=lambda x: x[0]):
            h = sha(text)
            if h in seen_hash:
                stats["rejected_duplicate_text"] += 1
                continue
            seen_hash.add(h)
            rec["text"], rec["n_words"], rec["text_hash"] = text, words(text), h
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stats["kept"] += 1

    with open(rej_path, "w", encoding="utf-8") as f:
        for r in rejects:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    total.update(stats)
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=".", help="folder containing the .jsonl files (default: current directory)")
    ap.add_argument("--out-dir", default="cleaned", help="output sub-folder (default: cleaned)")
    ap.add_argument("--group-keys", default="url,doc_id,file,filename,path",
                    help="fields identifying a document; pages of the same doc are processed together")
    ap.add_argument("--appendix", choices=["auto", "keep", "drop"], default="auto")
    ap.add_argument("--min-words", type=int, default=30)
    ap.add_argument("--min-alpha", type=float, default=0.40, help="min share of letters among non-space chars")
    ap.add_argument("--langs", default="en,fr", help="comma list of languages to keep ('' = all)")
    ap.add_argument("--min-lang-conf", type=float, default=0.5)
    ap.add_argument("--skip-lines", type=int, default=25, help="max lines removed after an acknowledgement/funding heading")
    ap.add_argument("--global-hf-min", type=int, default=25,
                    help="for records without doc id: edge lines repeated >= N times are headers/footers")
    ap.add_argument("--dedupe-scope", choices=["group", "global"], default="global",
                    help="global = duplicate paragraphs are removed across ALL files")
    ap.add_argument("--merge-pages", action="store_true", help="output one record per document")
    ap.add_argument("--keep-authors", action="store_true", help="do not strip author/affiliation block")
    a = ap.parse_args()

    root = Path(a.dir).resolve()
    out_dir = root / a.out_dir
    rej_dir = out_dir / "rejects"
    out_dir.mkdir(exist_ok=True)
    rej_dir.mkdir(exist_ok=True)

    files = sorted(p for p in root.glob("*.jsonl") if p.is_file())
    if not files:
        sys.exit(f"No .jsonl files found in {root}")

    gkeys = [k for k in a.group_keys.split(",") if k]
    langs = {l.strip() for l in a.langs.split(",") if l.strip()}
    global_par_seen, total = set(), Counter()

    for p in files:
        print(f"[{files.index(p) + 1}/{len(files)}] {p.name}", file=sys.stderr)
        s = clean_file(p, out_dir / p.name, rej_dir / p.name, a, gkeys, langs, global_par_seen, total)
        print("    " + ", ".join(f"{k}={v}" for k, v in sorted(s.items())), file=sys.stderr)

    print("\n---- TOTAL ----", file=sys.stderr)
    for k, v in sorted(total.items()):
        print(f"{k:32s}{v}", file=sys.stderr)
    print(f"\nCleaned files : {out_dir}\nRejected rows : {rej_dir}", file=sys.stderr)


if __name__ == "__main__":
    main()