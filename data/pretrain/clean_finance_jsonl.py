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
          abstracts / duplicated paragraphs, extraction noise, and (inside the text):
            - in-text citations of any kind: (Richard, 2007), [12], Smith et al. (2010) ...
            - section / list / equation numbering: "2.2. Data" -> "Data", "(i)", "(3)"
            - table / figure / section references and captions, numeric table rows
            - links, DOIs, e-mails
            - paper phrases: "This paper examines...", "The rest of the paper is organized as
              follows", "We thank...", "In this paper, we show that X" -> "X", future-research lines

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
# Prose scrubbing: citations, links, numbering, table/figure refs, paper phrases
# --------------------------------------------------------------------------
YEAR_RE = r"(?:1[89]|20)\d{2}[a-z]?"
NAMEWORD = r"[A-ZÀ-Ý][A-Za-zÀ-ÿ'’\-]+"
STOPCAP = (r"(?:In|On|As|By|See|From|This|These|That|Those|However|Moreover|Furthermore|Thus|Hence|Therefore|"
           r"But|And|Also|While|Although|Since|For|With|Following|According|Compared|Similar|Consistent|Unlike|"
           r"Using|Based|Both|Several|Many|Some|Most|Other|Recent|Earlier|Previous|Similarly|Then|When|Where|If|"
           r"It|Its|We|Our|At|To|Of|An|A|One|Two|Three|Such|Given|After|Before|During|Between|Among|Within|"
           r"Without|Under|Over|Across|Despite|Because|Whereas|Yet|So|Or|Nor|Not|No|Each|Every|All|Any|The|"
           r"Overall|Indeed|Finally|First|Second|Third|Instead|Rather|Still|Even|Only|Here|There|Their|His|Her)")
NAMES = (rf"(?:The\s+)?(?!{STOPCAP}\b){NAMEWORD}(?:\s+[A-Z]\.){{0,2}}"
         rf"(?:(?:\s*(?:,|and|&|et|und|y)\s+|\s+(?:of|on|for|de|du|des|von|van)\s+|\s+|-)(?!{STOPCAP}\b){NAMEWORD}){{0,5}}"
         rf"(?:\s+et\s+al\.?)?(?:['’]s)?")
YG = (rf"\(\s*{YEAR_RE}(?:\s*[,;/–\-]\s*(?:{YEAR_RE}|pp?\.\s*\d+(?:\s*[–\-]\s*\d+)?|[a-z]\b|\d+))*\s*\)")
NARR = rf"{NAMES}\s*{YG}"
NARR_LIST = rf"{NARR}(?:\s*(?:,|and|&|et)\s*{NARR})*"
VERBS = (r"(?:show|shows|showed|shown|find|finds|found|argue|argues|argued|document|documents|documented|"
         r"demonstrate|demonstrates|demonstrated|note|notes|noted|report|reports|reported|suggest|suggests|"
         r"suggested|claim|claims|claimed|propose|proposes|proposed|observe|observes|observed|conclude|"
         r"concludes|concluded|estimate|estimates|estimated|point out|points out|pointed out|stress|stresses|"
         r"stressed|emphasi[sz]es?|emphasi[sz]ed|maintain|maintains|maintained|contend|contends|posit|posits|"
         r"state|states|stated|assert|asserts|explain|explains|explained|predict|predicts|predicted|establish|"
         r"establishes|established|highlight|highlights|highlighted|confirm|confirms|confirmed|reveal|reveals|"
         r"revealed|indicate|indicates|indicated|assume|assumes|assumed|define|defines|defined|view|views|"
         r"viewed|see|sees|saw|discuss|discusses|discussed|describe|describes|described|put it|puts it)")

NAMES_CORE = (rf"(?!{STOPCAP}\b){NAMEWORD}(?:\s+[A-Z]\.){{0,2}}"
              rf"(?:(?:\s*(?:,|and|&|et|und|y)\s+|\s+(?:of|on|for|de|du|des|von|van)\s+|\s+|-)(?!{STOPCAP}\b){NAMEWORD}){{0,5}}")
_NOT_WORD = (r"(?!(?:the|a|an|this|that|these|those|is|are|was|were|has|have|had|to|of|in|on|for|with|and|or|but|"
             r"which|who|can|may|will|would|should|could|also|examine|examines|examined|study|studies|studied|use|"
             r"uses|used|apply|applies|applied|test|tests|tested|investigate|investigates|investigated|analy[sz]e|"
             r"analy[sz]es|analy[sz]ed|explore|explores|explored|compare|compares|compared)\b|"
             rf"{VERBS}\b)")
_NOUNS = (r"(?:models?|theorem|approach|framework|index|test|regression|method|estimator|criterion|ratio|formula|"
          r"equation|rule|curve|puzzle|paradox|hypothesis|specification|decomposition|filter|principle|statistic|"
          r"distribution|algorithm|metric|proxy|definition|classification|taxonomy|approximation|proposition|lemma|"
          r"inequality)")
MODEL_NOUN = re.compile(
    rf"(?:(?P<det>\b(?:[Tt]he|an?)\s+)(?P<n>{NAMES_CORE})|(?P<n2>{NAMES_CORE}['’]s))\s*{YG}\s+"
    rf"(?P<noun>(?:{_NOT_WORD}[A-Za-z\-]+\s+){{0,2}}{_NOUNS})\b")
INST_WORDS = (r"(?:Committee|Bank|Banks|Fund|IMF|OECD|BIS|ECB|Commission|Board|Reserve|Authority|Agency|Council|"
              r"Union|Institute|Ministry|Department|Association|Foundation|Nations|Forum|Treasury|Organi[sz]ation|"
              r"WTO|WHO|UNCTAD|UNDP|UN|EU|FSB|IOSCO|IAIS|BCEAO|Basel|FATF|Government|Parliament|Congress|Group)")
INST_START = re.compile(
    rf"^(?P<n>(?:The\s+)?(?:{NAMEWORD}\s+){{0,4}}{INST_WORDS}"
    rf"(?:\s+(?:of|on|for|and|the)\s+[A-Z]\w+(?:\s+[A-Z]\w+){{0,3}})*)\s*{YG}")
LEAD_IN = re.compile(
    rf"^(?:(?:According to|As (?:argued|noted|shown|documented|pointed out|discussed|described|reported|found|"
    rf"suggested|stated|observed|demonstrated|emphasi[sz]ed|highlighted|explained) by|Following|Consistent with|"
    rf"In line with|Building (?:up)?on|Like|Unlike|Similar to|In the spirit of|Drawing on|In|See|Per)\s+"
    rf"{NARR_LIST}\s*,?\s*|As\s+{NARR_LIST}\s+(?:also\s+)?(?:note[sd]?|argue[sd]?|show(?:s|ed|n)?|"
    rf"document(?:s|ed)?|point(?:s|ed)? out|observe[sd]?|suggest(?:s|ed)?|explain(?:s|ed)?|demonstrate[sd]?|"
    rf"find|finds|found|state[sd]?|emphasi[sz]e[sd]?|highlight(?:s|ed)?|put(?:s)? it|discuss(?:es|ed)?|"
    rf"describe[sd]?|report(?:s|ed)?)\s*,?\s*)")
SUBJ_THAT = re.compile(rf"^{NARR_LIST}\s*,?\s*(?:also\s+)?{VERBS}\s+that\s+")
AS_MID = re.compile(rf",?\s*\bas\s+{NARR_LIST}\s+(?:note[sd]?|argue[sd]?|show(?:s|ed|n)?|document(?:s|ed)?|"
                    r"point(?:s|ed)? out|observe[sd]?|suggest(?:s|ed)?|explain(?:s|ed)?|demonstrate[sd]?|"
                    r"find|finds|found|state[sd]?|discuss(?:es|ed)?|describe[sd]?|report(?:s|ed)?)\b")
AS_VERBED_BY = re.compile(
    rf",?\s*\b(?:(?:is|are|was|were|been|be|being)\s+)?(?:as\s+)?(?:documented|shown|noted|argued|discussed|described|reported|found|suggested|stated|"
    rf"observed|demonstrated|emphasi[sz]ed|highlighted|proposed|developed|introduced|defined|pioneered|"
    rf"advocated|popularized|analy[sz]ed|studied|examined|explored|estimated|used|applied)\s+(?:by|in)\s+{NARR_LIST}")
MID = re.compile(
    rf",?\s*(?:\b(?:as|see|cf\.|following|consistent with|in line with|in accordance with|according to|compare|"
    rf"unlike|like|similar to|contrary to|building on|by|from|in|per|of|and|or|with|to|than|using)\s+)?{NARR_LIST}")
ETAL = re.compile(rf"(?:,\s*)?(?:\b(?:by|from|in|and|of|with|than)\s+)?{NAMEWORD}\s+et\s+al\.?(?:['’]s)?")
LEAD_NARR_START = re.compile(rf"^\s*{NARR_LIST}")

MONTHS = {"january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov",
          "dec", "spring", "summer", "fall", "autumn", "winter"}
LOWER_OK = {"and", "&", "et", "de", "du", "des", "von", "van", "der", "del", "la", "le", "of", "on", "for", "the",
            "in", "a", "al", "y", "und", "e.g", "eg", "i.e", "ie", "see", "cf", "also", "vs", "versus", "example",
            "review", "compare", "by", "with", "from", "among", "per", "at", "to", "pp", "p", "chap", "ch", "ed",
            "eds", "forthcoming", "mimeo", "unpublished", "mimeographed", "processed", "draft", "press", "nd",
            "n.d", "but", "or", "generally", "especially", "esp", "for", "a", "an", "surveys", "survey", "overview",
            "discussion", "among", "others", "inter", "alia", "e", "g", "i", "etc"}


def is_citation_paren(inner: str) -> bool:
    if not re.search(rf"\b{YEAR_RE}\b|\bn\.d\.|forthcoming|in press", inner):
        return False
    if re.search(r"\b[A-Z]\d\b|\bQ[1-4]\b|\bH[12]\b", inner):
        return False
    caps = 0
    for t in re.findall(r"[A-Za-zÀ-ÿ'’\-\.]+|\d+", inner):
        tl = t.lower().strip(".")
        if re.fullmatch(YEAR_RE, t) or t.isdigit() or not tl:
            continue
        if tl in MONTHS:
            return False
        if tl in LOWER_OK:
            continue
        if t[0].isupper():
            caps += 1
            continue
        return False
    return caps >= 1


PAREN = re.compile(r"\(([^()]{1,220})\)")
BRACK = re.compile(r"\[([^\[\]]{1,140})\]")
NUMCITE = re.compile(r"^\s*\d{1,3}(?:\s*[,–\-]\s*\d{1,3})*\s*(?:,\s*(?:pp?\.|chap\.)\s*\d+(?:[–\-]\d+)?)?\s*$")
FOOTMARK = re.compile(r"(?<=[a-z]{2}[.,;])\d{1,2}(?=\s+[A-Z]|\s*$)")


def strip_parenthetical(s):
    s = PAREN.sub(lambda m: "" if is_citation_paren(m.group(1)) else m.group(0), s)
    s = BRACK.sub(lambda m: "" if NUMCITE.match(m.group(1)) or is_citation_paren(m.group(1)) else m.group(0), s)
    s = re.sub(r"[¹²³⁴⁵⁶⁷⁸⁹⁰]+", "", s)
    return FOOTMARK.sub("", s)


def cap(s):
    s = s.lstrip(" ,;:-–—")
    for i, c in enumerate(s):
        if c.isalpha():
            return s[:i] + c.upper() + s[i + 1:] if c.islower() else s
        if c.isdigit():
            return s
    return s


def strip_narrative(s):
    """Remove 'Smith (2010)' style citations. Returns None if the sentence cannot survive."""
    if not re.search(rf"\(\s*{YEAR_RE}|\bet al\b", s):
        return s
    s = MODEL_NOUN.sub(lambda m: (m.group("det") or "") + (m.group("n") or m.group("n2")) + " " + m.group("noun"), s)
    s = LEAD_IN.sub("", s, count=1)
    s = cap(s)
    s = SUBJ_THAT.sub("", s, count=1)
    s = cap(s)
    s = INST_START.sub(lambda m: m.group("n"), s, count=1)     # 'The Basel Committee (2010) introduced...' keeps the institution
    m = LEAD_NARR_START.match(s)
    if m:                                              # sentence is *about* a cited study
        rest = s[m.end():].lstrip(" ,")
        first = rest.split()[0] if rest else ""
        if not re.fullmatch(r"[a-z]+", first):
            return None
        subj = "One study" if first.endswith("s") and not first.endswith("ss") else "Researchers"
        s = f"{subj} {rest}"
    s = AS_MID.sub("", s)
    s = AS_VERBED_BY.sub("", s)
    s = MID.sub("", s)
    s = ETAL.sub("", s)
    return s


# ---- links -------------------------------------------------------------------
URL_RE = re.compile(
    r"(?:(?:https?|ftp)://|www\.)[^\s<>\"]+?(?=[.,;:)\]]*(?:\s|$))|"
    r"\b(?:doi:\s*)?10\.\d{4,9}/[^\s<>\"]+?(?=[.,;:)\]]*(?:\s|$))|"
    r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b|"
    r"\b[\w-]+\.(?:com|org|net|edu|gov|int|io)(?:/[^\s<>\"]*?)?(?=[.,;:)\]]*(?:\s|$))", re.I)

# ---- table / figure / section / equation references ---------------------------
TBL_ID = r"(?:[A-Z]\.?)?\d+[A-Za-z]?(?:[.\-–]\d+)*"
REF_WORD = (r"(?:Tables?|Figures?|Figs?\.|Panels?|Charts?|Exhibits?|Graphs?|Appendix|Appendices|Sections?|"
            r"Subsections?|Chapters?|Equations?|Eqs?\.)")
TBL_PAREN = re.compile(
    rf"\s*\((?:(?:see|cf\.?|e\.g\.,?|also|compare)\s+)*{REF_WORD}\s+\(?{TBL_ID}\)?"
    rf"(?:\s*(?:,|and|&|-|–|to)\s*(?:{REF_WORD}\s+)?\(?{TBL_ID}\)?)*(?:[^()]{{0,40}})?\)")
TBL_ASSHOWN = re.compile(
    rf",?\s*(?:as|which is|what is)\s+(?:also\s+)?(?:shown|reported|illustrated|depicted|presented|documented|"
    rf"summari[sz]ed|displayed|seen|detailed|described|discussed|explained|indicated|evident|visible|plotted|"
    rf"tabulated)\s+(?:in|by|on|from)\s+{REF_WORD}\s+\(?{TBL_ID}\)?(?:\s*(?:,|and|&)\s*\(?{TBL_ID}\)?)*")
TBL_SEE = re.compile(rf",?\s*\b(?:see|refer to|cf\.)\s+{REF_WORD}\s+\(?{TBL_ID}\)?")
SEC_REF = re.compile(
    rf",?\s*(?:\b(?:in|of|from|to|see|within|per|and|cf\.)\s+)?\b(?:Sections?|Subsections?|Chapters?|Appendix|"
    rf"Appendices)\s+{TBL_ID}\b")
TBL_BARE = re.compile(rf"\b(?P<w>Tables?|Figures?|Figs?\.|Panels?|Charts?|Exhibits?|Graphs?|Equations?|Eqs?\.)\s+\(?{TBL_ID}\)?"
                      rf"(?:\s*(?:,|and|&)\s*\(?{TBL_ID}\)?)*")
EQ_BARE = re.compile(r"\b(?:in|from|into|using|see|of|to|by)\s+\((\d{1,2}(?:\.\d{1,2})?)\)")
TBL_START = re.compile(
    rf"^\s*(?:{REF_WORD}\s+{TBL_ID}\b|Panels?\s+[A-Z]\b)")
ROADMAP_SEC = re.compile(
    r"\bSections?\s+(?:\d+|[IVX]+)\b.{0,100}\b(?:describes?|presents?|discusses?|reports?|concludes?|provides?|"
    r"outlines?|introduces?|reviews?|contains?|summari[sz]es?|offers?|turns? to|examines?|analy[sz]es?|explains?)\b")


def strip_refs(s):
    s = TBL_PAREN.sub("", s)
    s = TBL_ASSHOWN.sub("", s)
    s = TBL_SEE.sub("", s)
    s = SEC_REF.sub("", s)

    def word(m):
        w = m.group("w").lower()
        return "the equation" if w.startswith("eq") else "the table" if w.startswith("tab") else "the figure"

    s = TBL_BARE.sub(word, s)
    s = EQ_BARE.sub("", s)
    s = re.sub(r"\b(the)\s+(?:the)\b", r"\1", s, flags=re.I)
    return s


# ---- meta / "paper phrases" ------------------------------------------------------
LEAD_STRIPS = [re.compile(p, re.I) for p in [
    r"^(?:In|Within|Throughout|Across|Throughout)\s+(?:this|the present|the current|our)\s+"
    r"(?:paper|article|study|work|chapter|thesis|section|research|analysis)\s*,?\s*",
    r"^(?:(?:Overall|Importantly|Interestingly|Notably|Specifically|Empirically|Additionally|Also|Moreover|"
    r"Furthermore|In particular|First|Second|Third|Finally),?\s+)?(?:we|I)\s+(?:also\s+|further\s+|then\s+|"
    r"consistently\s+|robustly\s+)?(?:find|found|show|showed|shown|document|documented|demonstrate|demonstrated|"
    r"argue|argued|conclude|concluded|observe|observed|report|reported|establish|established|confirm|confirmed|"
    r"obtain|obtained|note|noted|highlight|highlighted|emphasi[sz]e|emphasi[sz]ed|stress|stressed|prove|proved|"
    r"derive|derived)\s+that\s+",
    r"^(?:Our|The|These|This)\s+(?:main |key |empirical |baseline |regression |theoretical |overall |preliminary |"
    r"central |principal )?(?:results?|findings?|estimates?|evidence|analysis|simulations?|calculations?)\s+"
    r"(?:also\s+)?(?:show|suggest|indicate|reveal|demonstrate|imply|confirm|document|support|illustrate|"
    r"highlight|point to)s?\s+that\s+",
    r"^To (?:the best of )?(?:our|my) knowledge,?\s*",
]]
BEST_KNOWLEDGE = re.compile(r",?\s*\bto the best of (?:our|my) knowledge,?\s*", re.I)
SEC_REL = re.compile(
    r",?\s*\bas\s+(?:discussed|noted|mentioned|shown|described|explained|argued|seen|stated|outlined|indicated|"
    r"detailed|documented)\s+(?:earlier|above|before|previously|below|later)"
    r"(?:\s+in\s+the\s+(?:paper|text|section|chapter))?\s*,?", re.I)
ABOVE_BELOW = re.compile(r"\s*\((?:see\s+)?(?:above|below)\)", re.I)

META_DROP = [re.compile(p, re.I) for p in [
    r"\b(?:this|the present|the current|our|my)\s+(?:paper|article|chapter|thesis|manuscript|essay|dissertation|"
    r"research paper)\b",
    r"^[^.]{0,60}\b(?:this|the present|the current|our|my)\s+(?:study|work|research|analysis|survey|review|"
    r"contribution|report)\b",
    r"\b(?:rest|remainder)\s+of\s+(?:this|the)\s+(?:paper|article|study|chapter|thesis|work|section)\b",
    r"\b(?:is|are)\s+(?:organi[sz]ed|structured|laid out|arranged|divided)\s+as follows\b",
    r"\b(?:purpose|aim|objective|goal|focus|motivation|contribution|novelty|scope|intent)\s+of\s+(?:this|the present|"
    r"the current|our)\b",
    r"\b(?:we|the authors?)\s+(?:thank|acknowledge)|\b(?:are|am)\s+grateful\b|\bhelpful\s+(?:comments|suggestions|"
    r"discussions)\b|\bremaining\s+errors\b|\ball\s+errors\b|\bviews\s+expressed\b|\bconflicts?\s+of\s+interest\b",
    r"\b(?:future\s+(?:research|work|studies|study)|further\s+research|left\s+for\s+(?:future|further))\b",
    r"\bcontribut\w+\s+to\s+(?:the|this)\s+(?:existing\s+)?(?:literature|body\s+of|debate|growing)\b",
    r"\bfills?\s+(?:a|this)\s+gap\b",
    r"\bwe\s+(?:leave|defer)\b",
    r"\b(?:in|see|refer to|turn to|discussed in|described in|presented in|reported in)\s+the\s+(?:next|following|"
    r"previous|preceding|subsequent|last|earlier|above|below|same)\s+(?:section|sections|chapter|subsection)\b",
    r"^(?:(?:In|Within)\s+[^,]{0,40},\s*)?(?:we|I)\s+(?:then\s+|also\s+|first\s+|next\s+|finally\s+)?"
    r"(?:examine|investigate|explore|analy[sz]e|study|contribute|thank|acknowledge|are grateful|would like|"
    r"organi[sz]e|proceed|turn to|begin|start|conclude by|outline|review|summari[sz]e|present|discuss|introduce|"
    r"describe|extend|revisit|ask|address|focus|aim|seek|try|propose to|hope|wish|leave|document)\b",
    r"^(?:Key\s?words?|Mots[- ]cl[ée]s|JEL(?:\s+(?:classification|codes?))?|Abstract|Acknowledg\w+)\s*[:.]",
]]
AVAIL = re.compile(r"\b(?:available|accessible|retrieved|accessed|downloaded|found|published|posted|hosted)\s+(?:online\s+)?(?:at|on|from|via)\b|\b(?:visit|website|webpage|web site|homepage)\b", re.I)
FIRST_PERSON_ALL = re.compile(r"^(?:(?:In|Within)\s+[^,]{0,60},\s*)?(?:We|I|Our|My)\b")
DANGLING_END = re.compile(
    r"\b(?:is|are|was|were|with|of|by|and|or|which|that|as|the|a|an|in|to|from|than|like|per|following|see|"
    r"cf|e\.g|i\.e)\s*[.!?]?$", re.I)
CAPTION_START = re.compile(
    r"^\s*(?:Tables?|Figures?|Figs?\.|Charts?|Graphs?|Panels?|Exhibits?|Maps?|Box)\s+[A-Z]?\d+[A-Za-z]?\s*[.:)\-–—]")
SOURCE_START = re.compile(r"^\s*(?:Sources?|Notes?|Source\(s\)|Sources?\s+and\s+notes?)\s*:")
KEYWORD_START = re.compile(r"^\s*(?:Key\s?words?|Mots[- ]cl[ée]s|JEL(?:\s+(?:classification|codes?))?)\s*[:.]", re.I)

# ---- numbering ---------------------------------------------------------------
LIST_MARK = re.compile(
    r"^(?:\d{1,2}[.)]|\(\d{1,2}\)|\([a-z]\)|\((?:i{1,3}|iv|v|vi{0,3}|ix|x)\)|[a-z][.)]|[•▪◦●■▶►\-–—])\s+(?=[A-Za-z\"“(])")
HEAD_NUM = re.compile(
    r"^(?:\d{1,2}(?:\.\d{1,2}){1,3}\.?|\d{1,2}|[IVXL]{1,5}\.|[A-H]\.|[A-H](?:\.\d{1,2})+\.?)\s+(?=[A-ZÀ-Ý])")
APP_HEAD = re.compile(r"^(?:Appendix|Annex|Appendice|Annexe)\s+[A-Z0-9]{1,3}[.:\-—]\s*(?=\S)", re.I)
EQ_NUM_END = re.compile(r"\s*\(\s*\d{1,2}(?:\.\d{1,2})?[a-z]?\s*\)\s*$")
INLINE_ENUM = re.compile(r"(?<=[\s:;,])\((?:[ivx]{1,4}|[a-h])\)\s+(?=[A-Za-z])")
MATHCH = re.compile(r"[=+−×÷∑∏∫√∞≈≠≤≥±∂∇∈∀∃αβγδεθλμπσφωΔΣΩ^_]")


def strip_numbering(lines):
    out, prev_ok = [], True
    for l in lines:
        s = l.strip()
        if not s:
            out.append(l)
            prev_ok = True
            continue
        new, stripped = s, False
        if prev_ok:
            m = LIST_MARK.match(s)
            if m:
                new, stripped = s[m.end():], True
            elif len(s) <= 110 and not re.search(r"[.!?;,]$", s):
                m = HEAD_NUM.match(s)
                if m:
                    new, stripped = s[m.end():], True
            m2 = APP_HEAD.match(new)
            if m2:
                new, stripped = new[m2.end():], True
        out.append(new)
        prev_ok = stripped or bool(re.search(r"[.!?:]$", s))
    return out


# ---- sentence / paragraph pipeline ---------------------------------------------
ABBR = ["e.g.", "i.e.", "et al.", "vs.", "cf.", "Fig.", "Figs.", "No.", "Eq.", "Eqs.", "pp.", "p.", "Mr.", "Dr.",
        "U.S.", "approx.", "resp.", "viz.", "Inc.", "Ltd.", "Co.", "St.", "Prof.", "Sec.", "Vol.", "ed.", "eds.", "ch."]


def split_sentences(t):
    for ab in ABBR:
        t = re.sub(r"(?<![A-Za-z])" + re.escape(ab), lambda m: m.group(0).replace(".", "\uE001"), t)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-Ý“\"'(\[])", t)
    return [p.replace("\uE001", ".") for p in parts]


def tidy(t):
    t = re.sub(r"\(\s*[,;:]?\s*\)", "", t)
    t = re.sub(r"\[\s*[,;:]?\s*\]", "", t)
    t = re.sub(r"\s+([,.;:!?])", r"\1", t)
    t = re.sub(r"([,;:])\s*([.])", r"\2", t)
    t = re.sub(r",\s*,", ",", t)
    t = re.sub(r"\(\s+", "(", t)
    t = re.sub(r"\s+\)", ")", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    return t.strip(" ,;:")


def is_prose(p):
    w = words(p)
    if w < 8 or alpha_ratio(p) < 0.60:
        return False
    return len(MATHCH.findall(p)) / w < 0.15


def scrub_sentence(s, a):
    s = s.strip()
    if not s:
        return None
    if not a.keep_numbering and (TBL_START.match(s) or ROADMAP_SEC.search(s)):
        return None
    orig, changed = s, False
    url_removed = False
    if not a.keep_links:
        s2 = URL_RE.sub("", s)
        url_removed, s = s2 != s, s2
    if not a.keep_numbering:
        s = strip_refs(s)
        s = INLINE_ENUM.sub("", s)
    if not a.keep_citations:
        s = strip_parenthetical(s)
        r = strip_narrative(s)
        if r is None:
            return None
        s = r
    if not a.keep_meta:
        s = BEST_KNOWLEDGE.sub(" ", s)
        s = SEC_REL.sub("", s)
        s = ABOVE_BELOW.sub("", s)
        for pat in LEAD_STRIPS:
            s = pat.sub("", s, count=1)
            s = cap(s)
        if any(p.search(s) for p in META_DROP):
            return None
        if a.strict_meta and FIRST_PERSON_ALL.match(s):
            return None
    s = tidy(s)
    changed = s != orig.strip()
    if not s:
        return None
    if url_removed and (AVAIL.search(s) or words(s) < 8 or re.search(r"\b(?:at|on|via|from|through|and)\s*[.]?$", s)):
        return None
    s = cap(s)
    if changed and (words(s) < 4 or DANGLING_END.search(s)):
        return None
    return s


def scrub_paragraph(p, a):
    """Returns cleaned paragraph ('' = drop)."""
    ns = re.sub(r"\s", "", p)
    if ns and words(p) >= 5 and "=" not in p and sum(c.isdigit() for c in ns) / len(ns) > 0.30:
        return ""                                                            # numeric table rows
    if not a.keep_numbering and (CAPTION_START.match(p) or SOURCE_START.match(p)) and words(p) < 80:
        return ""
    if not a.keep_meta and KEYWORD_START.match(p):
        return ""
    out = []
    for ln in p.split("\n"):
        if is_prose(ln):
            sents = [scrub_sentence(x, a) for x in split_sentences(ln)]
            ln = " ".join(x for x in sents if x)
        else:
            if not a.keep_links:
                ln = tidy(URL_RE.sub("", ln))
            if not a.keep_numbering:
                ln = EQ_NUM_END.sub("", ln)
        if ln.strip():
            out.append(ln.strip())
    res = "\n".join(out)
    return "" if words(res) < 3 and not re.search(r"[A-Za-z]{4}", res) else res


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

    # 5b) section numbers / list markers ("2.2. Data" -> "Data")
    if not a.keep_numbering:
        kept = strip_numbering(kept)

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
        para = scrub_paragraph(para, a)                             # citations, links, paper phrases, numbering
        if not para:
            continue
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
    ap.add_argument("--keep-citations", action="store_true", help="do not remove in-text citations")
    ap.add_argument("--keep-links", action="store_true", help="do not remove URLs / DOIs / e-mails")
    ap.add_argument("--keep-numbering", action="store_true",
                    help="keep section numbers, list markers, equation numbers, table/figure refs")
    ap.add_argument("--keep-meta", action="store_true",
                    help="keep 'this paper...' / roadmap / acknowledgement style sentences")
    ap.add_argument("--strict-meta", action="store_true",
                    help="also drop every sentence whose subject is 'we' / 'our' / 'I'")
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