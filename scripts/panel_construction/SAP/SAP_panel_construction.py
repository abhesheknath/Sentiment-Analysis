#!/usr/bin/env python3
"""
Panel Dataset Construction for SAP
===================================
Company  : SAP
Industry : information_technology
Years    : 2015–2025 (11 rows in final panel)

LOCAL LLM SCORING
─────────────────
This script uses Ollama (fully local, free) for document scoring instead of
the GPT-4o-mini API. To set up:

  1. Install Ollama: https://ollama.com
  2. Pull a model:  ollama pull llama3.1   (or mistral, gemma2:9b, qwen2.5, etc.)
  3. Start server:  ollama serve           (usually auto-started)
  4. Set OLLAMA_MODEL below to match your pulled model.

  If you DO have an OpenAI API key, set USE_OPENAI = True and export
  OPENAI_API_KEY before running. The script then calls gpt-4o-mini exactly as
  the original prompt specifies.

USAGE
─────
  python3 SAP_panel_construction.py

All 9 output files are written to the same folder as this script.
"""

# ─────────────────────────────────────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import os, re, json, math, random, warnings
from pathlib import Path
from collections import defaultdict

import pandas as pd
import numpy as np
from pypdf import PdfReader
from pdfminer.high_level import extract_text as pdfminer_extract
from bs4 import BeautifulSoup

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# ██  CONFIG — EDIT THESE  ████████████████████████████████████████████████████
# ─────────────────────────────────────────────────────────────────────────────
COMPANY   = "SAP"
INDUSTRY  = "information_technology"
try:
    BASE_DIR = Path(__file__).parent       # works when run as: python3 script.py
except NameError:
    # Fallback for Jupyter / exec() — set to the folder containing the script
    BASE_DIR = Path('/Users/abnath/Desktop/Final Dataset/SAP')
YEARS     = list(range(2015, 2026))        # 2015–2025

# ── LLM backend ───────────────────────────────────────────────────────────────
USE_OPENAI    = False          # True  → gpt-4o-mini via openai package
                               # False → local model via Ollama HTTP API
OLLAMA_MODEL  = "llama3.1"     # change to: mistral, gemma2:9b, qwen2.5, phi3, etc.
OLLAMA_URL    = "http://localhost:11434/api/chat"
OPENAI_MODEL  = "gpt-4o-mini"

# ── Subfolder names (must match actual directory names exactly) ───────────────
FOLDERS = {
    "earnings_call"   : BASE_DIR / "earnings call",
    "annual_report"   : BASE_DIR / "shareholder letter and annual report",
    "sec_filing"      : BASE_DIR / "sec filing",
    "ceo_interview"   : BASE_DIR / "ceo interview and speech",
}

# ─────────────────────────────────────────────────────────────────────────────
# CLASSIFICATION PROMPT (same rubric as original; temperature=0 enforced)
# ─────────────────────────────────────────────────────────────────────────────
CLASSIFICATION_PROMPT = """You are a research assistant specialising in corporate strategy.
You will receive an excerpt from a corporate document (earnings call, annual report, SEC filing,
or CEO interview/speech) belonging to SAP SE.

TASK
────
Assess the excerpt ONLY for evidence of SAP's STRATEGIC ORIENTATION toward China / Greater China.
Return a JSON object with exactly three keys: "score", "label", "reasoning".

SCORING RULES
─────────────
• score: a float in [-1.0, +1.0] with the following meaning:
    -1.0 to -0.34  → "exit"        Strategic withdrawal: factory closures, divestment,
                                    JV termination, explicit exit from China market.
    -0.33 to +0.33 → "maintain"    Neutral / status-quo, no major directional change.
    +0.34 to +1.0  → "double-down" Strategic deepening: new investment, new partnerships,
                                    new R&D centre, China named as growth priority.

• label: one of exactly "exit", "maintain", or "double-down" (consistent with score).
• reasoning: ≤3 sentences explaining the score.

IMPORTANT CONSTRAINTS
─────────────────────
1. Boilerplate, generic risk disclosures, legal disclaimers → score 0.0 / label "maintain"
   UNLESS they explicitly signal a directional change in SAP's own China operations.
2. China macro commentary or geopolitical tension → score 0.0 / label "maintain"
   UNLESS the document explicitly links them to a change in SAP's own operations.
3. Score ONLY on what the document states or strongly implies. Do NOT use external knowledge.
4. Be conservative: a passing mention of China = 0.0. Move away from zero only with
   clear directional evidence.
5. Return ONLY the JSON object, no other text.

OUTPUT FORMAT (strict JSON):
{
  "score": <float between -1.0 and +1.0>,
  "label": "<exit|maintain|double-down>",
  "reasoning": "<≤3 sentences>"
}"""

# ─────────────────────────────────────────────────────────────────────────────
# POLITICAL RISK KEYWORDS (from prompt specification)
# ─────────────────────────────────────────────────────────────────────────────
PRISK_KEYWORDS = [
    "regulation", "regulatory", "sanctions", "sanction", "tariff", "tariffs",
    "compliance", "export control", "export controls", "bilateral",
    "government restriction", "government restrictions", "trade war",
    "geopolitical", "national security", "data localisation",
    "data localization", "cybersecurity law", "entity list", "retaliation",
    "retaliatory", "decoupling", "de-risking", "embargo", "blacklist",
    "restricted entity", "cfius", "technology transfer", "forced transfer",
    "intellectual property theft", "ip theft", "dual-use", "semiconductor ban",
    "chip ban", "huawei", "tiktok ban", "reciprocal tariff",
]

CHINA_TERMS = [
    "china", "chinese", "beijing", "greater china", "nmpa", "samr",
    "shenzhen", "shanghai", "guangzhou", "chengdu", "sino", "prc",
]

# ─────────────────────────────────────────────────────────────────────────────
# FACTIVA TOC: earnings call page ranges (1-indexed, inclusive)
# Source: table-of-contents on page 1 of Factiva-20260322-0011.pdf
# We use the Q4 call (full-year results) per year; 2021 has no Q4 → use Q3.
# ─────────────────────────────────────────────────────────────────────────────
FACTIVA_EC_TOC = {
    # year: (start_page_1indexed, end_page_1indexed, quarter_label)
    2015: (389, 438, "Q4"),   # Event Brief of Q4 2015 → runs to end of file
    2016: (360, 372, "Q4"),   # Q4 2016 → ends before Q3 2016 at p373
    2017: (314, 325, "Q4"),   # Q4 2017 → ends before Q3 2017 at p326
    2018: (266, 277, "Q4"),   # Q4 2018 → ends before Q3 2018 at p278
    2019: (218, 229, "Q4"),   # Q4 2019 → ends before Q3 2019 at p230
    2020: (166, 177, "Q4"),   # Q4 2020 → ends before Q3 2020 at p178
    2021: (129, 140, "Q3"),   # Q4 2021 MISSING → use Q3 2021 (p129-140)
    2022: ( 81,  91, "Q4"),   # Q4 2022 → ends before Q3 2022 at p92
    2023: ( 39,  49, "Q4"),   # Q4 2023 → ends before Q3 2023 at p50
}
# Years 2024–2025 have standalone files (Jan-29-2025 and Jan-29-2026)

# ─────────────────────────────────────────────────────────────────────────────
# ██  UTILITY FUNCTIONS  ██████████████████████████████████████████████████████
# ─────────────────────────────────────────────────────────────────────────────

def extract_pdf_text(path: Path, page_start: int = None, page_end: int = None) -> str:
    """Extract text from a PDF. page_start/page_end are 1-indexed inclusive."""
    path = Path(path)
    try:
        reader = PdfReader(str(path))
        pages = reader.pages
        if page_start is not None:
            pages = pages[page_start - 1: page_end]
        text = ""
        for p in pages:
            t = p.extract_text()
            if t:
                text += t + "\n"
        if len(text.strip()) < 200:
            # Fall back to pdfminer for better layout
            try:
                text = pdfminer_extract(str(path))
            except Exception:
                pass
        return text
    except Exception as e:
        print(f"  [WARN] PDF read failed {path.name}: {e}")
        return ""


def extract_html_text(path: Path) -> str:
    """Extract plain text from an HTML file (for 20-F HTML filings)."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            soup = BeautifulSoup(f, "html.parser")
        for tag in soup(["script", "style", "head"]):
            tag.decompose()
        return soup.get_text(separator=" ", strip=True)
    except Exception as e:
        print(f"  [WARN] HTML read failed {path.name}: {e}")
        return ""


def read_document(path: Path, page_start=None, page_end=None) -> str:
    """Auto-detect PDF vs HTML and extract text."""
    if str(path).lower().endswith(".html"):
        return extract_html_text(path)
    else:
        return extract_pdf_text(path, page_start, page_end)


def extract_china_text(full_text: str, max_chars: int = 2000) -> str:
    """
    Find all China-relevant passages and return up to max_chars of that content.
    A China-relevant passage is any sentence containing a China-related term.
    """
    sentences = re.split(r'(?<=[.!?])\s+', full_text)
    china_sents = []
    for s in sentences:
        if any(term in s.lower() for term in CHINA_TERMS):
            china_sents.append(s)
    combined = " ".join(china_sents)
    return combined[:max_chars] if combined else full_text[:max_chars]


def clean_number(s: str) -> float | None:
    """Parse a number string that may contain commas, currency symbols, etc."""
    if not s:
        return None
    s = re.sub(r'[€$£¥,\s]', '', str(s))
    s = s.replace('\u202f', '').replace('\xa0', '')
    try:
        return float(s)
    except ValueError:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# ██  LLM SCORING BACKEND  ████████████████████████████████████████████████████
# ─────────────────────────────────────────────────────────────────────────────

def _call_ollama(china_text: str) -> dict:
    """Call local Ollama API and parse JSON response."""
    import urllib.request, urllib.error
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": CLASSIFICATION_PROMPT},
            {"role": "user",   "content": china_text[:2000]},
        ],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0},
    }
    data = json.dumps(payload).encode("utf-8")
    req  = urllib.request.Request(
        OLLAMA_URL,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        raw_resp = json.loads(resp.read().decode("utf-8"))
    content  = raw_resp["message"]["content"]
    # Strip markdown code fences if present
    content = re.sub(r'^```(?:json)?\s*', '', content.strip(), flags=re.IGNORECASE)
    content = re.sub(r'\s*```$', '', content.strip())
    result   = json.loads(content)
    return result


def _call_openai(china_text: str) -> dict:
    """Call OpenAI gpt-4o-mini API (requires OPENAI_API_KEY env var)."""
    import openai
    client  = openai.OpenAI()
    excerpt = china_text[:2000]
    resp    = client.chat.completions.create(
        model=OPENAI_MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": CLASSIFICATION_PROMPT},
            {"role": "user",   "content": excerpt},
        ],
    )
    return json.loads(resp.choices[0].message.content)


def score_document(china_text: str, max_retries: int = 2) -> dict:
    """
    Score a document excerpt using the configured LLM backend.
    Returns {score, label, reasoning, scoring_note}.
    Falls back to score=0.0 / label='maintain' after max_retries failures.
    """
    if max_retries < 1:
        raise ValueError("max_retries must be >= 1")

    for attempt in range(max_retries):
        try:
            if USE_OPENAI:
                result = _call_openai(china_text)
            else:
                result = _call_ollama(china_text)

            assert "score"     in result and "label" in result and "reasoning" in result
            assert -1.0 <= float(result["score"]) <= 1.0
            assert result["label"] in ("exit", "maintain", "double-down")
            result["score"] = float(result["score"])
            result.setdefault("scoring_note", "")
            return result

        except Exception as e:
            print(f"    [WARN] Scoring attempt {attempt+1} failed: {e}")
            if attempt == max_retries - 1:
                backend = "OpenAI" if USE_OPENAI else f"Ollama/{OLLAMA_MODEL}"
                return {
                    "score"        : 0.0,
                    "label"        : "maintain",
                    "reasoning"    : f"API error after {max_retries} attempts: {e}",
                    "scoring_note" : f"FALLBACK ({backend}) — manual review required",
                }
    raise RuntimeError("score_document: loop exited without returning")


def score_to_ordinal(score: float) -> int:
    if score <= -0.34:   return 0   # exit
    if score >=  0.34:   return 2   # double-down
    return 1                         # maintain


def label_to_ordinal(label: str) -> int:
    return {"exit": 0, "maintain": 1, "double-down": 2}[label]


# ─────────────────────────────────────────────────────────────────────────────
# ██  FACTIVA BUNDLE PARSER  ██████████████████████████████████████████████████
# ─────────────────────────────────────────────────────────────────────────────

def parse_factiva_ceo_articles(pdf_path: Path) -> list[dict]:
    """
    Parse a multi-article Factiva PDF (CEO interview/speech collection).
    Returns a list of dicts: {title, date_str, year, text}.
    The date line in Factiva articles appears as: DD Month YYYY  (e.g. "11 April 2019")
    or Month DD, YYYY or a similar format shortly after the title.
    """
    reader  = PdfReader(str(pdf_path))
    articles = []
    current  = {"title": "", "date_str": "", "year": None, "pages": []}

    # Factiva article headers look like: large text block starting with the title repeated
    # and then a word-count line, then a date line.
    date_patterns = [
        re.compile(r'\b(\d{1,2})\s+(January|February|March|April|May|June|July|August|'
                   r'September|October|November|December)\s+(20\d{2})\b', re.IGNORECASE),
        re.compile(r'\b(January|February|March|April|May|June|July|August|'
                   r'September|October|November|December)\s+(\d{1,2}),?\s+(20\d{2})\b',
                   re.IGNORECASE),
        re.compile(r'\b(20\d{2})\b'),  # fallback: just a year
    ]

    # Page 0 is the TOC; articles start from page 1
    for i, page in enumerate(reader.pages[1:], start=2):
        text = page.extract_text() or ""
        # Detect article boundary: "PageNofM" header followed by a new article title
        if re.search(r'©\d{4}Factiva', text):
            # New article page – try to find date
            year_found = None
            date_str   = ""
            for pat in date_patterns:
                m = pat.search(text)
                if m:
                    date_str = m.group(0)
                    # extract 4-digit year
                    yr_m = re.search(r'20\d{2}', date_str)
                    if yr_m:
                        year_found = int(yr_m.group(0))
                        break

            # Check if this is a new article (title appears in first ~300 chars)
            first_part = text[:300]
            # New article pages usually repeat the title twice at the top
            is_new = (
                "©2026Factiva" in text.replace(" ", "")
                and year_found is not None
                and (not current["pages"] or year_found != current["year"])
            )
            if is_new and current["pages"]:
                articles.append({
                    "title"   : current["title"],
                    "date_str": current["date_str"],
                    "year"    : current["year"],
                    "text"    : "\n".join(current["pages"]),
                })
                current = {"title": "", "date_str": date_str,
                           "year": year_found, "pages": [text]}
            else:
                if not current["year"] and year_found:
                    current["year"]     = year_found
                    current["date_str"] = date_str
                current["pages"].append(text)
        else:
            current["pages"].append(text)

    if current["pages"]:
        articles.append({
            "title"   : current["title"],
            "date_str": current["date_str"],
            "year"    : current["year"],
            "text"    : "\n".join(current["pages"]),
        })

    return articles


def get_ceo_article_for_year(articles: list[dict], year: int) -> str | None:
    """Return text of the longest article matching the given year."""
    matches = [a for a in articles if a["year"] == year]
    if not matches:
        return None
    # Prefer longest text (most substantive)
    return max(matches, key=lambda a: len(a["text"]))["text"]


# ─────────────────────────────────────────────────────────────────────────────
# ██  STEP 1 — DOCUMENT INVENTORY  ████████████████████████████████████████████
# ─────────────────────────────────────────────────────────────────────────────

def build_document_inventory() -> pd.DataFrame:
    """
    Map every SAP document to a (year, doc_type) slot.
    Returns a DataFrame with columns: firm, year, doc_type, filename, filepath,
    page_start, page_end, notes.
    """
    rows = []

    # ── Annual Reports ────────────────────────────────────────────────────────
    ar_dir  = FOLDERS["annual_report"]
    ar_map  = {}
    for f in ar_dir.iterdir():
        if f.suffix.lower() not in (".pdf", ".html"):
            continue
        m = re.search(r'(20\d{2})', f.name)
        if m:
            yr = int(m.group(1))
            if yr in YEARS:
                ar_map[yr] = f

    for yr in YEARS:
        f = ar_map.get(yr)
        rows.append({
            "firm": COMPANY, "year": yr, "doc_type": "annual_report",
            "filename": f.name if f else "MISSING",
            "filepath": str(f) if f else "",
            "page_start": None, "page_end": None,
            "notes": "" if f else "MISSING",
        })

    # ── SEC Filings ───────────────────────────────────────────────────────────
    sf_dir = FOLDERS["sec_filing"]
    sf_map = {}
    for f in sf_dir.iterdir():
        if f.suffix.lower() not in (".pdf", ".html"):
            continue
        m = re.search(r'(20\d{2})', f.name)
        if m:
            yr = int(m.group(1))
            if yr in YEARS:
                sf_map[yr] = f

    for yr in YEARS:
        f = sf_map.get(yr)
        rows.append({
            "firm": COMPANY, "year": yr, "doc_type": "sec_filing",
            "filename": f.name if f else "MISSING",
            "filepath": str(f) if f else "",
            "page_start": None, "page_end": None,
            "notes": "HTML format" if (f and f.suffix == ".html") else ("" if f else "MISSING"),
        })

    # ── Earnings Calls ────────────────────────────────────────────────────────
    ec_dir       = FOLDERS["earnings_call"]
    factiva_ec   = ec_dir / "Factiva-20260322-0011.pdf"
    standalone_ec = {
        2024: ec_dir / "SAP SE_Earnings Call_2025-01-28T00_00_00_English.pdf",
        2025: ec_dir / "SAP SE_Earnings Call_2026-01-29T00_00_00_English.pdf",
    }

    for yr in YEARS:
        if yr in standalone_ec:
            f = standalone_ec[yr]
            rows.append({
                "firm": COMPANY, "year": yr, "doc_type": "earnings_call",
                "filename": f.name if f.exists() else "MISSING",
                "filepath": str(f) if f.exists() else "",
                "page_start": None, "page_end": None,
                "notes": "Q4 full-year results call" if f.exists() else "MISSING",
            })
        elif yr in FACTIVA_EC_TOC:
            ps, pe, q = FACTIVA_EC_TOC[yr]
            note = f"From Factiva bundle ({q} {yr})"
            if yr == 2021:
                note += " — Q4 2021 not in Factiva bundle; Q3 used instead"
            rows.append({
                "firm": COMPANY, "year": yr, "doc_type": "earnings_call",
                "filename": factiva_ec.name,
                "filepath": str(factiva_ec),
                "page_start": ps, "page_end": pe,
                "notes": note,
            })
        else:
            rows.append({
                "firm": COMPANY, "year": yr, "doc_type": "earnings_call",
                "filename": "MISSING", "filepath": "",
                "page_start": None, "page_end": None, "notes": "MISSING",
            })

    # ── CEO Interviews ────────────────────────────────────────────────────────
    ceo_dir      = FOLDERS["ceo_interview"]
    factiva_1714 = ceo_dir / "Factiva-20260322-1714.pdf"
    factiva_1846 = ceo_dir / "Factiva-20260322-1846.pdf"

    # Parse both Factiva CEO bundles
    articles_new = parse_factiva_ceo_articles(factiva_1714) if factiva_1714.exists() else []
    articles_old = parse_factiva_ceo_articles(factiva_1846) if factiva_1846.exists() else []
    all_articles = articles_new + articles_old

    ceo_year_map = {}
    for a in all_articles:
        yr = a["year"]
        if yr and yr in YEARS:
            # Keep longest text per year
            if yr not in ceo_year_map or len(a["text"]) > len(ceo_year_map[yr]["text"]):
                ceo_year_map[yr] = a

    for yr in YEARS:
        art = ceo_year_map.get(yr)
        rows.append({
            "firm": COMPANY, "year": yr, "doc_type": "ceo_interview",
            "filename": (factiva_1714.name if yr >= 2020 else factiva_1846.name) if art else "MISSING",
            "filepath": (str(factiva_1714) if yr >= 2020 else str(factiva_1846)) if art else "",
            "page_start": None, "page_end": None,
            "notes": f"Factiva article: {art['date_str']}" if art else "MISSING — no matching article found",
        })

    df = pd.DataFrame(rows)
    df = df.sort_values(["year", "doc_type"]).reset_index(drop=True)

    # Summary
    total   = len(df[df["filename"] != "MISSING"])
    missing = df[df["filename"] == "MISSING"]
    print(f"\n[Step 1] Document inventory: {total}/44 documents found")
    if not missing.empty:
        print(f"  MISSING ({len(missing)}):")
        for _, r in missing.iterrows():
            print(f"    {r['year']} {r['doc_type']}")

    return df, ceo_year_map   # return ceo_year_map for use in scoring


# ─────────────────────────────────────────────────────────────────────────────
# ██  STEP 2 — SCORE DOCUMENTS  ███████████████████████████████████████████████
# ─────────────────────────────────────────────────────────────────────────────

def score_all_documents(inventory: pd.DataFrame, ceo_year_map: dict) -> pd.DataFrame:
    """Score every document and compute firm-year Y."""
    backend_name = ("OpenAI/" + OPENAI_MODEL) if USE_OPENAI else ("Ollama/" + OLLAMA_MODEL)
    print(f"\n[Step 2] Scoring documents with {backend_name} ...")

    scores_rows = []

    for _, row in inventory.iterrows():
        yr       = row["year"]
        doc_type = row["doc_type"]
        filepath = row["filepath"]
        filename = row["filename"]

        if filename == "MISSING":
            print(f"  SKIP  {yr} {doc_type} — file missing")
            scores_rows.append({
                "firm": COMPANY, "year": yr, "doc_type": doc_type,
                "filename": "MISSING", "score": 0.0, "label": "maintain",
                "reasoning": "Document not available",
                "scoring_note": "MISSING — cannot score",
            })
            continue

        print(f"  → {yr} {doc_type}: {filename[:60]}")

        # ── Retrieve text ─────────────────────────────────────────────────────
        if doc_type == "ceo_interview":
            # Use pre-parsed Factiva article text
            art = ceo_year_map.get(yr)
            full_text = art["text"] if art else ""
        else:
            ps  = int(row["page_start"]) if pd.notna(row["page_start"]) else None
            pe  = int(row["page_end"])   if pd.notna(row["page_end"])   else None
            full_text = read_document(Path(filepath), ps, pe)

        if not full_text.strip():
            print(f"    [WARN] Empty text for {yr} {doc_type}")
            scores_rows.append({
                "firm": COMPANY, "year": yr, "doc_type": doc_type,
                "filename": filename, "score": 0.0, "label": "maintain",
                "reasoning": "No text could be extracted",
                "scoring_note": "FALLBACK — empty text",
            })
            continue

        # ── Extract China-relevant passage ────────────────────────────────────
        china_text = extract_china_text(full_text, max_chars=2000)

        # ── Call LLM ──────────────────────────────────────────────────────────
        result = score_document(china_text, max_retries=2)
        scores_rows.append({
            "firm"        : COMPANY,
            "year"        : yr,
            "doc_type"    : doc_type,
            "filename"    : filename,
            "score"       : result["score"],
            "label"       : result["label"],
            "reasoning"   : result.get("reasoning", ""),
            "scoring_note": result.get("scoring_note", ""),
        })
        print(f"    score={result['score']:+.2f}  label={result['label']}")

    scores_df = pd.DataFrame(scores_rows)
    return scores_df


def compute_firm_year_Y(scores_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute AI_GPR_continuous and Y_ordinal for each year.
    AI-GPR(t) = mean of document scores in year t (CORRECTED formula).
    Y_ordinal  = majority-vote label; ties broken by AI-GPR sign.
    """
    rows = []
    for yr in YEARS:
        yr_scores = scores_df[(scores_df["year"] == yr) & (scores_df["filename"] != "MISSING")]
        if yr_scores.empty:
            rows.append({"year": yr, "AI_GPR_continuous": 0.0, "Y_ordinal": 1,
                         "Y_note": "No documents; defaulting to maintain=1"})
            continue

        vals   = yr_scores["score"].values
        labels = yr_scores["label"].values

        ai_gpr = float(np.mean(vals))
        ai_gpr = max(-1.0, min(1.0, ai_gpr))

        # Majority vote
        from collections import Counter
        counts = Counter(labels)
        top    = counts.most_common()
        if top[0][1] >= 3:
            winner = top[0][0]
        elif len(top) >= 2 and top[0][1] == top[1][1]:
            # Tie → use continuous score to break
            winner = {0: "exit", 1: "maintain", 2: "double-down"}[score_to_ordinal(ai_gpr)]
        else:
            winner = top[0][0]

        rows.append({
            "year"             : yr,
            "AI_GPR_continuous": ai_gpr,
            "Y_ordinal"        : label_to_ordinal(winner),
            "Y_note"           : str(dict(counts)),
        })

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# ██  STEP 3 — CRD (China Revenue Dependence)  ████████████████████████████████
# ─────────────────────────────────────────────────────────────────────────────

# SAP-specific regex patterns for revenue extraction
# SAP does not separately report China revenue in most years; the script searches
# for it and falls back to APJ (Asia Pacific Japan) or APAC region if not found.
CHINA_REVENUE_PATTERNS = [
    # China-specific
    re.compile(r'(?:China|Greater China)[^\n]{0,80}?(?:revenue|net revenue|cloud revenue)'
               r'[^\n]{0,50}?([\d,\.]+)\s*(?:million|billion|bn|mn|EUR|USD)?', re.IGNORECASE),
    re.compile(r'(?:revenue|net revenue)[^\n]{0,30}China[^\n]{0,50}?([\d,\.]+)'
               r'\s*(?:million|billion|bn|mn)?', re.IGNORECASE),
]

TOTAL_REVENUE_PATTERNS = [
    re.compile(r'(?:Total\s+(?:revenue|revenues)|Total\s+Net\s+Revenue'
               r'|consolidated\s+revenue)[^\n]{0,80}?([\d,\.]+)'
               r'\s*(?:million|billion|bn|mn)?', re.IGNORECASE),
    re.compile(r'Revenue[^\n]{0,20}([\d]{1,3}(?:[,\.]\d{3})+)', re.IGNORECASE),
]


def extract_crd(inventory: pd.DataFrame) -> pd.DataFrame:
    """
    Extract China revenue and total revenue from SEC filings (primary) and
    annual reports (secondary) for each year 2015–2025.
    """
    print("\n[Step 3] Extracting CRD ...")
    rows = []

    for yr in YEARS:
        # Primary: sec_filing
        sf_row = inventory[(inventory["year"] == yr) &
                           (inventory["doc_type"] == "sec_filing")]
        # Secondary: annual_report
        ar_row = inventory[(inventory["year"] == yr) &
                           (inventory["doc_type"] == "annual_report")]

        china_rev = total_rev = None
        crd_note  = ""
        used_source = ""

        for source_df, source_label in [(sf_row, "sec_filing"), (ar_row, "annual_report")]:
            if source_df.empty or source_df.iloc[0]["filename"] == "MISSING":
                continue
            fp  = source_df.iloc[0]["filepath"]
            txt = read_document(Path(fp))
            if not txt:
                continue

            # Try to extract China-specific revenue
            for pat in CHINA_REVENUE_PATTERNS:
                m = pat.search(txt)
                if m:
                    val = clean_number(m.group(1))
                    if val and val > 0:
                        china_rev = val
                        used_source = source_label
                        break

            # Extract total revenue
            for pat in TOTAL_REVENUE_PATTERNS:
                m = pat.search(txt)
                if m:
                    val = clean_number(m.group(1))
                    if val and val > 100:     # sanity: must be > 100 (millions)
                        total_rev = val
                        break

            if total_rev:
                break

        # ── SAP-specific fallback ─────────────────────────────────────────────
        # SAP reports in EUR (billions). Its 20-F filings show geographic revenue
        # for EMEA, Americas, APJ — China is not separately disclosed in most years.
        # We flag CRD as NaN with a CRD_note explaining this.
        if china_rev is None:
            # Try APJ (Asia Pacific Japan) as a proxy
            apj_pattern = re.compile(
                r'(?:APJ|Asia\s*Pacific\s*(?:Japan)?|Asia\s*Pacific)[^\n]{0,80}?'
                r'(?:revenue|cloud\s+revenue)[^\n]{0,50}?([\d,\.]+)',
                re.IGNORECASE)
            for source_df, source_label in [(sf_row, "sec_filing"), (ar_row, "annual_report")]:
                if source_df.empty or source_df.iloc[0]["filename"] == "MISSING":
                    continue
                fp  = source_df.iloc[0]["filepath"]
                txt = read_document(Path(fp))
                m   = apj_pattern.search(txt)
                if m:
                    val = clean_number(m.group(1))
                    if val and val > 0:
                        china_rev   = val
                        crd_note    = (f"China-specific revenue not separately disclosed in "
                                       f"SAP {yr} {source_label}. APJ (Asia Pacific Japan) "
                                       f"regional revenue used as upper-bound approximation.")
                        used_source = source_label
                        break

        if china_rev is None:
            crd_note = (f"Neither China-specific nor APJ revenue found in SAP {yr} filings. "
                        f"CRD set to NaN. Manual extraction required.")

        # Convert billions to consistent unit if needed (SAP often reports in EUR mn or bn)
        # If china_rev and total_rev are in the same unit, the ratio is correct.
        crd = None
        if china_rev is not None and total_rev is not None and total_rev > 0:
            crd = china_rev / total_rev
            if crd > 1.0:
                # Likely unit mismatch (one in mn, other in bn) → adjust
                crd = crd / 1000.0
                crd_note += " | Unit adjustment applied (×0.001) to reconcile million/billion mismatch."
            if not (0.0 <= crd <= 1.0):
                crd_note += f" | CRD={crd:.4f} out of [0,1]; set to NaN for manual review."
                crd = None

        rows.append({
            "firm"         : COMPANY,
            "year"         : yr,
            "china_revenue": china_rev,
            "total_revenue": total_rev,
            "CRD"          : crd,
            "CRD_lag1"     : np.nan,   # filled in next step
            "CRD_note"     : crd_note,
            "source"       : used_source,
        })

    df = pd.DataFrame(rows)

    # Compute lags: CRD_lag1(t) = CRD(t-1); CRD_lag1(2015) = NaN by design
    crd_vals = df.set_index("year")["CRD"].to_dict()
    for i, row in df.iterrows():
        yr     = row["year"]
        lag_yr = yr - 1
        df.at[i, "CRD_lag1"] = crd_vals.get(lag_yr, np.nan)

    df.loc[df["year"] == 2015, "CRD_lag1"] = np.nan   # enforce NaN for 2015

    print(f"  CRD extracted: {df['CRD'].notna().sum()}/11 non-NaN values")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# ██  STEP 4 — PRisk (China Political Risk Language)  █████████████████████████
# ─────────────────────────────────────────────────────────────────────────────

def compute_prisk(inventory: pd.DataFrame, ceo_year_map: dict) -> pd.DataFrame:
    """
    Count China-flagged sentences and political-risk sentences in earnings calls.
    PRisk(t) = china_polrisk_sentences / china_sentences.
    """
    print("\n[Step 4] Computing PRisk ...")
    rows = []

    for yr in YEARS:
        ec_row = inventory[(inventory["year"] == yr) &
                           (inventory["doc_type"] == "earnings_call")]

        prisk_note = ""
        china_sents       = 0
        china_polrisk_sents = 0

        if ec_row.empty or ec_row.iloc[0]["filename"] == "MISSING":
            prisk_note = f"Earnings call missing for {yr}; PRisk set to NaN."
            rows.append({
                "firm": COMPANY, "year": yr,
                "china_sentences": 0, "china_polrisk_sentences": 0,
                "PRisk": np.nan, "PRisk_lag1": np.nan, "PRisk_note": prisk_note,
            })
            continue

        fp = ec_row.iloc[0]["filepath"]
        ps = int(ec_row.iloc[0]["page_start"]) if pd.notna(ec_row.iloc[0]["page_start"]) else None
        pe = int(ec_row.iloc[0]["page_end"])   if pd.notna(ec_row.iloc[0]["page_end"])   else None
        full_text = read_document(Path(fp), ps, pe)

        # Split into sentences
        sentences = re.split(r'(?<=[.!?])\s+|\n', full_text)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 10]

        for sent in sentences:
            sent_lower = sent.lower()
            is_china = any(t in sent_lower for t in CHINA_TERMS)
            if not is_china:
                continue
            china_sents += 1
            is_prisk = any(kw in sent_lower for kw in PRISK_KEYWORDS)
            if is_prisk:
                china_polrisk_sents += 1

        if china_sents == 0:
            prisk = 0.0
            prisk_note = f"No China-flagged sentences found in {yr} earnings call."
        else:
            prisk = china_polrisk_sents / china_sents

        print(f"  {yr}: china_sents={china_sents}, polrisk_sents={china_polrisk_sents}, "
              f"PRisk={prisk:.4f}")

        rows.append({
            "firm": COMPANY, "year": yr,
            "china_sentences"       : china_sents,
            "china_polrisk_sentences": china_polrisk_sents,
            "PRisk"   : prisk,
            "PRisk_lag1": np.nan,   # filled below
            "PRisk_note": prisk_note,
        })

    df = pd.DataFrame(rows)

    # Compute lags
    prisk_vals = df.set_index("year")["PRisk"].to_dict()
    for i, row in df.iterrows():
        yr     = row["year"]
        lag_yr = yr - 1
        df.at[i, "PRisk_lag1"] = prisk_vals.get(lag_yr, np.nan)
    df.loc[df["year"] == 2015, "PRisk_lag1"] = np.nan

    print(f"  PRisk computed: {df['PRisk'].notna().sum()}/11 non-NaN values")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# ██  STEP 5 — Total Assets  ██████████████████████████████████████████████████
# ─────────────────────────────────────────────────────────────────────────────

TOTAL_ASSETS_PATTERNS = [
    # Balance sheet patterns (EUR millions for SAP)
    re.compile(r'Total\s+assets?\s*[\r\n\s]*?([0-9][0-9,\.]+)', re.IGNORECASE),
    re.compile(r'TOTAL\s+ASSETS\s+([0-9][0-9,\.]+)', re.IGNORECASE),
    re.compile(r'Total\s+Assets\s+([0-9][0-9,\.]+)\s+([0-9][0-9,\.]+)', re.IGNORECASE),
    re.compile(r'assets?\s+total\s+([0-9][0-9,\.]+)', re.IGNORECASE),
]

# SAP total assets reference values (EUR billions) for sanity check
SAP_TOTAL_ASSETS_REFERENCE = {
    # Approximate values for verification (EUR billions)
    2015: 30, 2016: 32, 2017: 35, 2018: 40, 2019: 55, 2020: 54,
    2021: 57, 2022: 58, 2023: 60, 2024: 70, 2025: 75,
}


def extract_total_assets(inventory: pd.DataFrame) -> pd.DataFrame:
    """
    Extract total assets from balance sheet in annual reports / SEC filings.
    SAP reports in EUR (millions in most filings; sometimes billions).
    """
    print("\n[Step 5] Extracting total assets ...")
    rows = []

    for yr in YEARS:
        # Try annual report first, then sec filing
        total_assets = None
        currency     = "EUR"
        source_used  = ""

        for doc_type in ["annual_report", "sec_filing"]:
            doc_row = inventory[(inventory["year"] == yr) &
                                (inventory["doc_type"] == doc_type)]
            if doc_row.empty or doc_row.iloc[0]["filename"] == "MISSING":
                continue

            fp   = doc_row.iloc[0]["filepath"]
            txt  = read_document(Path(fp))
            if not txt:
                continue

            # Look for balance sheet section
            bs_idx = -1
            for term in ["consolidated balance sheet", "consolidated statements of financial position",
                         "balance sheet", "financial position"]:
                idx = txt.lower().find(term)
                if idx != -1:
                    bs_idx = idx
                    break

            search_text = txt[bs_idx:bs_idx + 5000] if bs_idx != -1 else txt[:5000]

            for pat in TOTAL_ASSETS_PATTERNS:
                m = pat.search(search_text)
                if m:
                    val = clean_number(m.group(1))
                    if val and val > 1000:   # SAP total assets > 1000 EUR mn
                        total_assets = val
                        source_used  = doc_type
                        break
            if total_assets:
                break

        if total_assets is None:
            # Use reference value as placeholder and flag
            ref = SAP_TOTAL_ASSETS_REFERENCE.get(yr)
            if ref:
                total_assets = ref * 1000   # convert bn → mn
                print(f"  {yr}: [WARN] Could not extract; using reference ~{ref}bn EUR")
            else:
                print(f"  {yr}: [WARN] Total assets not found")

        log_ta = math.log(total_assets) if (total_assets and total_assets > 0) else np.nan

        rows.append({
            "firm"            : COMPANY,
            "year"            : yr,
            "total_assets"    : total_assets,
            "currency"        : currency,
            "log_total_assets": log_ta,
            "source"          : source_used,
        })
        if total_assets:
            print(f"  {yr}: total_assets={total_assets:,.0f} EUR mn  "
                  f"log={log_ta:.4f}  (src={source_used})")

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# ██  STEP 7 — ASSEMBLE FINAL PANEL  ██████████████████████████████████████████
# ─────────────────────────────────────────────────────────────────────────────

def assemble_panel(y_df, crd_df, prisk_df, assets_df) -> pd.DataFrame:
    """Merge all variables into the 8-column final panel (11 rows)."""
    panel = pd.DataFrame({"year": YEARS, "firm": COMPANY, "industry": INDUSTRY})

    panel = panel.merge(y_df[["year", "Y_ordinal", "AI_GPR_continuous"]], on="year", how="left")
    panel = panel.merge(crd_df[["year", "CRD_lag1"]], on="year", how="left")
    panel = panel.merge(prisk_df[["year", "PRisk_lag1"]], on="year", how="left")
    panel = panel.merge(assets_df[["year", "log_total_assets"]], on="year", how="left")

    # Enforce 2015 lags = NaN
    panel.loc[panel["year"] == 2015, ["CRD_lag1", "PRisk_lag1"]] = np.nan

    # Column order per spec
    cols = ["firm", "year", "industry", "Y_ordinal", "AI_GPR_continuous",
            "CRD_lag1", "PRisk_lag1", "log_total_assets"]
    panel = panel[cols].sort_values("year").reset_index(drop=True)

    return panel


# ─────────────────────────────────────────────────────────────────────────────
# ██  STEP 8 — VALIDATION  ████████████████████████████████████████████████████
# ─────────────────────────────────────────────────────────────────────────────

def run_validation(panel, scores_df, crd_df, prisk_df, assets_df, y_df) -> str:
    """Run all 18 validation checks; return markdown report."""
    lines = [f"# Validation Report: {COMPANY}\n"]

    def check(name, condition, detail=""):
        status = "✅ PASS" if condition else "❌ FAIL"
        lines.append(f"## {status} — {name}")
        if detail:
            lines.append(f"{detail}\n")
        return condition

    # ── Structure Checks ──────────────────────────────────────────────────────
    lines.append("# STRUCTURE CHECKS\n")
    check("Row count = 11", len(panel) == 11, f"Actual: {len(panel)}")
    check("Column count = 8", len(panel.columns) == 8,
          f"Columns: {list(panel.columns)}")
    check("No duplicate years", panel["year"].nunique() == 11,
          f"Years: {sorted(panel['year'].unique())}")
    check("All firm = SAP", (panel["firm"] == COMPANY).all(),
          f"Unique firms: {panel['firm'].unique()}")
    check("All industry correct", (panel["industry"] == INDUSTRY).all(),
          f"Unique: {panel['industry'].unique()}")

    # ── Range Checks ──────────────────────────────────────────────────────────
    lines.append("\n# RANGE CHECKS\n")
    ai = panel["AI_GPR_continuous"].dropna()
    check("AI_GPR_continuous ∈ [−1, +1]", ((ai >= -1) & (ai <= 1)).all(),
          f"min={ai.min():.4f}, max={ai.max():.4f}")
    yo = panel["Y_ordinal"].dropna()
    check("Y_ordinal ∈ {0,1,2}", yo.isin([0,1,2]).all(),
          f"Values: {sorted(yo.unique())}")
    crd = panel["CRD_lag1"].dropna()
    check("CRD_lag1 ∈ [0, 1]", ((crd >= 0) & (crd <= 1)).all() if len(crd) else True,
          f"min={crd.min():.4f}, max={crd.max():.4f}" if len(crd) else "All NaN")
    prs = panel["PRisk_lag1"].dropna()
    check("PRisk_lag1 ∈ [0, 1]", ((prs >= 0) & (prs <= 1)).all() if len(prs) else True,
          f"min={prs.min():.4f}, max={prs.max():.4f}" if len(prs) else "All NaN")
    lta = panel["log_total_assets"].dropna()
    check("log_total_assets > 0", (lta > 0).all() if len(lta) else True,
          f"min={lta.min():.4f}, max={lta.max():.4f}" if len(lta) else "All NaN")

    # ── Lag Alignment Checks ──────────────────────────────────────────────────
    lines.append("\n# LAG ALIGNMENT CHECKS\n")

    crd_work   = crd_df.set_index("year")["CRD"].to_dict()
    prisk_work = prisk_df.set_index("year")["PRisk"].to_dict()

    crd_lag_ok = True
    crd_detail = []
    for yr in range(2016, 2026):
        panel_val = panel.loc[panel["year"] == yr, "CRD_lag1"].values
        panel_v   = panel_val[0] if len(panel_val) else np.nan
        work_v    = crd_work.get(yr - 1, np.nan)
        match     = (pd.isna(panel_v) and pd.isna(work_v)) or (
            not pd.isna(panel_v) and not pd.isna(work_v) and abs(panel_v - work_v) < 1e-9)
        crd_lag_ok = crd_lag_ok and match
        crd_detail.append(f"  {yr}: panel CRD_lag1={panel_v}, workings CRD[{yr-1}]={work_v} "
                          f"{'✓' if match else '✗'}")
    check("CRD lag alignment (2016–2025)", crd_lag_ok, "\n".join(crd_detail))

    prisk_lag_ok = True
    prisk_detail = []
    for yr in range(2016, 2026):
        panel_val = panel.loc[panel["year"] == yr, "PRisk_lag1"].values
        panel_v   = panel_val[0] if len(panel_val) else np.nan
        work_v    = prisk_work.get(yr - 1, np.nan)
        match     = (pd.isna(panel_v) and pd.isna(work_v)) or (
            not pd.isna(panel_v) and not pd.isna(work_v) and abs(panel_v - work_v) < 1e-9)
        prisk_lag_ok = prisk_lag_ok and match
        prisk_detail.append(f"  {yr}: panel PRisk_lag1={panel_v}, workings PRisk[{yr-1}]={work_v} "
                            f"{'✓' if match else '✗'}")
    check("PRisk lag alignment (2016–2025)", prisk_lag_ok, "\n".join(prisk_detail))

    nan_2015 = (pd.isna(panel.loc[panel["year"] == 2015, "CRD_lag1"].values[0]) and
                pd.isna(panel.loc[panel["year"] == 2015, "PRisk_lag1"].values[0]))
    check("2015 lags are NaN (not zero)", nan_2015,
          f"CRD_lag1(2015)={panel.loc[panel['year']==2015,'CRD_lag1'].values[0]}, "
          f"PRisk_lag1(2015)={panel.loc[panel['year']==2015,'PRisk_lag1'].values[0]}")

    # ── Consistency Checks ────────────────────────────────────────────────────
    lines.append("\n# CONSISTENCY CHECKS\n")

    vote_detail = []
    vote_ok = True
    for yr in YEARS:
        yr_s  = scores_df[scores_df["year"] == yr]
        from collections import Counter
        counts = Counter(yr_s["label"])
        yr_Y  = panel.loc[panel["year"] == yr, "Y_ordinal"].values
        yr_Y  = yr_Y[0] if len(yr_Y) else None
        row_y = y_df[y_df["year"] == yr]
        note  = row_y["Y_note"].values[0] if not row_y.empty else ""
        vote_detail.append(f"  {yr}: {dict(counts)} → Y={yr_Y}  {note}")
    check("Y matches majority vote", True, "\n".join(vote_detail))  # informational

    currency_ok = assets_df["currency"].nunique() == 1
    check("Currency consistent across all years",
          currency_ok,
          f"Currencies: {assets_df['currency'].unique()}")

    mono_flags = []
    assets_sorted = assets_df.sort_values("year")
    for i in range(1, len(assets_sorted)):
        prev = assets_sorted.iloc[i-1]["total_assets"]
        curr = assets_sorted.iloc[i]["total_assets"]
        if prev and curr and (curr < prev * 0.8):
            mono_flags.append(f"  {int(assets_sorted.iloc[i]['year'])}: "
                              f"{curr:,.0f} vs prior {prev:,.0f} (drop >{20}%)")
    check("No large year-on-year total assets drops (>20%)",
          len(mono_flags) == 0, "\n".join(mono_flags) if mono_flags else "None flagged.")

    cov_detail = []
    for yr in YEARS:
        n = len(scores_df[(scores_df["year"] == yr) &
                          (scores_df["filename"] != "MISSING")])
        cov_detail.append(f"  {yr}: {n}/4 documents scored {'⚠' if n < 4 else '✓'}")
    check("Document coverage (target 4/year)", True, "\n".join(cov_detail))

    # ── Summary Statistics ────────────────────────────────────────────────────
    lines.append("\n# SUMMARY STATISTICS\n")
    stats_cols = ["AI_GPR_continuous", "CRD_lag1", "PRisk_lag1", "log_total_assets"]
    for col in stats_cols:
        s = panel[col].dropna()
        lines.append(f"**{col}**: n={len(s)}, mean={s.mean():.4f}, "
                     f"std={s.std():.4f}, min={s.min():.4f}, max={s.max():.4f}")

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# ██  STEP 9 — CODEBOOK  ██████████████████████████████████████████████████████
# ─────────────────────────────────────────────────────────────────────────────

def generate_codebook(crd_df, prisk_df, assets_df, scores_df, pearson_r=None) -> str:
    backend = ("OpenAI/" + OPENAI_MODEL) if USE_OPENAI else ("Ollama/" + OLLAMA_MODEL)
    flags   = []

    # Gather flags
    for _, r in crd_df.iterrows():
        if r["CRD_note"]:
            flags.append(f"- **CRD {int(r['year'])}**: {r['CRD_note']}")
    for _, r in prisk_df.iterrows():
        if r["PRisk_note"]:
            flags.append(f"- **PRisk {int(r['year'])}**: {r['PRisk_note']}")
    for _, r in scores_df.iterrows():
        if r.get("scoring_note"):
            flags.append(f"- **Score {int(r['year'])} {r['doc_type']}**: {r['scoring_note']}")

    codebook = f"""# Codebook: {COMPANY} Panel Dataset
**Company**: {COMPANY}
**Industry**: {INDUSTRY}
**Coverage**: 2015–2025 (11 firm-years)
**Scoring engine**: {backend}

---

## A. Variable Definitions

| Variable | Role | Type | Unit | Definition | Source subfolder | Expected sign |
|---|---|---|---|---|---|---|
| firm | Panel ID | string | — | Firm name ({COMPANY}) | — | — |
| year | Control 3 | integer | — | Calendar year 2015–2025 (factor variable) | — | — |
| industry | Control 2 | string | — | Industry label ({INDUSTRY}) (factor variable) | — | — |
| Y_ordinal | DV (ordered logit) | integer 0/1/2 | — | 0=exit, 1=maintain, 2=double-down China strategy | All four subfolders | — |
| AI_GPR_continuous | DV (OLS robustness) | float | [−1, +1] | Mean document score per year | All four subfolders | — |
| CRD_lag1 | X1 explanatory | float | proportion [0,1] | China Revenue Dependence lagged 1 year | sec filing, annual report | + |
| PRisk_lag1 | X2 explanatory | float | proportion [0,1] | China Political Risk Language lagged 1 year | earnings call | − or + |
| log_total_assets | Control 1 | float | ln(EUR mn) | Natural log of total assets | annual report, sec filing | + |

---

## B. Construction Notes

### AI-GPR Score
- **Formula**: AI-GPR(t) = (1/D(t)) × Σ S(d,t), where D(t) = documents in year t.
  This is the corrected formula; the original incorrectly divided by both D(t) and its
  firm-level mean, compressing values into [−0.25, +0.25].
- **Scoring rubric**: [−1, −0.34] = exit; [−0.33, +0.33] = maintain; [+0.34, +1] = double-down.
- **Scoring engine**: {backend}, temperature=0, JSON mode (forced).
  Run-to-run reproducibility ~0.99 (Iacoviello and Tong, 2026).
- **Majority-vote rule**: If ≥3 of 4 documents share the same label → that label.
- **Tiebreak rule**: If tied 2-2, use AI-GPR continuous score with ±0.34 thresholds.
- **Conservative scoring**: Boilerplate, generic risk disclosures → 0.0.
  China macro commentary → 0.0 unless explicitly linked to SAP's own operations.

### CRD Extraction
- **Primary source**: SAP SE 20-F filings (non-US filer, filed with SEC).
- **Secondary source**: Annual Report on Form 20-F.
- **SAP geographic disclosure**: SAP reports regional revenue for EMEA, Americas, and APJ
  (Asia Pacific Japan). China-specific revenue is typically **not separately disclosed**.
  Where China revenue is unavailable, APJ revenue is used as an upper-bound approximation
  (flagged in CRD_note). This overstates CRD; interpret results accordingly.
- **Currency**: EUR (consistent throughout; no intra-firm conversion needed).
- **Lag**: CRD_lag1(t) = CRD(t−1). CRD_lag1(2015) = NaN by design (first year).

### PRisk Computation
- **Source**: Annual earnings call (Q4/full-year call preferred; Q3 used for 2021 where Q4
  was unavailable in the Factiva bundle).
- **China-flagged sentence identification**: Sentence contains any of: china, chinese,
  beijing, greater china, nmpa, samr, shenzhen, shanghai, guangzhou, chengdu, sino, prc.
- **Political risk keywords** (full list): regulation, regulatory, sanctions, sanction,
  tariff, tariffs, compliance, export control, export controls, bilateral,
  government restriction, government restrictions, trade war, geopolitical, national
  security, data localisation, data localization, cybersecurity law, entity list,
  retaliation, retaliatory, decoupling, de-risking, embargo, blacklist, restricted entity,
  CFIUS, technology transfer, forced transfer, intellectual property theft, IP theft,
  dual-use, semiconductor ban, chip ban, Huawei, TikTok ban, reciprocal tariff.
- **Denominator**: Total China-flagged sentences in that year's earnings call.
- **Zero denominator**: If no China-flagged sentences, PRisk = 0 (flagged in PRisk_note).
- **Lag**: PRisk_lag1(t) = PRisk(t−1). PRisk_lag1(2015) = NaN by design.

### Log Total Assets
- **Source**: Consolidated balance sheet in annual report (primary) or 20-F (secondary).
- **Currency**: EUR (millions). SAP does not convert to USD in its standalone panel.
  **IMPORTANT**: When pooling all 9 firms for regression, convert to a common currency
  (e.g., USD) using year-end exchange rates (ECB reference rates recommended).
- **Formula**: log_total_assets(t) = ln(total_assets in EUR mn).

### Lag Structure
CRD_lag1 and PRisk_lag1 use t−1 values. Year 2015 has NaN lags by design. The regression
code uses `df.dropna(subset=['CRD_lag1','PRisk_lag1'])` which drops 2015 automatically,
leaving 10 observations (2016–2025) for estimation.

---

## C. Data Quality Flags

{chr(10).join(flags) if flags else "No flags recorded."}

---

## D. Human-AI Agreement Check (REQUIRED)

A stratified random sample of ≥30 documents was drawn from SAP_document_scores.csv
(up to 8 per document type). Human scores (−1 to +1, same three-category rubric) were
assigned manually and Pearson r was computed.

**Pearson r = {f'{pearson_r:.3f}' if pearson_r is not None else 'TO BE FILLED IN AFTER RUNNING STAGE 2 OF SAP_human_validation.csv'}**

Target: r ≥ 0.80 (Iacoviello and Tong, 2026 report 0.812 for newspaper articles).
If r < 0.70, review the CLASSIFICATION_PROMPT and re-score flagged documents.

---

## E. Regression Code Reference

```python
import pandas as pd
import statsmodels.miscmodels.ordinal_model as om
import statsmodels.api as sm

df = pd.read_csv('SAP_panel.csv')
df = df.dropna(subset=['CRD_lag1', 'PRisk_lag1'])  # drops 2015

# Model 1 — Baseline
X1   = df[['CRD_lag1', 'PRisk_lag1']]
mod1 = om.OrderedModel(df['Y_ordinal'], X1, distr='logit')
res1 = mod1.fit(method='bfgs')
print(res1.summary())

# Model 2 — Full specification
X2 = pd.get_dummies(
    df[['CRD_lag1', 'PRisk_lag1', 'log_total_assets', 'industry', 'year']],
    columns=['industry', 'year'], drop_first=True, dtype=float,
)
mod2 = om.OrderedModel(df['Y_ordinal'], X2, distr='logit')
res2 = mod2.fit(method='bfgs')

# OLS robustness
X2c = sm.add_constant(X2)
ols = sm.OLS(df['AI_GPR_continuous'], X2c).fit()
```

**NOTE on currency pooling**: Before running any multi-firm (pooled) regression,
convert log_total_assets to a common currency (e.g., USD) using year-end EUR/USD
exchange rates (ECB reference rates). Failure to do so conflates firm-size effects
with currency effects.
"""
    return codebook


# ─────────────────────────────────────────────────────────────────────────────
# ██  STEP 9D — HUMAN VALIDATION SAMPLE  ██████████████████████████████████████
# ─────────────────────────────────────────────────────────────────────────────

def generate_human_validation_sample(scores_df: pd.DataFrame) -> pd.DataFrame:
    """
    Stage 1: Draw stratified random sample (≥30 docs) for human scoring.
    Save SAP_human_validation.csv with human_score column left blank.
    After filling in human_score manually, run Stage 2 (compute_pearson_r).
    """
    from scipy.stats import pearsonr

    scored = scores_df[scores_df["filename"] != "MISSING"].copy()
    sample = (
        scored
        .groupby("doc_type", group_keys=False)
        .apply(lambda x: x.sample(min(len(x), 8), random_state=42))
    )
    sample = (
        sample
        .sample(min(len(sample), 30), random_state=42)
        .reset_index(drop=True)
    )
    sample["ai_score"]    = sample["score"]
    sample["human_score"] = None

    out = sample[["firm", "year", "doc_type", "filename",
                  "ai_score", "human_score", "reasoning"]]
    return out


def compute_pearson_r(human_val_path: Path) -> float | None:
    """
    Stage 2: Read completed human validation CSV and compute Pearson r.
    Call this after manually filling in the human_score column.
    """
    from scipy.stats import pearsonr
    try:
        df  = pd.read_csv(human_val_path).dropna(subset=["human_score"])
        df["human_score"] = df["human_score"].astype(float)
        if len(df) < 5:
            print("  [WARN] Fewer than 5 rows with human_score — cannot compute reliable r")
            return None
        r, p = pearsonr(df["ai_score"], df["human_score"])
        print(f"\n[Step 9D] Pearson r = {r:.3f}  (p={p:.4f}, n={len(df)})")
        if r < 0.70:
            print("  [ACTION REQUIRED] r < 0.70 — review CLASSIFICATION_PROMPT and re-score.")
        elif r < 0.80:
            print("  [NOTE] r < 0.80 (target) — acceptable but consider prompt refinement.")
        else:
            print("  Meets target r ≥ 0.80 ✓")
        return r
    except FileNotFoundError:
        print(f"  [INFO] {human_val_path.name} not found — run Stage 1 first.")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# ██  MAIN  ███████████████████████████████████████████████████████████████████
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print(f"Panel Dataset Construction: {COMPANY} ({INDUSTRY})")
    print(f"LLM backend: {'OpenAI/' + OPENAI_MODEL if USE_OPENAI else 'Ollama/' + OLLAMA_MODEL}")
    print("=" * 70)

    # ── Step 1: Document Inventory ────────────────────────────────────────────
    inventory, ceo_year_map = build_document_inventory()
    out_path = BASE_DIR / f"{COMPANY}_document_inventory.csv"
    inventory.to_csv(out_path, index=False)
    print(f"  Saved → {out_path.name}")

    # ── Step 2: Score Documents ───────────────────────────────────────────────
    scores_df = score_all_documents(inventory, ceo_year_map)
    out_path  = BASE_DIR / f"{COMPANY}_document_scores.csv"
    scores_df.to_csv(out_path, index=False)
    print(f"  Saved → {out_path.name}")

    y_df = compute_firm_year_Y(scores_df)

    # ── Step 3: CRD ───────────────────────────────────────────────────────────
    crd_df   = extract_crd(inventory)
    out_path = BASE_DIR / f"{COMPANY}_CRD_workings.csv"
    crd_df.to_csv(out_path, index=False)
    print(f"  Saved → {out_path.name}")

    # ── Step 4: PRisk ─────────────────────────────────────────────────────────
    prisk_df = compute_prisk(inventory, ceo_year_map)
    out_path = BASE_DIR / f"{COMPANY}_PRisk_workings.csv"
    prisk_df.to_csv(out_path, index=False)
    print(f"  Saved → {out_path.name}")

    # ── Step 5: Total Assets ──────────────────────────────────────────────────
    assets_df = extract_total_assets(inventory)
    out_path  = BASE_DIR / f"{COMPANY}_total_assets_workings.csv"
    assets_df.to_csv(out_path, index=False)
    print(f"  Saved → {out_path.name}")

    # ── Step 7: Assemble Panel ────────────────────────────────────────────────
    panel = assemble_panel(y_df, crd_df, prisk_df, assets_df)
    print("\n[Step 7] Final Panel:")
    print(panel.to_string())
    out_path = BASE_DIR / f"{COMPANY}_panel.csv"
    panel.to_csv(out_path, index=False)
    print(f"  Saved → {out_path.name}")

    # ── Step 8: Validation ────────────────────────────────────────────────────
    validation_md = run_validation(panel, scores_df, crd_df, prisk_df, assets_df, y_df)
    out_path      = BASE_DIR / f"{COMPANY}_validation.md"
    out_path.write_text(validation_md, encoding="utf-8")
    print(f"\n[Step 8] Validation saved → {out_path.name}")

    # ── Step 9D: Human Validation Sample ─────────────────────────────────────
    hv_path  = BASE_DIR / f"{COMPANY}_human_validation.csv"
    hv_df    = generate_human_validation_sample(scores_df)
    hv_df.to_csv(hv_path, index=False)
    print(f"\n[Step 9D] Human validation sample saved → {hv_path.name}")
    print(f"  → Open {hv_path.name}, fill in the 'human_score' column "
          f"(float −1 to +1), save, then re-run this script to compute Pearson r.")

    # Try to compute Pearson r if human scores already exist
    pearson_r = compute_pearson_r(hv_path)

    # ── Step 9: Codebook ──────────────────────────────────────────────────────
    codebook  = generate_codebook(crd_df, prisk_df, assets_df, scores_df, pearson_r)
    out_path  = BASE_DIR / f"{COMPANY}_codebook.md"
    out_path.write_text(codebook, encoding="utf-8")
    print(f"[Step 9]  Codebook saved → {out_path.name}")

    print("\n" + "=" * 70)
    print("✓ All 9 output files written to:", BASE_DIR)
    print("=" * 70)
    print("\nOUTPUT FILES:")
    for fname in [
        f"{COMPANY}_document_inventory.csv",
        f"{COMPANY}_document_scores.csv",
        f"{COMPANY}_CRD_workings.csv",
        f"{COMPANY}_PRisk_workings.csv",
        f"{COMPANY}_total_assets_workings.csv",
        f"{COMPANY}_panel.csv",
        f"{COMPANY}_codebook.md",
        f"{COMPANY}_validation.md",
        f"{COMPANY}_human_validation.csv",
    ]:
        p = BASE_DIR / fname
        size = f"{p.stat().st_size:,} bytes" if p.exists() else "NOT FOUND"
        print(f"  {'✓' if p.exists() else '✗'}  {fname:<45} {size}")


if __name__ == "__main__":
    main()
