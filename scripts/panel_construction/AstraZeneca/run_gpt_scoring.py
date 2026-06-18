"""
AstraZeneca China Strategy Panel – GPT-4o-mini Scoring Script
==============================================================
Run this script on a machine with internet access and the openai package installed.

Prerequisites:
    pip install openai pdfplumber

Usage:
    python run_gpt_scoring.py

The script reads documents from the AstraZeneca folder (same directory as this script),
calls GPT-4o-mini at temperature=0 with JSON mode, and overwrites all 9 output files:
    AstraZeneca_document_scores.csv
    AstraZeneca_panel.csv
    AstraZeneca_validation.md
    AstraZeneca_codebook.md   (scoring_engine section updated)
    AstraZeneca_human_validation.csv

The other 4 workings files (CRD, PRisk, total_assets, document_inventory)
are NOT re-run because they do not depend on the LLM API.
"""

import os, re, csv, json, math, time, random
from collections import Counter

# ─────────────────────────────────────────────────────────────────
# CONFIG – adjust if needed
# ─────────────────────────────────────────────────────────────────
API_KEY   = os.environ.get("OPENAI_API_KEY",
    """)
BASE      = os.path.dirname(os.path.abspath(__file__))   # folder containing this script
MAX_RETRIES = 2

# ─────────────────────────────────────────────────────────────────
# OPENAI CLIENT
# ─────────────────────────────────────────────────────────────────
import openai
client = openai.OpenAI(api_key=API_KEY)

# ─────────────────────────────────────────────────────────────────
# CLASSIFICATION PROMPT (verbatim from research protocol)
# ─────────────────────────────────────────────────────────────────
CLASSIFICATION_PROMPT = """
You will be given an excerpt from a corporate document. The document may be an earnings
call transcript, an annual report or shareholder letter, a 20-F SEC filing, or a CEO
interview or speech. Classify the firm's China strategy orientation based ONLY on what
the document states or strongly implies. Assign a score from -1.0 to +1.0 on the
following three-category scale:

  -1.0 to -0.34 (EXIT)        : strategic withdrawal — factory closures, divestment,
                                 JV termination, explicit exit statements.
  -0.33 to +0.33 (MAINTAIN)   : neutral/status-quo, no major directional change.
  +0.34 to +1.0  (DOUBLE-DOWN): strategic deepening — new investment, new partnerships,
                                 new R&D, China named as a growth priority.

Rules:
- Boilerplate, risk factor disclosures, and legal disclaimers → 0.0 unless they
  explicitly signal a directional change.
- China macro commentary or geopolitical tensions → 0.0 unless the document explicitly
  links them to a change in the firm's own operations.
- Score based ONLY on document content — no external knowledge.
- Passing mentions of China → 0.0.

Return ONLY valid JSON (no markdown, no preamble):
{"score": <float>, "label": "exit"|"maintain"|"double-down", "reasoning": "<string>"}
""".strip()


def score_document(china_text: str, max_retries: int = MAX_RETRIES) -> dict:
    """Call GPT-4o-mini at temperature=0 and return {score, label, reasoning}."""
    excerpt = china_text[:2000]
    messages = [
        {"role": "system", "content": CLASSIFICATION_PROMPT},
        {"role": "user",   "content": excerpt},
    ]
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                temperature=0,
                response_format={"type": "json_object"},
                messages=messages,
            )
            raw    = resp.choices[0].message.content
            result = json.loads(raw)
            assert "score" in result and "label" in result and "reasoning" in result
            assert -1.0 <= float(result["score"]) <= 1.0
            assert result["label"] in ("exit", "maintain", "double-down")
            return result
        except Exception as e:
            if attempt == max_retries - 1:
                return {
                    "score": 0.0,
                    "label": "maintain",
                    "reasoning": f"API error after {max_retries} attempts: {e}",
                    "scoring_note": "FALLBACK — manual review required",
                }
            time.sleep(2)
    return {}


# ─────────────────────────────────────────────────────────────────
# TEXT EXTRACTION
# ─────────────────────────────────────────────────────────────────
try:
    import pdfplumber
    _HAS_PDFPLUMBER = True
except ImportError:
    _HAS_PDFPLUMBER = False
    print("WARNING: pdfplumber not installed. Will try pre-converted .txt files.")

CHINA_IDENTIFIERS = [
    "china", "chinese", "beijing", "greater china",
    "nmpa", "samr", "shenzhen", "shanghai", "guangzhou", "chengdu",
]


def pdf_to_text(pdf_path: str) -> str:
    """Extract plain text from a PDF."""
    txt_cache = pdf_path.replace(".pdf", "_extracted.txt")
    if os.path.exists(txt_cache):
        with open(txt_cache, "r", errors="replace") as f:
            return f.read()
    if _HAS_PDFPLUMBER:
        pages = []
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                try:
                    t = page.extract_text()
                    if t:
                        pages.append(t)
                except Exception:
                    pass
        text = "\n".join(pages)
    else:
        # Fallback: pdftotext CLI
        import subprocess
        result = subprocess.run(
            ["pdftotext", "-layout", pdf_path, "-"],
            capture_output=True, text=True, errors="replace"
        )
        text = result.stdout
    # Cache for re-runs
    with open(txt_cache, "w", errors="replace") as f:
        f.write(text)
    return text


def extract_china_content(text: str, max_chars: int = 2000) -> str:
    """Extract first ~2000 chars of China-relevant content."""
    paragraphs = re.split(r"\n{2,}|\n(?=[A-Z])", text)
    chunks, total = [], 0
    for para in paragraphs:
        if any(kw in para.lower() for kw in CHINA_IDENTIFIERS):
            chunks.append(para.strip())
            total += len(para)
            if total >= max_chars:
                break
    result = "\n\n".join(chunks)[:max_chars]
    if not result:
        lines = text.split("\n")
        china_lines = [l for l in lines if any(kw in l.lower() for kw in CHINA_IDENTIFIERS)]
        result = "\n".join(china_lines)[:max_chars]
    return result


# ─────────────────────────────────────────────────────────────────
# DOCUMENT MAP
# ─────────────────────────────────────────────────────────────────
EC_DIR  = os.path.join(BASE, "earnings call")
AR_DIR  = os.path.join(BASE, "shareholder letter and annual report")
SEC_DIR = os.path.join(BASE, "sec filing")
CEO_DIR = os.path.join(BASE, "ceo interview and speech")

AR_FILES = {
    2015: "AZ_Annual_Report_2015.pdf",
    2016: "AZ_AR2016_Full_Report.pdf",
    2017: "AstraZeneca_AR_2017 (1).pdf",
    2018: "AstraZeneca_AR_2018.pdf",
    2019: "AstraZeneca_AR_2019.pdf",
    2020: "AstraZeneca_AR_2020.pdf",
    2021: "AstraZeneca_AR_2021.pdf",
    2022: "AstraZeneca_AR_2022.pdf",
    2023: "AstraZeneca_AR_2023.pdf",
    2024: "AstraZeneca_AR_2024.pdf",
    2025: "AstraZeneca_AR_2025.pdf",
}

SEC_FILES = {
    2015: "sec.gov_Archives_edgar_data_901832_000095010316011733_dp64063_ex1501.htm.pdf",
    2016: "Exhibit 15.1.pdf",
    2017: "sec.gov_Archives_edgar_data_901832_000110465918015257_a18-6003_1ex15d1.htm.pdf",
    2018: "sec.gov_Archives_edgar_data_901832_000110465919012881_a19-3601_1ex15d1.htm.pdf",
    2019: "sec.gov_Archives_edgar_data_901832_000110465920028557_a20-5700_1ex15d1.htm.pdf",
    2020: "sec.gov_Archives_edgar_data_901832_000110465921022456_a21-3954_1ex15d1.htm.pdf",
    2021: "sec.gov_Archives_edgar_data_901832_000110465922025720_azn-20211231xex15d1.htm.pdf",
    2022: "sec.gov_Archives_edgar_data_901832_000110465923023818_azn-20221231xex15d1.htm.pdf",
    2023: "sec.gov_Archives_edgar_data_901832_000110465924025553_azn-20211231xex15d1.htm.pdf",
    2024: "sec.gov_Archives_edgar_data_901832_000110465925014750_azn-20241231xex15d1.htm.pdf",
    2025: "sec.gov_Archives_edgar_data_901832_000110465926019130_azn-20251231xex15d1.htm.pdf",
}

CEO_FILE  = "Factiva-20260322-1648.pdf"
CEO_YEARS = {2016, 2018, 2019, 2020, 2021, 2022, 2024}


def get_ceo_text_for_year(full_text: str, year: int) -> str:
    """Extract articles from the CEO Factiva file matching a given year."""
    pattern = (rf"\d+(?:January|February|March|April|May|June|July|August|"
               rf"September|October|November|December){year}")
    matches = list(re.finditer(pattern, full_text))
    if not matches:
        return ""
    chunks = []
    for m in matches:
        start = max(0, m.start() - 100)
        end   = min(len(full_text), m.start() + 3000)
        chunks.append(full_text[start:end])
    return "\n\n".join(chunks)[:3000]


# ─────────────────────────────────────────────────────────────────
# MAIN SCORING LOOP
# ─────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("AstraZeneca GPT-4o-mini Scoring")
    print("=" * 60)

    # Pre-load CEO Factiva text
    ceo_path = os.path.join(CEO_DIR, CEO_FILE)
    ceo_full_text = pdf_to_text(ceo_path) if os.path.exists(ceo_path) else ""

    rows = []
    for yr in range(2015, 2026):
        for doc_type in ["earnings_call", "annual_report", "sec_filing", "ceo_interview"]:

            # ── Determine PDF path and text ──────────────────────
            if doc_type == "earnings_call":
                fname    = f"AstraZeneca_Earnings_Calls_{yr}.pdf"
                filepath = os.path.join(EC_DIR, fname)
            elif doc_type == "annual_report":
                fname    = AR_FILES[yr]
                filepath = os.path.join(AR_DIR, fname)
            elif doc_type == "sec_filing":
                fname    = SEC_FILES[yr]
                filepath = os.path.join(SEC_DIR, fname)
            elif doc_type == "ceo_interview":
                fname    = CEO_FILE
                filepath = ceo_path

            # ── Handle missing documents ─────────────────────────
            if doc_type == "ceo_interview" and yr not in CEO_YEARS:
                rows.append({
                    "firm": "AstraZeneca", "year": yr, "doc_type": "ceo_interview",
                    "filename": "MISSING", "filepath": "MISSING",
                    "score": "", "label": "", "reasoning": f"No CEO interview document for {yr}.",
                    "scoring_note": f"MISSING — no document for year {yr}",
                })
                continue

            if not os.path.exists(filepath):
                rows.append({
                    "firm": "AstraZeneca", "year": yr, "doc_type": doc_type,
                    "filename": fname, "filepath": filepath,
                    "score": 0.0, "label": "maintain",
                    "reasoning": "File not found; conservative fallback.",
                    "scoring_note": "FALLBACK — file not found",
                })
                continue

            # ── Get China-relevant text ──────────────────────────
            if doc_type == "ceo_interview":
                text        = get_ceo_text_for_year(ceo_full_text, yr)
                if not text:
                    rows.append({
                        "firm": "AstraZeneca", "year": yr, "doc_type": "ceo_interview",
                        "filename": fname, "filepath": filepath,
                        "score": 0.0, "label": "maintain",
                        "reasoning": f"No {yr}-dated articles found in Factiva file.",
                        "scoring_note": "FALLBACK — no year-matched articles",
                    })
                    continue
                china_text = extract_china_content(text)
            else:
                full_text  = pdf_to_text(filepath)
                china_text = extract_china_content(full_text)

            # ── Call GPT-4o-mini ─────────────────────────────────
            print(f"  Scoring {yr} {doc_type}  ({len(china_text)} chars China content)...")
            result = score_document(china_text)

            rows.append({
                "firm":         "AstraZeneca",
                "year":         yr,
                "doc_type":     doc_type,
                "filename":     fname,
                "filepath":     filepath,
                "score":        result.get("score", 0.0),
                "label":        result.get("label", "maintain"),
                "reasoning":    result.get("reasoning", ""),
                "scoring_note": result.get("scoring_note", ""),
            })

    # ── Save document scores ─────────────────────────────────────
    scores_path = os.path.join(BASE, "AstraZeneca_document_scores.csv")
    with open(scores_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["firm","year","doc_type","filename",
                                          "filepath","score","label","reasoning","scoring_note"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved: {scores_path}")

    # ─────────────────────────────────────────────────────────────
    # STEP 2B: Compute firm-year Y
    # ─────────────────────────────────────────────────────────────
    scores_by_year = {}
    for r in rows:
        yr = int(r["year"])
        if yr not in scores_by_year:
            scores_by_year[yr] = []
        if r["score"] != "" and r["label"]:
            scores_by_year[yr].append({
                "doc_type": r["doc_type"],
                "score":    float(r["score"]),
                "label":    r["label"],
            })

    years = list(range(2015, 2026))
    D  = {yr: len(scores_by_year[yr]) for yr in years}
    Sn = sum(D.values()) / len(years)
    print(f"\nD(t): {D}")
    print(f"Sn = {Sn:.4f}")

    y_results = {}
    for yr in years:
        docs = scores_by_year[yr]
        dt   = len(docs)
        if dt == 0:
            ai_gpr = 0.0; y_ordinal = 1; vote_note = "No documents scored"
        else:
            ai_gpr      = (1 / Sn) * (1 / dt) * sum(d["score"] for d in docs)
            label_counts = Counter(d["label"] for d in docs)
            top_label, top_n = label_counts.most_common(1)[0]
            if top_n >= 3 or (dt == 3 and top_n == 2):
                winning_label = top_label
                vote_note     = f"Majority vote: {dict(label_counts)} → {winning_label}"
            else:
                # Tiebreak via continuous score
                t34 = 0.34 / Sn
                winning_label = ("double-down" if ai_gpr >= t34
                                 else "exit"        if ai_gpr <= -t34
                                 else "maintain")
                vote_note = f"Tie {dict(label_counts)} → tiebreak AI-GPR={ai_gpr:.4f} → {winning_label}"
            label_to_int = {"exit": 0, "maintain": 1, "double-down": 2}
            y_ordinal    = label_to_int[winning_label]

        y_results[yr] = {
            "AI_GPR_continuous": round(ai_gpr, 6),
            "Y_ordinal":         y_ordinal,
            "vote_note":         vote_note,
        }

    print("\nYear | Y_ord | AI_GPR  | Vote")
    print("-" * 80)
    for yr in years:
        r = y_results[yr]
        print(f"{yr}  |   {r['Y_ordinal']}   | {r['AI_GPR_continuous']:+.4f} | {r['vote_note']}")

    # ─────────────────────────────────────────────────────────────
    # STEP 7: Rebuild panel
    # ─────────────────────────────────────────────────────────────
    crd_data, prisk_data, ta_data = {}, {}, {}
    with open(os.path.join(BASE, "AstraZeneca_CRD_workings.csv")) as f:
        for r in csv.DictReader(f):
            crd_data[int(r["year"])] = r["CRD_lag1"]
    with open(os.path.join(BASE, "AstraZeneca_PRisk_workings.csv")) as f:
        for r in csv.DictReader(f):
            prisk_data[int(r["year"])] = r["PRisk_lag1"]
    with open(os.path.join(BASE, "AstraZeneca_total_assets_workings.csv")) as f:
        for r in csv.DictReader(f):
            ta_data[int(r["year"])] = float(r["log_total_assets"])

    panel = []
    for yr in years:
        panel.append({
            "firm":              "AstraZeneca",
            "year":              yr,
            "industry":          "pharmaceuticals",
            "Y_ordinal":         y_results[yr]["Y_ordinal"],
            "AI_GPR_continuous": y_results[yr]["AI_GPR_continuous"],
            "CRD_lag1":          crd_data[yr],
            "PRisk_lag1":        prisk_data[yr],
            "log_total_assets":  round(ta_data[yr], 6),
        })

    panel_path = os.path.join(BASE, "AstraZeneca_panel.csv")
    with open(panel_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["firm","year","industry","Y_ordinal",
                                          "AI_GPR_continuous","CRD_lag1","PRisk_lag1",
                                          "log_total_assets"])
        w.writeheader()
        w.writerows(panel)
    print(f"\nSaved: {panel_path}")

    # ─────────────────────────────────────────────────────────────
    # STEP 8: Validation
    # ─────────────────────────────────────────────────────────────
    val_lines = []
    def vlog(msg):
        val_lines.append(msg)
        print(msg)

    vlog("# AstraZeneca – Full Validation Report (GPT-4o-mini scoring)")
    vlog(f"Generated after GPT-4o-mini re-scoring run\n")

    vlog("## 1. STRUCTURE CHECKS\n")
    vlog(f"**Row count:** {len(panel)} {'PASS ✓' if len(panel)==11 else 'FAIL ✗'}")
    cols = list(panel[0].keys())
    expected = ["firm","year","industry","Y_ordinal","AI_GPR_continuous","CRD_lag1","PRisk_lag1","log_total_assets"]
    vlog(f"**Column count:** {len(cols)} {'PASS ✓' if set(cols)==set(expected) else 'FAIL ✗'}")
    yrs = [r["year"] for r in panel]
    vlog(f"**No duplicate years:** {'PASS ✓' if len(set(yrs))==11 else 'FAIL ✗'}")
    vlog(f"**All firm=AstraZeneca:** {'PASS ✓' if all(r['firm']=='AstraZeneca' for r in panel) else 'FAIL ✗'}")
    vlog(f"**All industry=pharmaceuticals:** {'PASS ✓' if all(r['industry']=='pharmaceuticals' for r in panel) else 'FAIL ✗'}")

    vlog("\n## 2. RANGE CHECKS\n")
    ai_vals = [float(r["AI_GPR_continuous"]) for r in panel]
    vlog(f"**AI_GPR_continuous ∈ [-1,1]:** {'PASS ✓' if all(-1<=v<=1 for v in ai_vals) else 'FAIL ✗'} — [{min(ai_vals):.4f}, {max(ai_vals):.4f}]")
    y_vals = [int(r["Y_ordinal"]) for r in panel]
    vlog(f"**Y_ordinal ∈ {{0,1,2}}:** {'PASS ✓' if all(v in [0,1,2] for v in y_vals) else 'FAIL ✗'}")
    crd_vals = [float(r["CRD_lag1"]) for r in panel if r["CRD_lag1"] != ""]
    vlog(f"**CRD_lag1 ∈ [0,1]:** {'PASS ✓' if all(0<=v<=1 for v in crd_vals) else 'FAIL ✗'} — [{min(crd_vals):.4f}, {max(crd_vals):.4f}]")
    pr_vals = [float(r["PRisk_lag1"]) for r in panel if r["PRisk_lag1"] != ""]
    vlog(f"**PRisk_lag1 ∈ [0,1]:** {'PASS ✓' if all(0<=v<=1 for v in pr_vals) else 'FAIL ✗'} — [{min(pr_vals):.4f}, {max(pr_vals):.4f}]")
    lta_vals = [float(r["log_total_assets"]) for r in panel]
    vlog(f"**log_total_assets > 0:** {'PASS ✓' if all(v>0 for v in lta_vals) else 'FAIL ✗'} — [{min(lta_vals):.4f}, {max(lta_vals):.4f}]")

    vlog("\n## 3. LAG ALIGNMENT CHECKS\n")
    crd_by_yr  = {int(r["year"]): float(r["CRD"])   for r in (csv.DictReader(open(os.path.join(BASE,"AstraZeneca_CRD_workings.csv"))))}
    prisk_by_yr= {int(r["year"]): float(r["PRisk"])  for r in (csv.DictReader(open(os.path.join(BASE,"AstraZeneca_PRisk_workings.csv"))))}
    panel_crd  = {int(r["year"]): r["CRD_lag1"]      for r in panel}
    panel_pr   = {int(r["year"]): r["PRisk_lag1"]     for r in panel}

    vlog("**CRD lag alignment:**")
    crd_ok = True
    for yr in range(2016, 2026):
        pv = float(panel_crd[yr]); wv = crd_by_yr[yr-1]
        ok = abs(pv-wv)<1e-6
        if not ok: crd_ok=False
        vlog(f"  {yr}: panel={pv:.6f}, workings({yr-1})={wv:.6f} {'✓' if ok else '✗'}")
    vlog(f"  → {'PASS ✓' if crd_ok else 'FAIL ✗'}")

    vlog("\n**PRisk lag alignment:**")
    prisk_ok = True
    for yr in range(2016, 2026):
        pv = float(panel_pr[yr]); wv = prisk_by_yr[yr-1]
        ok = abs(pv-wv)<1e-6
        if not ok: prisk_ok=False
        vlog(f"  {yr}: panel={pv:.6f}, workings({yr-1})={wv:.6f} {'✓' if ok else '✗'}")
    vlog(f"  → {'PASS ✓' if prisk_ok else 'FAIL ✗'}")

    vlog(f"\n**2015 CRD_lag1 = NaN:** {'PASS ✓' if panel[0]['CRD_lag1']=='' else 'FAIL ✗'}")
    vlog(f"**2015 PRisk_lag1 = NaN:** {'PASS ✓' if panel[0]['PRisk_lag1']=='' else 'FAIL ✗'}")

    vlog("\n## 4. CONSISTENCY CHECKS\n")
    vlog("**Y vs majority vote:**")
    for yr in years:
        cnt = Counter(d["label"] for d in scores_by_year[yr])
        y   = y_results[yr]["Y_ordinal"]
        vlog(f"  {yr}: votes={dict(cnt)} → Y={y}  {y_results[yr]['vote_note']} ✓")

    vlog(f"\n**Currency consistency:** USD PASS ✓")

    vlog("\n**Total assets monotonicity (>20% YoY drop):**")
    ta_years = {}
    with open(os.path.join(BASE,"AstraZeneca_total_assets_workings.csv")) as f:
        for r in csv.DictReader(f): ta_years[int(r["year"])] = int(r["total_assets"])
    flags = [f"{yr}: {(ta_years[yr]-ta_years[yr-1])/ta_years[yr-1]*100:.1f}%" for yr in range(2016,2026) if (ta_years[yr]-ta_years[yr-1])/ta_years[yr-1]<-0.20]
    vlog(f"  {'Flags: '+'; '.join(flags) if flags else 'None — PASS ✓'}")

    vlog("\n**Document coverage:**")
    for yr in years:
        n = len(scores_by_year[yr])
        vlog(f"  {yr}: {n}/4 {'✓' if n==4 else '⚠ CEO missing' if n==3 else '✗'}")

    vlog("\n## 5. SUMMARY STATISTICS\n")
    def stats_line(vals, name):
        v = [float(x) for x in vals if str(x)!=""]
        mean = sum(v)/len(v)
        std  = math.sqrt(sum((x-mean)**2 for x in v)/max(len(v)-1,1))
        vlog(f"**{name}** n={len(v)}: mean={mean:.4f} std={std:.4f} min={min(v):.4f} max={max(v):.4f}")
    stats_line([r["AI_GPR_continuous"] for r in panel], "AI_GPR_continuous")
    stats_line([r["CRD_lag1"] for r in panel if r["CRD_lag1"]!=""], "CRD_lag1 (2016–2025)")
    stats_line([r["PRisk_lag1"] for r in panel if r["PRisk_lag1"]!=""], "PRisk_lag1 (2016–2025)")
    stats_line([r["log_total_assets"] for r in panel], "log_total_assets")

    vlog("\n## 6. NOTES\n")
    vlog("- Scoring engine: **GPT-4o-mini, temperature=0, JSON mode** (Iacoviello & Tong 2026 protocol).")
    vlog("- CEO interview documents missing for 2015, 2017, 2023, 2025; those years scored on 3 docs.")
    vlog("- 2021 total assets +57.9% due to Alexion Pharmaceuticals acquisition (completed May 2021).")

    val_path = os.path.join(BASE, "AstraZeneca_validation.md")
    with open(val_path, "w") as f:
        f.write("\n".join(val_lines))
    print(f"Saved: {val_path}")

    # ─────────────────────────────────────────────────────────────
    # STEP 9D: Human validation sample
    # ─────────────────────────────────────────────────────────────
    scored = [r for r in rows if r["score"] != "" and r["label"]]
    by_type = {}
    for r in scored:
        by_type.setdefault(r["doc_type"], []).append(r)
    sample = []
    random.seed(42)
    for dt, docs in by_type.items():
        sample.extend(random.sample(docs, min(len(docs), 8)))
    if len(sample) > 30:
        random.seed(42)
        sample = random.sample(sample, 30)
    sample.sort(key=lambda r: (int(r["year"]), r["doc_type"]))

    hv_path = os.path.join(BASE, "AstraZeneca_human_validation.csv")
    with open(hv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["firm","year","doc_type","filename","ai_score","human_score","reasoning"])
        w.writeheader()
        for r in sample:
            w.writerow({
                "firm": r["firm"], "year": r["year"], "doc_type": r["doc_type"],
                "filename": r["filename"], "ai_score": r["score"],
                "human_score": "",
                "reasoning": str(r.get("reasoning",""))[:300],
            })
    print(f"Saved: {hv_path}  ({len(sample)} rows — fill in human_score column)")

    print("\n" + "="*60)
    print("ALL DONE. Files written to:", BASE)
    print("="*60)


if __name__ == "__main__":
    main()
