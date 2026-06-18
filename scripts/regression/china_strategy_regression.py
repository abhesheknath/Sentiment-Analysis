"""
=============================================================================
China Strategy Regression Analysis – Task 3
Topic: Financial and Market-Level Drivers of Foreign Firms' China
       Maintenance or Expansion Strategy (2015–2025)
=============================================================================
Firms  : Pfizer, AstraZeneca, Novartis | Toyota, BMW, Tesla |
         Microsoft, SAP, NVIDIA
Dep. var: Y – China strategy (1 = Maintain, 2 = Double-Down)

NOTE ON THE SAMPLE
  ▸ No Exit (Y=0) observations are present → binary ordered outcome.
  ▸ IT sector firms (Microsoft, NVIDIA, SAP) are all Y=1 in every year.
    Including sector dummies in logit models therefore causes complete
    separation (sector_IT perfectly predicts Y=1). Sector dummies are
    therefore EXCLUDED from regression models and used only in descriptive
    figures. The firm FEs in the LPM benchmark absorb sector variation.
  ▸ Microsoft (CRD_lag1 all NaN) and Toyota (PRisk_lag1 all NaN) are
    excluded from extended specifications that include those regressors.

SPECIFICATIONS
  Model 1a – Ordered Logit, Spec A (N=99): tension_index, log_total_assets
  Model 1b – Ordered Logit, Spec B (N=67): + china_rev_share, political_risk
             (excludes Microsoft & Toyota due to structural NaN)
  Model 2  – Binary Logit,  Spec A (N=99): same regressors as 1a
  Model 3  – FE-LPM, Spec A (N=99): firm fixed effects, clustered SEs

COLUMN MAPPING (CSV → analysis names)
  Y_ordinal          → Y                (1=Maintain, 2=Double-Down)
  industry           → sector           (pharmaceuticals / automotive / IT)
  CRD_lag1           → china_rev_share  (China Revenue Dependence, 1-yr lag)
  AI_GPR_continuous  → tension_index    (AI-adjusted Geopolitical Risk)
  PRisk_lag1         → political_risk   (Political Risk, 1-yr lag)
  log_total_assets   → log_total_assets (unchanged, firm size control)

REQUIREMENTS
  pip install pandas numpy statsmodels scikit-learn matplotlib seaborn openpyxl

USAGE
  python china_strategy_regression.py
  All outputs saved to the same folder as this script.
=============================================================================
"""

# ── 0. IMPORTS ────────────────────────────────────────────────────────────────
import warnings
warnings.filterwarnings("ignore")

import os
import numpy  as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

from statsmodels.miscmodels.ordinal_model import OrderedModel
import statsmodels.formula.api            as smf
import statsmodels.api                    as sm
from sklearn.preprocessing                import StandardScaler

# ── 1. CONFIGURATION ─────────────────────────────────────────────────────────
_HERE     = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(_HERE, "panel_dataset_all_firms.csv")
OUT_DIR   = _HERE
FIGSIZE   = (10, 5)

# Two Y classes only (no Exit in this sample)
_PAL    = ["#aec7e8", "#1f77b4"]
_LABELS = {1: "Maintain", 2: "Double-Down"}
_ORDER  = ["Maintain", "Double-Down"]

# ── 2. DATA LOADING ───────────────────────────────────────────────────────────
def load_panel() -> pd.DataFrame:
    """
    Load panel_dataset_all_firms.csv and rename to analysis namespace.
    """
    df = pd.read_csv(DATA_PATH)
    df = df.rename(columns={
        "Y_ordinal"         : "Y",
        "industry"          : "sector",
        "CRD_lag1"          : "china_rev_share",
        "AI_GPR_continuous" : "tension_index",
        "PRisk_lag1"        : "political_risk",
    })
    sector_map = {
        "pharmaceuticals"       : "Health_Care",
        "automotive"            : "Automotive",
        "information_technology": "IT",
    }
    df["sector"] = df["sector"].map(sector_map)

    print(f"[OK] Loaded panel: {df.shape[0]} rows × {df.shape[1]} cols")
    print(f"     Firms  : {sorted(df['firm'].unique())}")
    print(f"     Years  : {df['year'].min()}–{df['year'].max()}")
    print(f"     Y dist : {df['Y'].value_counts().sort_index().to_dict()}")
    return df


# ── 3. PREPROCESSING ─────────────────────────────────────────────────────────
def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardise continuous regressors (z-scores) and encode ordered Y.
    Sector dummies are NOT created here because they cause complete
    separation in logit models (IT always Y=1). Sector is used only
    in descriptive figures via the raw 'sector' column.
    """
    df = df.copy()

    # Ordered Y
    observed = sorted(df["Y"].unique())
    df["Y_cat"] = pd.Categorical(df["Y"], categories=observed, ordered=True)
    print(f"\n[INFO] Y value counts: {df['Y'].value_counts().sort_index().to_dict()}")
    if len(observed) < 3:
        print(f"[NOTE] {len(observed)} Y categories observed "
              f"({', '.join(str(v)+'='+_LABELS[v] for v in observed)}). "
              "No Exit (0) cases. IT sector firms are all Y=1.")

    # Standardise continuous regressors
    cont_vars = ["tension_index", "china_rev_share", "political_risk", "log_total_assets"]
    present   = [v for v in cont_vars if v in df.columns]
    scaler    = StandardScaler()
    df[[f"{v}_std" for v in present]] = scaler.fit_transform(df[present].astype(float))

    # Missing-value report
    miss = df[present].isnull().sum()
    miss = miss[miss > 0]
    if not miss.empty:
        print(f"[WARN] NaNs in raw regressors (handled by listwise deletion):\n{miss.to_string()}")

    return df


def _reg_df(df: pd.DataFrame, xcols: list) -> pd.DataFrame:
    """Listwise deletion on regression regressors + Y."""
    sub     = df[xcols + ["Y", "Y_cat", "firm"]].dropna()
    dropped = len(df) - len(sub)
    firms   = sorted(sub["firm"].unique())
    if dropped:
        print(f"  [NOTE] {dropped} rows dropped → N={len(sub)}, "
              f"{len(firms)} firms: {firms}")
    return sub


# ── 4. REGRESSION MODELS ─────────────────────────────────────────────────────

# Specification A: all 99 obs (no NaN regressors)
XCOLS_A = ["tension_index_std", "log_total_assets_std"]

# Specification B: 67 obs (adds CRD + political risk; drops MS & Toyota)
XCOLS_B = ["tension_index_std", "china_rev_share_std",
           "political_risk_std", "log_total_assets_std"]


def run_ordered_logit(df: pd.DataFrame):
    """
    Ordered Logistic Regression – two specifications.

    Spec A (N=99): tension_index + log_total_assets
    Spec B (N=67): + china_rev_share + political_risk
                   (Microsoft & Toyota excluded due to structural NaN)

    Sector dummies excluded: IT firms never Double-Down → complete
    separation. Sector variation is absorbed by firm FEs in Model 3.

    Positive coefficients → higher probability of Double-Down (Y=2).
    """
    print("\n" + "="*65)
    print("MODEL 1: Ordered Logistic Regression")
    print("="*65)

    results = {}
    for tag, xcols in [("A (N=99)", XCOLS_A), ("B (N=67)", XCOLS_B)]:
        print(f"\n  — Spec {tag} | Regressors: {xcols}")
        sub    = _reg_df(df, xcols)
        model  = OrderedModel(sub["Y_cat"], sub[xcols].astype(float), distr="logit")
        res    = model.fit(method="bfgs", disp=False)
        print(res.summary())
        results[tag] = (res, xcols, sub)

    return results


def run_binary_logit(df: pd.DataFrame):
    """
    Binary Logit (robustness check, Spec A only).
    Y recoded: 0 = Maintain, 1 = Double-Down.
    Consistent sign/significance with Ordered Logit validates proportional-odds.
    """
    print("\n" + "="*65)
    print("MODEL 2: Binary Logit  (robustness, Spec A – N=99)")
    print("="*65)
    sub = _reg_df(df, XCOLS_A).copy()
    sub["Y_bin"] = (sub["Y"] - 1).astype(int)
    X   = sm.add_constant(sub[XCOLS_A].astype(float))
    res = sm.Logit(sub["Y_bin"], X).fit(disp=False)
    print(res.summary())
    return res, sub


def run_fe_lpm(df: pd.DataFrame):
    """
    Linear Probability Model + Firm Fixed Effects (benchmark, Spec A).
    Y recoded to 0/1. Within-group demeaning; SEs clustered at firm level.
    Coefficients = %-point change in P(Double-Down).
    Firm FEs implicitly absorb sector variation.
    """
    print("\n" + "="*65)
    print("MODEL 3: FE-LPM  (benchmark, Spec A – N=99)")
    print("="*65)
    sub  = _reg_df(df, XCOLS_A).copy()
    df2  = sub.copy()
    df2["Y_bin"] = (df2["Y"] - 1).astype(int)

    for col in XCOLS_A + ["Y_bin"]:
        df2[col + "_dm"] = (
            df2[col].astype(float) - df2.groupby("firm")[col].transform("mean")
        )
    formula = "Y_bin_dm ~ " + " + ".join(f"{c}_dm" for c in XCOLS_A) + " - 1"
    res = smf.ols(formula, data=df2).fit(
        cov_type="cluster", cov_kwds={"groups": df2["firm"]}
    )
    print(res.summary())
    return res


# ── 5. VISUALISATIONS ─────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="muted")


def _save(name: str):
    plt.savefig(f"{OUT_DIR}/{name}", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Saved] {name}")


def fig1_y_distribution(df: pd.DataFrame):
    """Fig 1 – Overall Y distribution + breakdown by sector."""
    df2 = df.copy()
    df2["Strategy"] = df2["Y"].map(_LABELS)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    counts = df2["Strategy"].value_counts().reindex(_ORDER, fill_value=0)
    bars   = axes[0].bar(_ORDER, counts.values, color=_PAL, edgecolor="k")
    axes[0].set_title("Overall Distribution of China Strategy (Y)", fontsize=12)
    axes[0].set_ylabel("Firm-Year Observations")
    for bar, v in zip(bars, counts.values):
        axes[0].text(bar.get_x() + bar.get_width()/2, v + 0.3,
                     str(int(v)), ha="center", fontsize=10)

    ct = (df2.groupby(["sector", "Strategy"])
              .size().unstack(fill_value=0)
              .reindex(columns=_ORDER, fill_value=0))
    ct.plot(kind="bar", ax=axes[1], color=_PAL, edgecolor="k", rot=0)
    axes[1].set_title("Distribution by Sector\n"
                      "(Note: IT = 0 Double-Down → excluded from logit sector dummies)",
                      fontsize=10)
    axes[1].set_ylabel("Firm-Year Observations")
    axes[1].legend(title="Strategy")
    axes[1].set_xlabel("")

    plt.tight_layout()
    _save("fig1_y_distribution.png")


def fig2_y_over_time(df: pd.DataFrame):
    """Fig 2 – Stacked area: % of firms per strategy state by year."""
    df2 = df.copy()
    df2["Strategy"] = df2["Y"].map(_LABELS)
    ct  = (df2.groupby(["year", "Strategy"]).size()
              .unstack(fill_value=0)
              .reindex(columns=_ORDER, fill_value=0)
              .apply(lambda r: r / r.sum() * 100, axis=1))
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ct.plot.area(ax=ax, color=_PAL, alpha=0.80)
    ax.set_title("China Strategy State Over Time (% of Firms per Year)", fontsize=12)
    ax.set_xlabel("Year")
    ax.set_ylabel("Share of Firms (%)")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter())
    ax.legend(title="Strategy", loc="upper left")
    plt.tight_layout()
    _save("fig2_y_over_time.png")


def fig3_heatmap_firm_year(df: pd.DataFrame):
    """Fig 3 – Firm × year annotated heatmap of strategy state."""
    pivot = df.pivot(index="firm", columns="year", values="Y")
    cmap  = sns.color_palette(["#aec7e8", "#1f77b4"], as_cmap=True)
    fig, ax = plt.subplots(figsize=(14, 5))
    sns.heatmap(pivot, ax=ax, cmap=cmap, vmin=1, vmax=2,
                linewidths=0.5, linecolor="white",
                cbar_kws={"ticks": [1, 2],
                          "label": "Y  (1=Maintain  2=Double-Down)"},
                annot=True, fmt="d")
    ax.set_title("China Strategy by Firm and Year", fontsize=12)
    ax.set_xlabel("Year")
    ax.set_ylabel("")
    plt.tight_layout()
    _save("fig3_heatmap_firm_year.png")


def fig4_correlation_matrix(df: pd.DataFrame):
    """Fig 4 – Lower-triangle correlation heatmap (Y + all raw regressors)."""
    cols    = ["Y", "tension_index", "china_rev_share",
               "political_risk", "log_total_assets"]
    rename  = {
        "Y"               : "Strategy (Y)",
        "tension_index"   : "AI GPR\n(Tension)",
        "china_rev_share" : "China Rev.\nShare (CRD)",
        "political_risk"  : "Political\nRisk",
        "log_total_assets": "Log Total\nAssets",
    }
    corr = df[[c for c in cols if c in df.columns]].rename(columns=rename).corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, mask=mask, ax=ax, annot=True, fmt=".2f",
                cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                linewidths=0.5, square=True, cbar_kws={"shrink": 0.8})
    ax.set_title("Correlation Matrix: Y and Explanatory Variables\n"
                 "(Pairwise complete obs)", fontsize=11)
    plt.tight_layout()
    _save("fig4_correlation_matrix.png")


def fig5_coef_plot(results: dict):
    """
    Fig 5 – Side-by-side coefficient plots for Ordered Logit Spec A & B.
    Blue = positive (→ Double-Down); Red = negative (→ Maintain).
    """
    short = {
        "tension_index_std"    : "AI Geopolitical\nRisk",
        "china_rev_share_std"  : "China Rev. Share\n(CRD)",
        "political_risk_std"   : "Political Risk",
        "log_total_assets_std" : "Firm Size\n(Log Assets)",
    }
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, (tag, (res, xcols, _)) in zip(axes, results.items()):
        n      = len(xcols)
        params = res.params.iloc[:n]
        conf   = res.conf_int().iloc[:n]
        labels = [short.get(c, c) for c in params.index]
        colors = ["#1f77b4" if p >= 0 else "#d62728" for p in params.values]
        y_pos  = list(range(n))

        ax.barh(y_pos, params.values,
                xerr=[params.values - conf.iloc[:, 0].values,
                      conf.iloc[:, 1].values - params.values],
                color=colors, align="center", alpha=0.8,
                ecolor="black", capsize=5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=9)
        ax.axvline(0, color="black", lw=0.9, linestyle="--")
        ax.set_xlabel("Ordered Logit Coefficient (std. X)")
        ax.set_title(f"Spec {tag}\n(Blue = more Double-Down)")

    fig.suptitle("Ordered Logit Coefficient Plots with 95% CI", fontsize=12, y=1.02)
    plt.tight_layout()
    _save("fig5_coef_plot.png")


def fig6_predicted_probs(results: dict):
    """
    Fig 6 – Predicted probabilities across tension_index for Spec A (N=99).
    All other regressors held at their sample mean.
    """
    tag = "A (N=99)"
    res, xcols, sub = results[tag]
    focus       = "tension_index_std"
    focus_label = "AI Geopolitical Risk / Tension (standardised)"
    n_cls       = len(res.model.endog_names)

    grid  = np.linspace(sub[focus].min(), sub[focus].max(), 100)
    Xmean = sub[xcols].astype(float).mean()

    rows = []
    for val in grid:
        xv = Xmean.copy()
        xv[focus] = val
        rows.append(res.predict(xv.values.reshape(1, -1))[0])

    probs_df = pd.DataFrame(rows, columns=_ORDER[:n_cls])
    fig, ax  = plt.subplots(figsize=FIGSIZE)
    for col, color in zip(probs_df.columns, _PAL[:n_cls]):
        ax.plot(grid, probs_df[col], label=col, color=color, lw=2)

    ax.set_xlabel(focus_label)
    ax.set_ylabel("Predicted Probability")
    ax.set_title(f"Predicted Strategy Probabilities vs {focus_label}\n"
                 "(Other variables at sample mean, Spec A N=99)")
    ax.legend(title="Strategy")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    plt.tight_layout()
    _save("fig6_predicted_probs.png")


def fig7_boxplots_by_strategy(df: pd.DataFrame):
    """Fig 7 – Key variable distributions by strategy class."""
    df2 = df.copy()
    df2["Strategy"] = df2["Y"].map(_LABELS)
    key_vars = {
        "china_rev_share"  : "China Rev. Share (CRD)",
        "tension_index"    : "AI Geopolitical Risk",
        "political_risk"   : "Political Risk",
        "log_total_assets" : "Log Total Assets",
    }
    existing = {k: v for k, v in key_vars.items() if k in df2.columns}
    fig, axes = plt.subplots(1, len(existing), figsize=(14, 5))
    for ax, (col, label) in zip(axes, existing.items()):
        sns.boxplot(data=df2, x="Strategy", y=col, order=_ORDER,
                    ax=ax, palette=_PAL)
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("")
    fig.suptitle("Key Variables by China Strategy Class", fontsize=13, y=1.02)
    plt.tight_layout()
    _save("fig7_boxplots_by_strategy.png")


def fig8_tension_vs_revenue(df: pd.DataFrame):
    """
    Fig 8 – Scatter: AI GPR (tension) vs China Revenue Share (CRD),
    coloured by strategy state. Highlights the push-pull dynamic.
    """
    colors  = {1: "#aec7e8", 2: "#1f77b4"}
    markers = {1: "s",       2: "o"}
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for y_val, grp in df.groupby("Y"):
        ax.scatter(grp["tension_index"], grp["china_rev_share"],
                   c=colors[y_val], marker=markers[y_val],
                   label=_LABELS[y_val], alpha=0.70, s=55,
                   edgecolors="k", linewidths=0.4)
    ax.set_xlabel("AI Geopolitical Risk Index (tension_index)")
    ax.set_ylabel("China Revenue Dependence – CRD (1-yr lag)")
    ax.set_title("China Revenue Share vs Geopolitical Tension\nColoured by Strategy State")
    ax.legend(title="Strategy")
    plt.tight_layout()
    _save("fig8_tension_vs_revenue.png")


def fig9_tension_over_time(df: pd.DataFrame):
    """
    Fig 9 – AI Geopolitical Risk by firm over time (line chart, by sector).
    Contextualises spikes (2018 trade war, 2022–23 export controls, etc.).
    """
    sector_order  = ["Health_Care", "Automotive", "IT"]
    sector_colors = {
        "Health_Care": ["#d62728", "#e07070", "#f4b8b8"],
        "Automotive" : ["#1f77b4", "#6baed6", "#bdd7e7"],
        "IT"         : ["#2ca02c", "#74c476", "#c7e9c0"],
    }
    fig, axes = plt.subplots(1, 3, figsize=(16, 4), sharey=True)
    for ax, sec in zip(axes, sector_order):
        firms_in = sorted(df[df["sector"] == sec]["firm"].unique())
        for firm, color in zip(firms_in, sector_colors.get(sec, ["grey"]*3)):
            sub = df[df["firm"] == firm].sort_values("year")
            ax.plot(sub["year"], sub["tension_index"],
                    marker="o", label=firm, color=color, lw=1.8, ms=5)
        ax.set_title(sec, fontsize=11)
        ax.set_xlabel("Year")
        ax.xaxis.set_major_locator(mticker.MultipleLocator(2))
        ax.legend(fontsize=8)
        if ax is axes[0]:
            ax.set_ylabel("AI Geopolitical Risk (tension_index)")
    fig.suptitle("AI Geopolitical Risk by Firm, 2015–2025", fontsize=12, y=1.02)
    plt.tight_layout()
    _save("fig9_tension_over_time.png")


# ── 6. REGRESSION COMPARISON TABLE ───────────────────────────────────────────
def export_regression_table(ol_results: dict, res_bl, res_fe):
    """
    Four-column table: Ord. Logit Spec A | Ord. Logit Spec B |
                       Binary Logit      | FE-LPM
    Significance: *** p<0.01  ** p<0.05  * p<0.10
    """
    def _stars(p):
        return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""

    short = {
        "tension_index_std"    : "AI Geopolitical Risk",
        "china_rev_share_std"  : "China Rev. Share (CRD)",
        "political_risk_std"   : "Political Risk",
        "log_total_assets_std" : "Log Total Assets",
    }
    all_vars = list(dict.fromkeys(
        [short.get(c, c) for c in XCOLS_A] +
        [short.get(c, c) for c in XCOLS_B]
    ))
    tbl = pd.DataFrame(index=all_vars)

    def _fill(res, xcols, col_name, fe=False):
        n      = len(xcols)
        params = res.params.iloc[:n] if not fe else res.params
        pvals  = res.pvalues.iloc[:n] if not fe else res.pvalues
        raw    = {}
        for c, p, v in zip(params.index, params.values, pvals.values):
            label = short.get(c.replace("_dm",""), c.replace("_dm","")
                              .replace("_std","").replace("_"," ").title())
            raw[label] = f"{p:.4f}{_stars(v)}"
        tbl[col_name] = [raw.get(idx, "") for idx in all_vars]

    res_olA, xcols_A, _ = ol_results["A (N=99)"]
    res_olB, xcols_B, _ = ol_results["B (N=67)"]

    _fill(res_olA, xcols_A, "(1) Ord. Logit A\n(N=99)")
    _fill(res_olB, xcols_B, "(2) Ord. Logit B\n(N=67)")

    # Binary logit
    bl_p  = res_bl.params.drop("const", errors="ignore")
    bl_v  = res_bl.pvalues.drop("const", errors="ignore")
    bl_map = {short.get(c, c): f"{p:.4f}{_stars(v)}"
              for c, p, v in zip(bl_p.index, bl_p.values, bl_v.values)}
    tbl["(3) Binary Logit\n(N=99)"] = [bl_map.get(i, "") for i in all_vars]

    # FE-LPM
    fe_p = res_fe.params
    fe_v = res_fe.pvalues
    fe_map = {short.get(c.replace("_dm",""), c.replace("_dm","")
              .replace("_std","").replace("_"," ").title()): f"{p:.4f}{_stars(v)}"
              for c, p, v in zip(fe_p.index, fe_p.values, fe_v.values)}
    tbl["(4) FE-LPM\n(N=99)"] = [fe_map.get(i, "") for i in all_vars]

    # Footer
    footer_data = {
        "(1) Ord. Logit A\n(N=99)"  : "N=99 | All firms",
        "(2) Ord. Logit B\n(N=67)"  : "N=67 | Excl. MS & Toyota",
        "(3) Binary Logit\n(N=99)"  : "N=99 | Y recoded 0/1",
        "(4) FE-LPM\n(N=99)"        : "N=99 | Firm FE + Cluster SE",
    }
    footer = pd.DataFrame(footer_data, index=["Notes"])
    tbl    = pd.concat([tbl, footer])

    out = f"{OUT_DIR}/regression_table.xlsx"
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        tbl.to_excel(writer, sheet_name="Regression Results")
        ws = writer.sheets["Regression Results"]
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = 24
        ws.freeze_panes = "B2"

    print(f"[Saved] regression_table.xlsx  ({tbl.shape[0]} vars × {tbl.shape[1]} models)")
    return tbl


# ── 7. MAIN ───────────────────────────────────────────────────────────────────
def main():
    print("\n" + "="*65)
    print("China Strategy Regression Analysis – Task 3")
    print("="*65)

    df = load_panel()
    df = preprocess(df)

    # --- Regressions ---
    ol_results         = run_ordered_logit(df)
    res_bl, _sub_bl    = run_binary_logit(df)
    res_fe             = run_fe_lpm(df)

    # --- Figures ---
    fig1_y_distribution(df)
    fig2_y_over_time(df)
    fig3_heatmap_firm_year(df)
    fig4_correlation_matrix(df)
    fig5_coef_plot(ol_results)
    fig6_predicted_probs(ol_results)
    fig7_boxplots_by_strategy(df)
    fig8_tension_vs_revenue(df)
    fig9_tension_over_time(df)

    tbl = export_regression_table(ol_results, res_bl, res_fe)

    print("\n" + "="*65)
    print("[DONE] All outputs saved to:", OUT_DIR)
    for f in [
        "fig1_y_distribution.png",    "fig2_y_over_time.png",
        "fig3_heatmap_firm_year.png",  "fig4_correlation_matrix.png",
        "fig5_coef_plot.png",          "fig6_predicted_probs.png",
        "fig7_boxplots_by_strategy.png","fig8_tension_vs_revenue.png",
        "fig9_tension_over_time.png",  "regression_table.xlsx",
    ]:
        print(f"   {f}")
    print("="*65)
    print("\nRegression Table Preview:")
    print(tbl.to_string())


if __name__ == "__main__":
    main()
