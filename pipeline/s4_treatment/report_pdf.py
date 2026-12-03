"""Build results/s4_treatment/S4_report.pdf: the S4 report plus a clinical-decision-support discussion.

Figures are drawn from the committed result CSVs; numbers in the prose are the ones in REPORT.md.
Needs reportlab and matplotlib:  python -m pipeline.s4_treatment.report_pdf --out results/s4_treatment
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_LEFT  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,  # noqa: E402
                                TableStyle)

# ----------------------------------------------------------------------------------------------- style
FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"   # full DejaVu family ships with matplotlib
pdfmetrics.registerFont(TTFont("DV", str(FONT_DIR / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DV-B", str(FONT_DIR / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DV-I", str(FONT_DIR / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFont(TTFont("DV-BI", str(FONT_DIR / "DejaVuSans-BoldOblique.ttf")))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-BI")

INK, INK2, MUTED, RULE, SURF = "#0b0b0b", "#52514e", "#8a8985", "#d9d8d4", "#f4f3f0"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"          # categorical slots 1-3 (reference palette)

ss = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=ss["Normal"], fontName="DV", fontSize=9.2, leading=13.2, textColor=INK,
                      spaceAfter=5, alignment=TA_LEFT)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=7.8, leading=10.4, textColor=INK2, spaceAfter=3)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=7.8, leading=10, spaceAfter=0)
CELLB = ParagraphStyle("cellb", parent=CELL, fontName="DV-B")
H1 = ParagraphStyle("h1", parent=BODY, fontName="DV-B", fontSize=14, leading=18, spaceBefore=10, spaceAfter=6, keepWithNext=1)
H2 = ParagraphStyle("h2", parent=BODY, fontName="DV-B", fontSize=10.8, leading=14, spaceBefore=8, spaceAfter=4, keepWithNext=1)
TITLE = ParagraphStyle("title", parent=BODY, fontName="DV-B", fontSize=20, leading=25, spaceAfter=8)
SUB = ParagraphStyle("sub", parent=BODY, fontSize=11, leading=15, textColor=INK2, spaceAfter=4)
BUL = ParagraphStyle("bul", parent=BODY, leftIndent=12, bulletIndent=2, spaceAfter=3)
BOX = ParagraphStyle("box", parent=BODY, fontSize=9, leading=13, spaceAfter=3, leftIndent=12, bulletIndent=2)


def P(t, st=BODY):
    return Paragraph(t, st)


def bullets(items, st=BUL):
    return [Paragraph(t, st, bulletText="•") for t in items]


def table(rows, widths, header=True, bold_first_col=False, zebra=True):
    data = []
    for i, r in enumerate(rows):
        st = CELLB if (header and i == 0) else CELL
        data.append([Paragraph(str(c), CELLB if (bold_first_col and j == 0 and i > 0) else st)
                     for j, c in enumerate(r)])
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1 if header else 0)
    sty = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(INK2)),
           ("LINEBELOW", (0, -1), (-1, -1), 0.5, colors.HexColor(RULE)),
           ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
           ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    if zebra:
        for i in range(1, len(rows)):
            if i % 2 == 0:
                sty.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor(SURF)))
    t.setStyle(TableStyle(sty))
    return t


def callout(title, items):
    inner = [P(f"<b>{title}</b>", BODY)] + [Paragraph(t, BOX, bulletText="•") for t in items]
    t = Table([[inner]], colWidths=[17 * cm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(SURF)),
                           ("LINEBEFORE", (0, 0), (0, -1), 2.5, colors.HexColor(S1)),
                           ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                           ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    return t


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("DV", 7.2)
    canvas.setFillColor(colors.HexColor(MUTED))
    canvas.drawString(2 * cm, 1.2 * cm, "S4: treatment effects and confounding reversals (cxsim benchmark v2)")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"{doc.page}")
    canvas.restoreState()


# ----------------------------------------------------------------------------------------------- figures
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 8.5, "axes.titleweight": "bold"})
LABEL = {"aipw_oracle_u": "Oracle (knows U)", "bn_g3": "BN with latent U (bn_g3)", "bn_g1": "BN, true DAG (bn_g1)",
         "aipw_mi": "AIPW + MI (aipw_mi)", "gcomp_mi": "g-computation + MI", "aipw_cc": "AIPW, complete case",
         "aipw_complete": "AIPW, no masking"}


def fig_estimates(out: Path, tmp: Path) -> Path:
    S = pd.read_csv(out / "summary.csv")
    S = S[S.delta.isna() & (S.armset == "primary") & (S.estimand == "ATE")]
    L = pd.read_csv(out / "large_sample.csv")
    methods = ["aipw_mi", "gcomp_mi", "aipw_cc", "bn_g1", "bn_g3", "aipw_oracle_u"]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.2), sharey=True)
    for ax, (arm, es) in zip(axs.flat, [("PARPi", 1.0), ("PARPi", 0.5), ("ICI", 1.0), ("ICI", 0.5)]):
        s4 = S[(S.arm == arm) & (S.es == es)].groupby("method").mean_est.mean()
        s20 = L[(L.arm == arm) & (L.es == es)].groupby("method").mean_est.mean()
        truth = S[(S.arm == arm) & (S.es == es) & (S.method == "bn_g3")].mean_truth.mean()
        naive = s4["naive"]
        y = range(len(methods))
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.axvline(truth, color=INK, lw=1.2, ls=(0, (4, 2)))
        ax.text(truth, -0.85, f" true θ {truth:+.3f}", fontsize=7, color=INK, va="center", ha="left")
        for i, m in enumerate(methods):
            ax.plot([s4[m], s20[m]], [i, i], color=RULE, lw=2, zorder=1, solid_capstyle="round")
        ax.scatter([s4[m] for m in methods], y, s=34, color=S1, marker="o", zorder=3, label="N = 4,000",
                   edgecolor="white", linewidth=1.2)
        ax.scatter([s20[m] for m in methods], y, s=34, color=S2, marker="s", zorder=3, label="N = 20,000",
                   edgecolor="white", linewidth=1.2)
        ax.set_title(f"{arm}, effect scale {es}", loc="left")
        ax.text(-0.128, -0.85, f"naive {naive:+.3f} (off scale)", fontsize=7, color=INK2, va="center")
        ax.set_ylim(-1.2, len(methods) - 0.5)
        ax.set_yticks(list(y))
        ax.set_yticklabels([LABEL[m] for m in methods])
        ax.set_xlim(-0.13, 0.09)
        ax.grid(axis="x", color=RULE, lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    fig.supxlabel("mean ATE estimate over seeds (risk difference); right of 0 = correct sign", fontsize=8,
                  color=INK2)
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper right", ncol=2, frameon=False, bbox_to_anchor=(0.99, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=1.6)
    p = tmp / "fig_estimates.png"
    fig.savefig(p, dpi=220)
    plt.close(fig)
    return p


def fig_error_budget(tmp: Path) -> Path:
    # PARPi es 1.0, mean over 6 cells (REPORT.md §5, §6.3)
    items = [("Naive comparison: total bias", 0.285), ("Left after proxy adjustment (aipw_mi)", 0.116),
             ("Left after BN with latent U (bn_g3)", 0.027), ("Added by masking the genomic panel", 0.004)]
    fig, ax = plt.subplots(figsize=(7.2, 1.9))
    y = list(range(len(items)))[::-1]
    ax.barh(y, [v for _, v in items], color=S1, height=0.55)
    for yi, (lab, v) in zip(y, items):
        ax.text(v + 0.004, yi, f"{v:.3f}", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([lab for lab, _ in items])
    ax.set_xlim(0, 0.33)
    ax.set_xlabel("absolute error in the PARPi ATE (risk difference), true effect +0.019")
    ax.tick_params(length=0)
    ax.grid(axis="x", color=RULE, lw=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    p = tmp / "fig_budget.png"
    fig.savefig(p, dpi=220)
    plt.close(fig)
    return p


def fig_ordering(out: Path, tmp: Path) -> Path:
    C = pd.read_csv(out / "decisions_cells.csv")
    e3 = C[(C.endpoint == "E3") & (C.arm == "PARPi")]
    t = e3.groupby(["method", "mode"]).S.mean().unstack()
    orc = e3.groupby("mode").S_oracle.mean().mean()
    methods = ["aipw_mi", "aipw_cc", "bn_g1", "bn_g3"]
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    for i, m in enumerate(methods):
        ax.plot([t.loc[m].min(), t.loc[m].max()], [i, i], color=RULE, lw=2, zorder=1)
    for (mode, col, mk), dy in zip((("MCAR", S1, "o"), ("MAR", S2, "s"), ("MNAR", S3, "D")), (0.2, 0, -0.2)):
        ax.scatter([t.loc[m, mode] for m in methods], [i + dy for i in range(len(methods))], s=30, color=col,
                   marker=mk, zorder=3, label=mode, edgecolor="white", linewidth=1.0)
    ax.axvline(orc, color=INK, lw=1.2, ls=(0, (4, 2)))
    ax.text(orc, -0.75, f" oracle {orc:.2f}", fontsize=7, color=INK, va="center")
    ax.set_ylim(-1.0, len(methods) - 0.5)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels([LABEL[m] if m != "aipw_cc" else "AIPW, tested patients only" for m in methods])
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("share of seeds ranking HRD ≥ 42 above HRD < 42 for PARPi benefit (both effect scales)")
    ax.tick_params(length=0)
    ax.grid(axis="x", color=RULE, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, frameon=False, title="masking mode",
              title_fontsize=7)
    fig.tight_layout()
    p = tmp / "fig_ordering.png"
    fig.savefig(p, dpi=220)
    plt.close(fig)
    return p


def img(p: Path, w_cm: float):
    from PIL import Image as PI
    with PI.open(p) as im:
        w, h = im.size
    return Image(str(p), width=w_cm * cm, height=w_cm * cm * h / w)


# ----------------------------------------------------------------------------------------------- content
def story(out: Path, tmp: Path):
    s = []
    s += [P("Study S4: treatment effects and confounding reversals on cxsim benchmark v2", TITLE),
          P("Full results, and what they mean for a clinical decision support system "
            "(cervical cancer as modelled; transfer to ovarian cancer)", SUB),
          P("1 December 2026 · Pre-registration <font name='DV' size='7.5'>prereg/s4_treatment_targets.md</font>, "
            "frozen at commit b28140a (SHA-256 08cfd001…6cd9fc) · Results on branch "
            "claude/s4-treatment-run-b83160, PR Fatima-Shaza/cxsim#3 (open, not merged)", SMALL),
          Spacer(1, 8)]

    s.append(callout("Summary", [
        "<b>Question.</b> Does target-trial emulation plus explicit hidden-confounder edges (a Bayesian network with a "
        "latent node) remove <i>confounding reversals</i>, i.e. estimates of the benefit of adding PARPi or an immune "
        "checkpoint inhibitor (ICI) to chemoradiation (CCRT) whose sign is opposite to the truth?",
        "<b>Claim verdict: MIXED.</b> The pre-registered primary method (<b>bn_g3</b>, a BN with a latent access "
        "factor U) is the only method whose average estimate turns positive. For ICI it is mixed at both effect "
        "sizes (5 of 6 cells supported at full effect). For PARPi it could not be tested at N = 4,000: the effect "
        "(+0.02) is smaller than the sampling noise, so even an oracle that knows U fails the testability gate.",
        "<b>At N = 20,000</b> bn_g3 gets the ICI sign right in 95% of seeds, but keeps a small, bias-driven reversal "
        "for PARPi. Every method that only adjusts for observed proxies (AIPW, g-computation, BN without the latent "
        "node) stays reversed on average at both sample sizes.",
        "<b>Missing data is a second-order problem.</b> Masking the genomic and PD-L1 tests adds less than 0.01 of "
        "error in all 48 cells; the hidden confounder adds about 0.10. The MNAR tipping-point analysis does not tip. "
        "One real cost: multiple imputation blurs <i>who benefits</i> (correct HRD ranking 60–76% of seeds vs about "
        "93% for the BNs).",
        "<b>For decision support:</b> the results support a system that <i>ranks and stratifies</i> expected benefit "
        "by biomarker and says plainly when an effect is too small to call, not one that reports absolute "
        "observational treatment effects as if they were trial results. The PARPi-by-HRD structure transfers "
        "naturally to ovarian cancer; the numbers do not, and would need an ovarian re-run (Section 10).",
    ]))
    s.append(PageBreak())

    # 1 ---------------------------------------------------------------------------------------------------------
    s.append(P("1. Question and estimands", H1))
    s.append(P("The programme's primary clinical endpoint is 3-month complete response (CR) after CCRT. S4 is the key "
               "secondary endpoint: the effect on that response of adding PARPi or an ICI to CCRT. In the cxsim v2 "
               "simulator, sicker patients and patients with poorer access are steered towards add-ons, so the naive "
               "comparison is reversed by construction: add-on patients do worse, although the add-ons help."))
    s.append(table([
        ["", "PARPi es 1.0", "PARPi es 0.5", "ICI es 1.0", "ICI es 0.5"],
        ["eligible patients (diagnosed ≥ 2018 / ≥ 2021)", "2,148", "2,141", "1,117", "1,112"],
        ["treated with the add-on", "253", "256", "89", "91"],
        ["true ATE θ (risk difference)", "+0.019", "+0.013", "+0.064", "+0.045"],
        ["true CATE, modifier positive (HRD ≥ 42 / CPS ≥ 1)", "+0.109", "+0.075", "+0.072", "+0.051"],
        ["true CATE, modifier negative", "0.000", "0.000", "+0.014", "+0.010"],
        ["naive difference in means", "−0.265", "−0.086", "−0.273", "−0.049"],
    ], [6.4, 2.6, 2.6, 2.6, 2.6]))
    s.append(P("Truths and naive contrasts at N = 4,000 (prereg §3.1). es = effect_scale of the simulator.", SMALL))
    s.append(P("Estimands, all scored against the simulator's potential outcomes: the ATE θ over era-eligible patients "
               "(primary), the ATT, the CATE in the true modifier strata (HRD ≥ 42 for PARPi, CPS ≥ 1 for ICI), and an "
               "overlap-trimmed ATE (0.1 ≤ ê ≤ 0.9)."))

    # 2 ---------------------------------------------------------------------------------------------------------
    s.append(P("2. Identification: why the claim cannot hold by guarantee", H1))
    s += bullets([
        "In every missingness mode the v2 causal graph has both Treatment → Response and Treatment ↔ Response through "
        "the latent access factor U. This <b>bow arc</b> makes P(Response | do(Treatment)) non-identifiable from "
        "observed data (Tian &amp; Pearl 2002; Shpitser &amp; Pearl 2006).",
        "No adjustment set, BN on observed nodes or nonparametric method can guarantee the correct sign. Estimators "
        "can only shrink the bias: by <b>proxy adjustment</b> (U has observed children: haemoglobin, tumour size, FIGO "
        "stage, the delivery nodes, and under MNAR the test indicators), or by <b>parametric latent modelling</b> "
        "(bn_g3's 3-state latent U, identified only through its parametric form).",
        "<b>Proximal inference</b> needs a treatment-side proxy Z and an outcome-side proxy W. W = haemoglobin works "
        "in every mode; a valid Z (PDL1_Ordered) exists only under MNAR, and it is binary while U is continuous, so "
        "the proximal estimator rests on a linear bridge and is exploratory.",
    ])
    s.append(P("S4 therefore measures whether the pipeline gets the sign right <i>in practice</i>, and at what cost."))

    # 3 ---------------------------------------------------------------------------------------------------------
    s.append(P("3. Design", H1))
    s.append(P("<b>Data.</b> Primary grid: N = 4,000; MCAR / MAR / MNAR × missing rate 0.3 / 0.5 × effect scale 1.0 / 0.5 "
               "× 30 seeds = 360 runs. Large-sample arm: N = 20,000, MAR and MNAR at rate 0.3, both effect scales, "
               "10 seeds = 40 runs. Outcome-missingness arm: the 180 es 1.0 runs with 10% of responses hidden (MAR and "
               "MNAR). All 640 runs passed the benchmark version and config-hash checks."))
    s.append(P("<b>Target trial.</b> Eligibility in the add-on's era (≥ 2018 PARPi, ≥ 2021 ICI); time zero = day 1 of "
               "CCRT; 3-level treatment; baseline covariates only (post-baseline delivery nodes never adjusted for)."))
    s.append(table([
        ["id", "method", "role"],
        ["naive", "difference in arm means", "shows the reversal"],
        ["bn_g3", "BN on the true graph with a latent 3-state U node; do-query by truncated factorisation",
         "primary contender"],
        ["bn_g1", "BN on the true directed graph, no latent node", "secondary"],
        ["aipw_mi / gcomp_mi", "cross-fitted AIPW / g-computation with multiple imputation (m = 20)", "secondary"],
        ["aipw_mind, aipw_cc, aipw_mi_delta", "missing-indicator, complete-case, delta-adjusted MI (tipping point)",
         "missing-data variants"],
        ["pci_mnar", "proximal 2SLS, Z = PDL1_Ordered, W = haemoglobin", "exploratory, MNAR only"],
        ["aipw_oracle_u", "AIPW given the true U and no masking", "ceiling and testability gate"],
        ["aipw_complete, bn_g1_complete", "same estimators on unmasked data", "cost of missingness"],
    ], [3.8, 9.4, 3.8]))
    s.append(Spacer(1, 4))
    s.append(P("<b>Decision rule (E1, per cell of 30 seeds).</b> A cell is <i>not testable</i> if the naive contrast is "
               "not significantly reversed, if the oracle does not itself pass (one-sided Wilcoxon of its estimates > 0, "
               "p ≥ 0.05), or if fewer than 24 seeds are valid. Otherwise: <i>supported</i> if mean > 0, Holm-corrected "
               "one-sided Wilcoxon p &lt; 0.05 and the share of seeds with the right sign S ≥ S<sub>oracle</sub> − 0.10; "
               "<i>partially supported</i> if mean > 0 but not both other conditions; <i>not supported</i> if mean ≤ 0. "
               "A family (method × add-on × effect scale, 6 cells) is not testable if ≥ 4 cells are, supported or not "
               "supported if all testable cells are, otherwise mixed. The claim verdict is the weakest testable "
               "primary family."))

    # 4 ---------------------------------------------------------------------------------------------------------
    s.append(PageBreak())
    s.append(P("4. Results", H1))
    s.append(P("4.1 Verdicts", H2))
    s.append(table([
        ["primary family (bn_g3)", "verdict", "cells: MCAR .3, MCAR .5, MAR .3, MAR .5, MNAR .3, MNAR .5"],
        ["PARPi, es 1.0", "<b>not testable</b>", "NT, not supp., NT, not supp., NT, NT"],
        ["PARPi, es 0.5", "<b>not testable</b>", "NT, NT, not supp., not supp., NT, NT"],
        ["ICI, es 1.0", "<b>mixed</b>", "supp., supp., supp., partial, supp., supp."],
        ["ICI, es 0.5", "<b>mixed</b>", "not supp., not supp., partial, not supp., partial, partial"],
        ["<b>Claim</b>", "<b>MIXED</b>", "weakest testable primary family (PARPi families skipped)"],
    ], [4.0, 2.6, 10.4]))
    s.append(Spacer(1, 4))
    s.append(table([
        ["secondary family", "PARPi 1.0", "PARPi 0.5", "ICI 1.0", "ICI 0.5"],
        ["bn_g1", "not testable", "not testable", "not supported", "mixed"],
        ["aipw_mi, gcomp_mi, aipw_mind", "not testable", "not testable", "not supported", "not supported"],
        ["aipw_cc", "not testable", "not testable", "not supported", "mixed"],
        ["aipw_complete, bn_g1_complete", "not testable", "not testable", "not supported", "not supported"],
        ["outcome-missingness variants (MAR and MNAR)", "not testable", "–", "not supported", "–"],
        ["E3 heterogeneity: bn_g3, bn_g1", "<b>supported</b>", "<b>supported</b>", "mixed", "mixed"],
        ["E3 heterogeneity: aipw_mi", "mixed", "mixed", "mixed", "mixed"],
        ["E3 heterogeneity: aipw_cc (tested only)", "supported", "mixed", "mixed", "mixed"],
    ], [6.2, 2.7, 2.7, 2.7, 2.7]))
    s.append(P("The PARPi gate depends only on the naive and oracle estimators, so every PARPi family shares it.", SMALL))

    s.append(KeepTogether([P("4.2 Where each method lands", H2), img(fig_estimates(out, tmp), 17),
                           P("Figure 1. Mean ATE estimate over seeds (6 cells at N = 4,000; MAR and MNAR at N = 20,000). "
                             "Dashed line: true θ. Only bn_g3 and the oracle sit right of zero; for ICI bn_g3 moves "
                             "towards the truth as N grows, for PARPi it stays just below zero.", SMALL)]))

    s.append(P("4.3 Why PARPi is not testable", H2))
    s.append(P("The oracle is unbiased on average (mean bias −0.005 to −0.006) but noisy: once U is in the propensity "
               "model, about 23% of PARPi-eligible patients have a propensity below 0.01, so clipped weights make each "
               "seed's estimate swing by about ±0.05 around a truth of +0.02. It gets the sign right in only 57–63% of "
               "seeds (one-sided p = 0.04–0.13), failing the gate in 8 of 12 PARPi cells. The gate did what the "
               "pre-registration designed it to do: it refuses to score a method against noise."))

    s.append(P("4.4 Estimation quality (E2, ATE, mean of 6 cells)", H2))
    s.append(table([
        ["method", "PARPi 1.0 bias / RMSE", "PARPi 0.5 bias / RMSE", "ICI 1.0 bias / RMSE", "ICI 0.5 bias / RMSE",
         "bias removed vs naive (PARPi 1.0, ICI 1.0)"],
        ["naive", "−.285 / .287", "−.090 / .096", "−.337 / .340", "−.094 / .103", "–"],
        ["bn_g3", "<b>−.027 / .056</b>", "−.042 / .061", "<b>−.034 / .056</b>", "−.044 / .064", "<b>91%, 90%</b>"],
        ["bn_g1", "−.079 / .086", "−.051 / .060", "−.073 / .082", "−.048 / .063", "72%, 78%"],
        ["aipw_mi", "−.116 / .129", "−.052 / .068", "−.104 / .124", "−.052 / .096", "59%, 69%"],
        ["gcomp_mi", "−.095 / .100", "−.051 / .059", "−.094 / .101", "−.050 / .065", "67%, 72%"],
        ["aipw_cc", "−.114 / .135", "−.053 / .078", "−.101 / .172", "−.047 / .141", "60%, 70%"],
        ["aipw_oracle_u", "−.006 / .049", "−.005 / .044", "−.004 / .061", "−.009 / .097", "98%, 98%"],
    ], [2.6, 2.8, 2.8, 2.8, 2.8, 3.2], bold_first_col=True))
    s += bullets([
        "bn_g3 has the lowest RMSE of every non-oracle method in every arm. It has no confidence interval (about "
        "24 minutes per fit under load made a bootstrap infeasible), so its coverage is not evaluated.",
        "The proxy-adjusted estimators share a residual bias of about −0.10 at full effect. Their confidence intervals "
        "cover θ only 13–63% of the time for PARPi: honest about noise, blind to the confounding.",
        "No method, the oracle included, gets the sign right in ≥ 95% of seeds in any cell (the execution plan's draft "
        "rule; best: oracle 0.90, bn_g3 0.83).",
    ])

    s.append(P("4.5 Large sample (N = 20,000; descriptive, no verdict)", H2))
    s.append(table([
        ["method", "PARPi 1.0 (θ +.019)", "PARPi 0.5 (θ +.013)", "ICI 1.0 (θ +.063)", "ICI 0.5 (θ +.045)"],
        ["oracle", "+.022 (1.00)", "+.018 (0.95)", "+.071 (1.00)", "+.049 (1.00)"],
        ["bn_g3", "−.004 (0.40)", "−.010 (0.30)", "<b>+.042 (0.95)</b>", "<b>+.034 (0.95)</b>"],
        ["bn_g1", "−.055 (0.00)", "−.027 (0.00)", "−.003 (0.45)", "+.014 (0.75)"],
        ["aipw_mi", "−.086 (0.00)", "−.034 (0.00)", "−.036 (0.10)", "−.001 (0.45)"],
        ["gcomp_mi", "−.073 (0.00)", "−.035 (0.00)", "−.024 (0.15)", "−.003 (0.50)"],
        ["pci_mnar (MNAR)", "+.016 (0.90)", "+.017 (0.70)", "+.081 (1.00)", "+.056 (0.90)"],
    ], [3.4, 3.4, 3.4, 3.4, 3.4], bold_first_col=True))
    s.append(P("Mean estimate (share of seeds > 0). With 5× the data the oracle resolves PARPi, which makes the PARPi "
               "result informative: bn_g3 removes about 95% of the naive bias but leaves a residual of about −0.02, the "
               "size of the effect itself. By the pre-registered rule this is a <b>persistent, bias-driven reversal</b> "
               "for PARPi, while bn_g3's ICI failures at N = 4,000 were <b>noise-limited</b>. Proxy-only methods are "
               "persistently reversed in 39 of 40 cells. Proximal 2SLS gets the sign right on average in all four MNAR "
               "cells, but stays exploratory.", SMALL))

    # 5 ---------------------------------------------------------------------------------------------------------
    s.append(PageBreak())
    s.append(P("5. Missing data", H1))
    s.append(P("5.1 What is missing, and why it matters", H2))
    s.append(P("Not every patient is tested. Without a genomic panel all eight genomic columns, including HRD score "
               "and BRCA, are blank; without a PD-L1 test the CPS is blank. Response and every baseline variable are "
               "always recorded (outcome missingness is added deliberately in 5.6). The masking is generated three "
               "ways: <b>MCAR</b> (testing at random), <b>MAR</b> (testing depends on recorded age, year and stage) and "
               "<b>MNAR</b> (testing also depends on the hidden access factor and, for the panel, on the patient's true "
               "BRCA status: carriers are tested more often)."))
    s.append(P("Two facts organise the analysis:"))
    s += bullets([
        "<b>The treatment decision can only depend on what the clinician saw.</b> An untested patient's true HRD cannot "
        "have influenced whether they got PARPi, so the propensity model only needs \"tested? and if so, what "
        "result?\". This is valid even under MNAR.",
        "<b>The outcome depends on the true values, seen or not.</b> An untested patient's real HRD still affects "
        "response, so the outcome model and the \"who benefits\" analysis need a guess at the unseen values. That is "
        "where missing-data assumptions enter.",
    ])
    s.append(P("Multiple imputation fills each blank 20 times from models fitted to tested patients (using baseline "
               "data, treatment, response and the testing indicators) and pools the answers with Rubin's rules: valid "
               "under MCAR and MAR. The BNs treat a blank as an unobserved node and average over its values with EM."))

    s.append(KeepTogether([P("5.2 Finding 1: missingness costs little here; confounding costs a lot", H2), img(fig_error_budget(tmp), 17),
                           P("Figure 2. Error budget for the PARPi ATE at full effect (means over 6 cells). The "
                             "hidden access factor, not the missing tests, is the first-order problem.", SMALL)]))
    s.append(table([
        ["paired extra absolute error from masking", "PARPi MCAR / MAR / MNAR", "ICI MCAR / MAR / MNAR"],
        ["aipw_mi − aipw_complete", "+0.002 / +0.004 / +0.002", "+0.000 / −0.001 / −0.000"],
        ["bn_g1 − bn_g1_complete", "+0.004 / +0.004 / +0.002", "+0.002 / +0.001 / −0.001"],
    ], [6.6, 5.2, 5.2]))
    s.append(P("Below 0.01 in all 48 cells (largest +0.0075); at N = 20,000 the gaps are ≤ 0.004. The fraction of "
               "missing information for the ATE is only 1–2%.", SMALL))

    s.append(P("5.3 Finding 2: the missing-data method barely moves the average effect", H2))
    s.append(P("At full effect the ATE biases of multiple imputation, missing-indicator, complete-case and no-masking "
               "AIPW are within 0.01 of each other. Under MNAR, complete-case analysis has the <i>smallest</i> bias of "
               "the AIPW variants but the largest RMSE; its worst cell is ICI under MCAR (RMSE 0.239), where only ~25% "
               "of ICI-era patients have a PD-L1 result."))

    s.append(KeepTogether([P("5.4 Finding 3: imputation blurs who benefits", H2), img(fig_ordering(out, tmp), 17),
                           P("Figure 3. How often each method ranks the HRD ≥ 42 stratum above HRD &lt; 42 for PARPi "
                             "benefit (true CATE +0.109 vs 0; mean over both effect scales). The BNs are near the "
                             "oracle line in every mode; multiple imputation is not.", SMALL)]))
    s.append(P("For PARPi at full effect, the CATE in HRD ≥ 42 (truth +0.109) is estimated at +0.077 by bn_g3, +0.039 "
               "by bn_g1, +0.011 by no-masking AIPW and −0.065 by aipw_mi. The likely reason is standard: the imputation "
               "models include treatment and response but not their interaction with HRD, so imputed HRD values carry "
               "no information about who benefited (an <i>uncongenial</i> imputation model). The BNs avoid this because "
               "effect modification is part of the network they impute from. This was not anticipated in the "
               "pre-registration; it is reported, not corrected."))

    s.append(P("5.5 Finding 4: the MNAR tipping point does not tip", H2))
    s.append(P("Under MNAR, untested patients carry BRCA mutations less often than MAR imputation assumes (3.3% vs "
               "8.8%). As a shift on the imputation logit, the true departure δ<sub>true</sub> averages −1.06 (range −2.00 "
               "to −0.42) and lies inside the pre-registered grid δ ∈ [−2, 0] in 119 of 120 MNAR runs; under MCAR and "
               "MAR it is ≈ 0. Shifting the imputations across the whole grid moves the mean PARPi ATE by &lt; 0.001 and "
               "the CATE difference by &lt; 0.003. Apparent tipping points occur at the same rate under MCAR (where there "
               "is nothing to tip) as under MNAR, so they are Monte-Carlo noise. The BN's unidentified self-masking "
               "parameter (flagged in S1b) does not distort the PARPi strata either: bn_g1 ranks them correctly in 93% "
               "of seeds in every mode."))

    s.append(P("5.6 Finding 5: losing 10% of outcomes adds little", H2))
    s.append(P("Responses were hidden in exactly 10% of patients, more often after delayed radiotherapy, with anaemia, "
               "advanced stage or age ≥ 65 (MAR), and in the stress test also in non-responders (MNAR: 20% of "
               "non-responders vs 7% of responders lost). Inverse-probability weighting, imputing the outcome and BN EM "
               "all land within 0.005 of the no-missing-outcome reference, under MAR and under the MNAR stress test. "
               "The MNAR-outcome arm fails E1 as expected, but because of the confounding, not the outcome loss."))

    s.append(P("5.7 Pre-registered priors", H2))
    s.append(table([
        ["prior (prereg §8)", "outcome"],
        ["bn_g3 claim: supported 20%, mixed 40%, not supported 35%, not testable 5%", "<b>mixed</b>"],
        ["PARPi es 0.5 is the most likely failing family", "not testable (as is PARPi es 1.0)"],
        ["proxy methods, ICI: not supported 40%", "not supported (bn_g1 ICI es 0.5: mixed)"],
        ["aipw_mi ≈ aipw_complete under MCAR/MAR, difference &lt; 0.01 (70%)", "<b>held</b> in all cells and modes"],
        ["MNAR degrades bn_g1's PARPi CATE ordering more than aipw_mi's (60%)", "<b>did not hold</b>: bn_g1 does not "
         "degrade; aipw_mi is worse in every mode"],
        ["aipw_cc is the worst missing-data variant under MNAR (70%)", "partly: worst RMSE, smallest bias"],
        ["N = 20k: bn_g1 or aipw_mi shows a persistent ICI reversal (55%)", "<b>held</b>: both, at ICI es 1.0"],
    ], [10.2, 6.8]))

    # 6-7 -------------------------------------------------------------------------------------------------------
    s.append(P("6. Exploratory: proximal 2SLS", H1))
    s.append(P("At full effect the linear bridge removes nearly all bias (|bias| ≤ 0.015) but with about twice bn_g3's "
               "spread. At half effect the first stage is weak (a binary proxy of a continuous U) and estimates blow up "
               "in a few seeds (SD up to 3.3). Coverage is 1.0 everywhere because the bootstrap intervals are very "
               "wide. A proof of concept, not a usable estimator."))
    s.append(P("7. Diagnostics", H1))
    s += bullets([
        "Within the eligible era the panel is masked for 33–40% and PD-L1 for 35–75% of patients (MCAR highest). "
        "Under MAR and MNAR testing rises with diagnosis year.",
        "Observed-data propensity below 0.01: 3% of PARPi-eligible and 10% of ICI-eligible patients; none above 0.99. "
        "Weighting reduces the largest standardised mean difference from 0.49–0.65 to 0.20–0.35.",
        "bn_g1 EM converged in all 720 fits. bn_g3 reached the engine's 200-iteration cap in 16% of fits; those fits "
        "are not less accurate and are kept.",
        "0 failures in 1,260 primary and 118 large-sample tasks; every method produced an estimate on every run.",
    ])

    # 8 ---------------------------------------------------------------------------------------------------------
    s.append(PageBreak())
    s.append(P("8. What S4 means for a clinical decision support system", H1))
    s.append(P("A decision support system (CDSS) for this setting would answer, at the start of CCRT: <i>for this "
               "patient, how much is adding PARPi or an ICI expected to change the chance of a complete response at "
               "3 months, and how sure are we?</i> It would be trained on observational records like the ones cxsim "
               "simulates. S4 is a controlled test of exactly that situation, where the truth is known. Its results "
               "translate into design requirements."))
    s.append(P("8.1 What the results support", H2))
    s.append(table([
        ["CDSS function", "S4 evidence", "readiness"],
        ["Refuse to show naive or proxy-adjusted treatment associations as \"effects\"",
         "Naive contrasts are reversed in every cell; AIPW, g-computation and the BN without a latent node stay "
         "reversed on average even at N = 20,000 (39 of 40 proxy cells).", "<b>Strong</b>: a hard design rule"],
        ["Rank expected benefit by biomarker stratum (HRD ≥ 42 vs &lt; 42 for PARPi)",
         "bn_g3 and bn_g1 rank the HRD strata correctly in 92–94% of seeds in every masking mode, close to the "
         "oracle; E3 supported at both effect sizes.", "<b>Strongest use case</b>"],
        ["Estimate the direction of a moderate average benefit (ICI, θ ≈ +0.05 to +0.06)",
         "bn_g3 positive on average in every ICI cell, supported in 5 of 6 at full effect; 95% correct sign at "
         "N = 20,000. Still underestimates θ by about half at N = 4,000.", "Promising; needs uncertainty"],
        ["Call the direction of a small benefit (PARPi, θ ≈ +0.02)",
         "Not resolvable at N = 4,000 even by the oracle; bn_g3 keeps a residual bias of θ's size at N = 20,000.",
         "<b>Not supported</b>: show \"insufficient evidence\""],
        ["Advise patients whose biomarker test was not done",
         "Masking adds &lt; 0.01 error; BN posteriors over untested biomarkers keep the stratum ranking intact, "
         "even under MNAR self-masking.", "Supported, with the BN engine"],
        ["Use multiple imputation to fill untested biomarkers for stratified advice",
         "Imputation without treatment × biomarker interactions blurs the strata (60–76% correct ranking).",
         "<b>Avoid</b> unless the imputation model is congenial"],
        ["Tolerate patients lost before the 3-month assessment",
         "10% outcome loss (MAR or MNAR) adds &lt; 0.005 bias with weighting, outcome imputation or BN EM.",
         "Supported"],
    ], [4.6, 8.6, 3.8]))

    s.append(P("8.2 Design principles that follow", H2))
    s += bullets([
        "<b>Model the unmeasured confounder explicitly.</b> The only engine that crossed zero was the BN with a latent "
        "access node. A CDSS built on standard adjustment would have recommended <i>against</i> add-ons that help.",
        "<b>Lead with ranking, not absolute numbers.</b> Present \"benefit is concentrated in HRD-high patients\" with "
        "confidence; present absolute risk differences as uncertain and probably too small (bn_g3 recovered about "
        "half of the true ICI effect at N = 4,000).",
        "<b>Make \"no call\" a first-class output.</b> When the effect is within noise (PARPi here), the system should "
        "say so rather than show a sign. The S4 testability gate is a template: if a U-aware oracle could not call "
        "it in simulation, the CDSS should not call it in the clinic.",
        "<b>Report uncertainty the system actually has.</b> bn_g3 has no confidence intervals yet; proxy-adjusted "
        "intervals look reasonable but miss the truth. A deployable engine needs bootstrap or Bayesian intervals "
        "for the latent-variable model, plus a sensitivity analysis over the number of latent states.",
        "<b>Recommend testing where it changes the decision.</b> The biomarker matters more for <i>who</i> benefits "
        "than for the average; a CDSS can flag untested patients whose recommendation would change with an HRD or "
        "PD-L1 result.",
        "<b>Decision support, not decision making.</b> Outputs are inputs to a multidisciplinary discussion, never "
        "an automatic prescription.",
    ])

    s.append(P("8.3 What S4 does not show", H2))
    s += bullets([
        "That any method recovers the true effect size: even bn_g3's best cells underestimate θ.",
        "That bn_g3's latent-variable assumption holds in real data: it works here partly because a 3-state U is "
        "close enough to the simulator's U. Real cohorts need sensitivity analyses and external validation.",
        "Anything about real patients: cxsim is a simulator. S4 shows which methods fail even when the truth is "
        "simple, which is necessary, not sufficient, evidence for real-data use.",
    ])

    # 9 ---------------------------------------------------------------------------------------------------------
    s.append(P("9. A proposed CDSS workflow (cervical cancer, as modelled)", H1))
    s.append(table([
        ["step", "what the system does", "grounded in"],
        ["1. Eligibility", "Check the add-on's era/approval and CCRT intent; exclude structurally ineligible "
                           "patients rather than extrapolating.", "Target-trial emulation (§3)"],
        ["2. Patient state", "Read baseline covariates and available test results; represent untested biomarkers "
                             "as unobserved, not as \"negative\".", "Missing-data facts (§5.1)"],
        ["3. Inference", "BN with an explicit latent access/frailty node; do-query for each add-on vs CCRT.",
         "bn_g3 results (§4)"],
        ["4. Output", "Biomarker-stratum ranking with confidence; absolute risk difference with an interval; "
                      "\"insufficient evidence\" when a U-aware check cannot resolve the sign.", "E1, E3, E1b (§4)"],
        ["5. Testing advice", "Flag untested patients whose stratum would change the recommendation.",
         "Finding 3 (§5.4)"],
        ["6. Governance", "Prospective validation against trial evidence; recalibration; sensitivity to the "
                          "number of latent states; audit of recommendations vs outcomes.", "Limitations (§11)"],
    ], [2.8, 9.6, 4.6]))

    # 10 --------------------------------------------------------------------------------------------------------
    s.append(PageBreak())
    s.append(P("10. Transfer to ovarian cancer", H1))
    s.append(P("cxsim simulates locally advanced cervical cancer treated with CCRT. A decision support system for "
               "ovarian cancer would face the same statistical problems (confounding by frailty and access, incomplete "
               "biomarker testing, patients lost to follow-up), and its central biomarker question, PARPi benefit by "
               "HRD and BRCA status, is native to ovarian cancer. The <i>method lessons</i> transfer; the "
               "<i>numbers</i> do not."))
    s.append(table([
        ["aspect", "cervical (cxsim v2)", "ovarian cancer", "what transfers"],
        ["Standard treatment and time zero", "CCRT; add-on starts with chemoradiation",
         "Cytoreductive surgery + platinum–taxane chemotherapy; PARPi usually as first-line maintenance after "
         "response", "The target-trial logic; time zero must move to the start of maintenance"],
        ["PARPi biomarker", "HRD ≥ 42 defines the benefit stratum; BRCA ~6% of untested",
         "HRD (a genomic-instability score threshold of 42 is in clinical use) and BRCA1/2 are the core PARPi "
         "biomarkers; BRCA mutation prevalence is much higher", "Stratified-benefit ranking (§8.1) transfers directly; "
         "the BN's HRD/BRCA structure is reusable"],
        ["Biomarker missingness", "33–40% of eligible patients without a panel; MNAR self-masking",
         "Testing is guideline-recommended for all patients with high-grade disease, so missingness is likely lower "
         "but era- and access-dependent", "Propensity coding and BN handling transfer; the tipping-point result "
         "may not (higher BRCA prevalence means δ matters more)"],
        ["ICI", "PD-L1 CPS ≥ 1 modifies benefit", "Immunotherapy benefit in ovarian cancer is modest and lacks an "
         "established predictive biomarker", "Little: the ICI results should not be carried over"],
        ["Outcome", "3-month complete response (binary)", "Progression-free and overall survival (time-to-event, "
         "censored)", "The outcome-loss findings must be redone with censoring"],
        ["Confounding", "Access/frailty U steers sicker patients to add-ons",
         "Similar mechanisms plausible (performance status, residual disease, access to testing and maintenance)",
         "The core lesson: proxy adjustment alone may reverse the sign"],
    ], [3.0, 3.6, 5.4, 5.0]))
    s.append(P("10.1 What would be needed before an ovarian CDSS", H2))
    s += bullets([
        "An ovarian version of the simulator (surgery and residual disease, maintenance timing, BRCA/HRD prevalence "
        "and testing patterns, survival outcomes), with its own pre-registered S4-style study.",
        "A time-to-event extension of the estimators and the BN do-query (restricted mean survival time or survival "
        "at a landmark), and of the outcome-missingness arm (censoring).",
        "A re-run of the MNAR tipping-point analysis at ovarian BRCA prevalence, where the imputation assumption is "
        "expected to matter more.",
        "Benchmarking against randomised evidence for PARPi maintenance by biomarker group: the system's stratum "
        "ranking should reproduce the trial pattern before any patient-level use.",
    ])

    # 11 --------------------------------------------------------------------------------------------------------
    s.append(P("11. Limitations and honest notes", H1))
    s += bullets([
        "The claim verdict rests on ICI only; at N = 20,000 PARPi would not have rescued it (a small persistent "
        "reversal remains).",
        "\"Eliminates\" is too strong even where bn_g3 succeeds: its ICI estimates are about half of θ at N = 4,000.",
        "bn_g3's success depends on a parametric latent-variable assumption that cannot be guaranteed (§2), and it "
        "has no confidence intervals.",
        "The imputation model is uncongenial with the CATE analysis; adding interactions would probably fix aipw_mi's "
        "heterogeneity result, but this was not pre-registered.",
        "The tipping-point result is reassuring partly because BRCA is rare among untested patients here (~6%).",
        "Positivity is poor: about 23% of PARPi-eligible patients have a U-aware propensity below 0.01.",
    ])

    # Appendix ---------------------------------------------------------------------------------------------------
    s.append(P("Appendix A. Deviations from the pre-registration", H1))
    s += bullets([
        "The large-sample arm was dropped and then reinstated on the user's instruction; net effect: it ran as "
        "pre-registered. bn_g3's probe fit at N = 20,000 took 2.07 h (&lt; 3 h), so it was kept.",
        "gcomp_mi SE: 100 bootstrap resamples within each of the 20 imputations, pooled by Rubin's rules.",
        "Propensity model codes masked columns as (test indicator, indicator × observed value); the outcome model uses "
        "imputed or true values.",
        "The outcome model uses the same L2 penalty (C = 1.0) as the propensity model.",
        "gcomp_mi's trimmed estimand uses aipw_mi's propensity in the same imputation.",
        "The tipping point was computed in all 360 runs (MNAR is the pre-registered analysis).",
        "δ<sub>true</sub> is defined on the marginal over untested rows rather than row by row.",
        "bn_g1 in the outcome-missingness arm has no bootstrap CI.",
        "Outcome-missingness gates reuse the primary-arm naive and oracle series of the same runs.",
        "Holm is applied over the testable cells of a family.",
        "aipw_cc codes the other add-on's marker with the missing-indicator coding.",
        "MICE fits each conditional model on a bootstrap resample of observed rows (proper imputation).",
        "16% of bn_g3 fits hit the S1b engine's 200-iteration cap (engine unchanged; estimates kept).",
        "A third large-sample label is used for cells the §6.7 rule does not classify; report helpers (digest, this "
        "PDF builder) were added after the grid.",
    ], st=ParagraphStyle("bs", parent=BUL, fontSize=8.4, leading=11.4))
    s.append(P("Appendix B. Reproducibility", H1))
    s.append(P("Code: pipeline/s4_treatment/ (tests: 5/5 pass). Outputs: results/s4_treatment/ (runs.csv, summary.csv, "
               "decisions_cells.csv, decisions_families.csv, headline.json, diagnostics.csv, tipping_point.csv, "
               "cost_of_missingness.csv, large_sample.csv, REPORT.md). Rebuild the analysis with "
               "<font name='DV' size='8'>python -m pipeline.s4_treatment.analyze --out results/s4_treatment</font> and "
               "this PDF with <font name='DV' size='8'>python -m pipeline.s4_treatment.report_pdf</font>.", SMALL))
    return s


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/s4_treatment")
    out = Path(ap.parse_args(argv).out)
    pdf = out / "S4_report.pdf"
    with tempfile.TemporaryDirectory() as td:
        doc = SimpleDocTemplate(str(pdf), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                                bottomMargin=1.8 * cm, title="S4: treatment effects and confounding reversals",
                                author="cxsim S4 pipeline", subject="S4 results and clinical decision support")
        doc.build(story(out, Path(td)), onFirstPage=footer, onLaterPages=footer)
    print(pdf)


if __name__ == "__main__":
    main()
