#!/usr/bin/env python3
"""Outcome rate by built length, for each position RFdiffusion built into.

Two panels, framed by the three positions at which RFdiffusion built residues
(N-terminal, inter-seed, C-terminal), which is how the library was constructed:

  left    % of designs passing the AF2-IG filter (ipAE < 10 and contacts >= 26)
  right   % active (ER > 2)

Equal-n quintiles, so every point rests on a comparable number of designs
(251-302 for the inter-seed connector). Fixed-width bins are avoided: at
5-residue width the inter-seed counts run from n = 29 to n = 345, and the
apparent peak moves with the bin origin (connector_length_binshift.csv).

No fitted curves are drawn here; the models are in connector_length_models.csv.
"""
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.abspath(os.path.join(HERE, os.pardir, "outputs"))
PAE_CUTOFF, CONTACTS_CUTOFF = 10, 26
N_QUANTILES = 5

LABEL_SIZE = 24
TICK_SIZE = 22
LEGEND_SIZE = 20
CMAP = plt.cm.viridis
ACCENT = "red"

# The three built positions in viridis, plus the total as a grey reference.
# Total is deliberately NOT a viridis colour: it is the sum of the other three,
# not a fourth position, and spans a different range (17-74 vs 0-41 residues).
SERIES = [
    ("n_built_nterm",     "N-terminal",  CMAP(0.05), -0.90),
    ("n_built_interseed", "Inter-seed",  CMAP(0.45), -0.30),
    ("n_built_cterm",     "C-terminal",  CMAP(0.68),  0.30),
    ("n_built_total",     "Total",       "0.35",      0.90),
]


def wilson(k, n, z=1.96):
    """Wilson 95% interval for a proportion - behaves correctly near 0, which
    matters for the enrichment panel where several bins hold 0-3 actives."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


# ── data ────────────────────────────────────────────────────────────────────
m = pd.read_csv(os.path.join(OUT_DIR, "connector_length_results.csv"), low_memory=False)
m["comp_pass"] = ((m.pae_interaction < PAE_CUTOFF) &
                  (m.total_contacts >= CONTACTS_CUTOFF)).astype(int)

# `active` is Enrichment_S2 > 4 on the linear ratio == ER > 2 in the paper's
# log2 convention. Verify the two agree before relabelling the axis.
assert "Log2_Enrichment_S2" in m.columns
chk = (m.Log2_Enrichment_S2 > 2).astype(float)
agree = (chk[m.active.notna()] == m.active[m.active.notna()]).all()
print("log2(ER_S2) > 2 reproduces the stored label exactly: %s  (%d active)"
      % (bool(agree), int(m.active.sum())))
assert agree, "ER > 2 does not reproduce the stored activity label"

OUTCOMES = [
    # y floor at 50, not 55: the N-terminal 4th quintile (61.4%, n = 233) has a
    # Wilson lower bound of 55.0 and would otherwise be clipped by the axis
    ("comp_pass", "% with ipAE < 10 and contacts $\\geq$ 26",
     np.ones(len(m), bool), (50, 95)),
    ("active", "% active (ER > 2)", m.active.notna().values, (0, 10)),
]

rows = []
for ocol, ylab, ok, _ylim in OUTCOMES:
    for col, lab, _c, _d in SERIES:
        q = pd.qcut(m.loc[ok, col], N_QUANTILES)
        for b, g in m.loc[ok].groupby(q, observed=True):
            k, n = int(g[ocol].sum()), len(g)
            lo, hi = wilson(k, n)
            rows.append(dict(outcome=ocol, position=lab, length=col,
                             quintile=str(b), lo_edge=b.left, hi_edge=b.right,
                             x=g[col].median(), n_designs=n,
                             n_backbones=g.new_backbone_name.nunique(),
                             n_positive=k, rate=k / n,
                             ci_lo=lo, ci_hi=hi,
                             se=np.sqrt((k / n) * (1 - k / n) / n)))
P = pd.DataFrame(rows)
print(P.groupby(["outcome", "position"]).n_designs.agg(["min", "max"]).to_string())


# ════════════════════════════════════════════════════════════════════════════
# Figure
# ════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(24, 8))


def finish(ax, xl, yl):
    ax.set_xlabel(xl, fontsize=LABEL_SIZE, fontweight="bold")
    ax.set_ylabel(yl, fontsize=LABEL_SIZE, fontweight="bold")
    ax.tick_params(axis="both", which="major", labelsize=TICK_SIZE, width=2)
    for lb in ax.get_xticklabels() + ax.get_yticklabels():
        lb.set_fontweight("bold")
    ax.grid(False)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_linewidth(1.5)


XMAX = 78          # the Total series runs to 74 residues
for ax, (ocol, ylab, ok, ylim) in zip(axes, OUTCOMES):
    base = m.loc[ok, ocol].mean()
    # series share many quintile medians, so points are dodged by up to
    # +/- 0.9 residues purely so overlapping markers stay readable; markers are
    # also semi-transparent so coincident points remain visible
    for col, lab, colr, dodge in SERIES:
        s = P[(P.outcome == ocol) & (P.position == lab)]
        ax.errorbar(s.x + dodge, 100 * s.rate,
                    yerr=[100 * (s.rate - s.ci_lo), 100 * (s.ci_hi - s.rate)],
                    fmt="o", color=colr, ms=14, capsize=5, lw=2.2, alpha=0.72,
                    markeredgecolor="black", markeredgewidth=1.0,
                    label=lab, zorder=4)
    ax.axhline(100 * base, color=ACCENT, ls="--", lw=2, zorder=0,
               label="Library average (%.1f%%)" % (100 * base))
    ax.set_xlim(0, XMAX)
    ax.set_ylim(*ylim)
    ax.set_xticks([0, 20, 40, 60])
    finish(ax, "Built length (residues)", ylab)
    # series first, library baseline last
    h, l = ax.get_legend_handles_labels()
    order = [i for i, lab in enumerate(l) if not lab.startswith("Library")] + \
            [i for i, lab in enumerate(l) if lab.startswith("Library")]
    ax.legend([h[i] for i in order], [l[i] for i in order],
              loc="center left", bbox_to_anchor=(1.02, 0.5),
              frameon=False, handlelength=1.4, borderaxespad=0,
              prop={"weight": "bold", "size": LEGEND_SIZE})

plt.tight_layout(w_pad=9.0)
plt.savefig(os.path.join(OUT_DIR, "connector_length_outcomes.png"), dpi=300, bbox_inches="tight")
plt.close()
print("wrote connector_length_outcomes.png")

P.to_csv(os.path.join(OUT_DIR, "connector_length_outcome_points.csv"), index=False)
print("wrote connector_length_outcome_points.csv  (%d rows)" % len(P))

with open(os.path.join(OUT_DIR, "connector_length_outcome_meta.json"), "w") as fh:
    json.dump(dict(figure="connector_length_outcomes.png",
                   binning="equal-n quintiles of each position's built length",
                   n_quantiles=N_QUANTILES,
                   error_bars="Wilson 95% interval for a proportion",
                   pae_cutoff=PAE_CUTOFF, contacts_cutoff=CONTACTS_CUTOFF,
                   er_convention="ER = log2(post/input); ER > 2 == 4-fold linear",
                   n_designs=int(len(m)),
                   n_backbones=int(m.new_backbone_name.nunique()),
                   comp_pass_rate=float(m.comp_pass.mean()),
                   active_rate=float(m.active.mean()),
                   n_active=int(m.active.sum())), fh, indent=2)
print("wrote connector_length_outcome_meta.json")
