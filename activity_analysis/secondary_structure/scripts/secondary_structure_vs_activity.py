#!/usr/bin/env python3
"""Secondary-structure composition of active versus inactive designs.

A ternary plot of the STRIDE-derived helix / beta-sheet / coil composition
coloured by activity, alongside boxplots per component with Mann-Whitney
brackets, Holm-corrected across the three components. The composition definition
and the ternary are the same as the ensemble-level ternary in
seed_vs_no_seed_analysis.ipynb; what is added is the split by activity.

The tests are run on three populations: all designs with NGS data (n = 1,397,
33 active), the quality-filtered subset (n = 1,074, 28 active), and one design
per backbone (n = 454, 26 active). The figure shows the first; the other two are
sensitivity checks.

Definitions reused verbatim from seed_vs_noseed_analysis.ipynb cell 4
(`calc_structure_ss`, `ternary_to_cartesian`, `add_ternary_grid_and_labels`,
`finalize_ternary`):
    Helix      = Alpha_Helix_Percent
    Beta_Sheet = Beta_Strand_Percent + Beta_Bridge_Percent
    Coil       = Coil_Percent + Turn_Percent + 3-10_Helix_Percent
each then renormalised to sum to 100%. Significance styling (`sig_label`,
bracket drawing) follows DMS_analysis/dms_potts_analysis.ipynb cell 24.
"""
import os
import re

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Patch

# ── characterized binders, verbatim from library_analysis.ipynb cell 4 ──────
TARGET_STRUCTURES = [
    "S10_4FXE_3312_13_95_0001_0001_m_4FXE_14395_200_248_0001_0001_m_combined_0_dldesign_0_af2pred",
    "S9_4FXE_19800_130_232_0001_0001_m_4FXE_14423_1003_1126_0001_0001_m_combined_0_dldesign_4_af2pred",
    "S11_4FXE_1226_54_24_0001_0001_m_4FXE_2307_203_251_0001_0001_m_combined_3_dldesign_1_af2pred",
    "S6_4FXE_12201_273_348_0001_0001_m_4FXE_10940_224_349_0001_0001_m_combined_0_dldesign_1_af2pred",
    "S9_4FXE_22415_5_75_0001_0001_m_4FXE_14395_200_248_0001_0001_m_combined_0_dldesign_1_af2pred",
]
TARGET_LABELS = ["DB1", "DB2", "DB3", "DB4", "DB5"]
TARGET_COLORS = {"DB1": "lightblue", "DB2": "orange", "DB3": "lightgreen",
                 "DB4": "plum", "DB5": "tomato"}


def normalize_for_matching(name):
    """Verbatim from library_analysis.ipynb cell 6."""
    if pd.isna(name):
        return ''
    name = str(name)
    name = re.sub(r'_reseq\d+$', '', name)
    name = re.sub(r'_af2pred$', '', name)
    return name

HERE = os.path.dirname(os.path.abspath(__file__))
SECTIONS = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir))
REPO = os.path.abspath(os.path.join(SECTIONS, os.pardir))

LIB = os.path.join(REPO, "library_analysis", "library_data.csv")
OUT_DIR = os.path.join(SECTIONS, "secondary_structure", "outputs")

PAE_CUTOFF, CONTACTS_CUTOFF = 10, 26

LABEL_SIZE = 24
TICK_SIZE = 22
SIG_SIZE = 20
LEGEND_SIZE = 20

COL_INACTIVE = "lightsteelblue"
COL_ACTIVE = "darkmagenta"


# ── helpers copied verbatim from seed_vs_no_seed_analysis.ipynb cell 4 ──────
def find_col(df, pattern):
    """Find first column matching `pattern`, excluding `_stride` variants."""
    matches = [c for c in df.columns if pattern in c and '_stride' not in c]
    return matches[0] if matches else None


def calc_structure_ss(df):
    """Compute normalized helix / beta-sheet / coil percentages from STRIDE columns."""
    helix_col    = find_col(df, 'Alpha_Helix_Percent')
    strand_col   = find_col(df, 'Beta_Strand_Percent')
    bridge_col   = find_col(df, 'Beta_Bridge_Percent')
    coil_col     = find_col(df, 'Coil_Percent')
    turn_col     = find_col(df, 'Turn_Percent')
    helix310_col = find_col(df, '3-10_Helix_Percent')
    df = df.copy()
    df['Helix']      = df[helix_col].fillna(0)
    df['Beta_Sheet'] = df[strand_col].fillna(0) + df[bridge_col].fillna(0)
    df['Coil']       = df[coil_col].fillna(0) + df[turn_col].fillna(0) + df[helix310_col].fillna(0)
    total = (df['Helix'] + df['Beta_Sheet'] + df['Coil']).replace(0, 1)
    df['Helix_Norm']      = df['Helix']      / total * 100
    df['Beta_Sheet_Norm'] = df['Beta_Sheet'] / total * 100
    df['Coil_Norm']       = df['Coil']       / total * 100
    return df


def ternary_to_cartesian(helix, beta_sheet, coil):
    total = helix + beta_sheet + coil
    h = helix / total
    b = beta_sheet / total
    x = b + 0.5 * h
    y = (np.sqrt(3) / 2) * h
    return x, y


def add_ternary_grid_and_labels(ax):
    for i in range(0, 101, 20):
        x1, y1 = ternary_to_cartesian(i, 100 - i, 0)
        x2, y2 = ternary_to_cartesian(i, 0, 100 - i)
        ax.plot([x1, x2], [y1, y2], 'gray', alpha=0.3, linewidth=0.5)
        x1, y1 = ternary_to_cartesian(0, i, 100 - i)
        x2, y2 = ternary_to_cartesian(100 - i, i, 0)
        ax.plot([x1, x2], [y1, y2], 'gray', alpha=0.3, linewidth=0.5)
        x1, y1 = ternary_to_cartesian(100 - i, 0, i)
        x2, y2 = ternary_to_cartesian(0, 100 - i, i)
        ax.plot([x1, x2], [y1, y2], 'gray', alpha=0.3, linewidth=0.5)

    ax.text(0.25 - 0.12, np.sqrt(3) / 4 + 0.06, 'α-Helix', ha='center', va='center',
            fontsize=20, fontweight='bold', rotation=60)
    ax.text(0.5, -0.10, 'Coil', ha='center', va='top', fontsize=20, fontweight='bold')
    ax.text(0.75 + 0.12, np.sqrt(3) / 4 + 0.06, 'β-Sheet', ha='center', va='center',
            fontsize=20, fontweight='bold', rotation=-60)

    for i in range(0, 101, 20):
        x_left = (i / 100) * 0.5
        y_left = (i / 100) * (np.sqrt(3) / 2)
        ax.text(x_left - np.sqrt(3) / 2 * 0.05, y_left + 0.5 * 0.05, '%d%%' % i,
                ha='center', va='center', fontsize=16, fontweight='bold', rotation=60)
        x_right = (1 - i / 100) * 0.5 + (i / 100) * 1
        y_right = (1 - i / 100) * (np.sqrt(3) / 2)
        ax.text(x_right + np.sqrt(3) / 2 * 0.05, y_right + 0.5 * 0.05, '%d%%' % i,
                ha='center', va='center', fontsize=16, fontweight='bold', rotation=-60)
        x_bottom = i / 100
        ax.text(x_bottom, -0.04, '%d%%' % (100 - i), ha='center', va='top',
                fontsize=16, fontweight='bold')
    ax.text(0, -0.04, '100%', ha='center', va='top', fontsize=16, fontweight='bold')


def finalize_ternary(ax):
    add_ternary_grid_and_labels(ax)
    ax.set_xlim(-0.25, 1.25)
    ax.set_ylim(-0.25, np.sqrt(3) / 2 + 0.15)
    ax.set_aspect('equal')
    ax.axis('off')


# ── significance styling, per dms_potts_analysis.ipynb cell 24 ──────────────
def sig_label(p):
    if p < 0.001: return '***'
    if p < 0.01:  return '**'
    if p < 0.05:  return '*'
    return 'n.s.'


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); n = len(ps)
    adj = np.empty(n); run = 0.0
    for i, j in enumerate(o):
        run = max(run, (n - i) * ps[j]); adj[j] = min(run, 1.0)
    return adj


# ════════════════════════════════════════════════════════════════════════════
# Data
# ════════════════════════════════════════════════════════════════════════════
lib = pd.read_csv(LIB, low_memory=False)
print("library_data.csv rows: %d" % len(lib))

ss = calc_structure_ss(lib)
chk = (ss.Helix_Norm + ss.Beta_Sheet_Norm + ss.Coil_Norm)
print("normalised components sum to 100 for all rows: %s"
      % bool(np.allclose(chk, 100)))

# activity: ER = log2(post/input), active = ER > 2
ss = ss[ss.Sequence_ID.notna()].copy()
ss["active"] = (ss.Log2_Enrichment_S2 > 2).astype(int)
ss["comp_pass"] = ((ss.pae_interaction < PAE_CUTOFF) &
                   (ss.total_contacts >= CONTACTS_CUTOFF)).astype(int)
print("designs with NGS data: %d   active (ER > 2): %d   inactive: %d"
      % (len(ss), int(ss.active.sum()), int((1 - ss.active).sum())))

COMPONENTS = [("Helix_Norm", "α-Helix"),
              ("Beta_Sheet_Norm", "β-Sheet"),
              ("Coil_Norm", "Coil")]

# ── locate the five characterized binders ──────────────────────────────────
ss["normalized_name"] = ss.new_structure_name.apply(normalize_for_matching)
DB = {}
for tgt, lab in zip(TARGET_STRUCTURES, TARGET_LABELS):
    hit = ss[ss.normalized_name == normalize_for_matching(tgt)]
    assert len(hit) == 1, "%s matched %d rows - name collision" % (lab, len(hit))
    DB[lab] = hit.iloc[0]
print()
print("characterized binders:")
for lab in TARGET_LABELS:
    r = DB[lab]
    print("  %-4s helix %5.1f%%  sheet %5.1f%%  coil %5.1f%%   log2 ER %5.2f  active=%d"
          % (lab, r.Helix_Norm, r.Beta_Sheet_Norm, r.Coil_Norm,
             r.Log2_Enrichment_S2, r.active))
print("  all five are active: %s" % all(DB[l].active == 1 for l in TARGET_LABELS))


def run_tests(frame, popname):
    out = []
    for col, lab in COMPONENTS:
        a = frame.loc[frame.active == 1, col].dropna().values
        b = frame.loc[frame.active == 0, col].dropna().values
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        # rank-biserial correlation = 2*AUC - 1, a readable effect size
        auc = u / (len(a) * len(b))
        out.append(dict(population=popname, component=lab, column=col,
                        n_active=len(a), n_inactive=len(b),
                        median_active=np.median(a), median_inactive=np.median(b),
                        mean_active=a.mean(), mean_inactive=b.mean(),
                        delta_median=np.median(a) - np.median(b),
                        mannwhitney_u=u, auc=auc, rank_biserial=2 * auc - 1,
                        p_raw=p))
    d = pd.DataFrame(out)
    d["p_holm"] = holm(d.p_raw.values)
    d["sig"] = [sig_label(p) for p in d.p_holm]
    return d


# primary: all designs with NGS data
S = run_tests(ss, "all with NGS data (n=%d)" % len(ss))

# sensitivity 1: the quality-filtered population
filt = ss[ss.comp_pass == 1]
S_filt = run_tests(filt, "quality-filtered (n=%d)" % len(filt))

# sensitivity 2: backbone level - reseq variants share a backbone and are not
# independent, so collapse to one observation per backbone
bb = (ss.groupby("new_backbone_name")
        .agg(Helix_Norm=("Helix_Norm", "mean"),
             Beta_Sheet_Norm=("Beta_Sheet_Norm", "mean"),
             Coil_Norm=("Coil_Norm", "mean"),
             active=("active", "max"))
        .reset_index())
S_bb = run_tests(bb, "backbone level (n=%d)" % len(bb))

ALL = pd.concat([S, S_filt, S_bb], ignore_index=True)

for d in (S, S_filt, S_bb):
    print()
    print("=" * 94)
    print(d.population.iloc[0])
    print("=" * 94)
    print("%-10s %12s %12s %10s %9s %11s %10s %6s"
          % ("component", "med active", "med inactive", "delta", "AUC", "p (MWU)", "p Holm", "sig"))
    for _, r in d.iterrows():
        print("%-10s %12.1f %12.1f %+10.1f %9.3f %11.4g %10.4g %6s"
              % (r.component, r.median_active, r.median_inactive, r.delta_median,
                 r.auc, r.p_raw, r.p_holm, r.sig))

print()
print("NOTE: the three components are compositional (they sum to 100%), so the")
print("      three tests are not independent - there are only 2 free dimensions.")


# ════════════════════════════════════════════════════════════════════════════
# Figure
# ════════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(23, 10))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15], wspace=0.24)
ax_t = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])

# ── ternary, coloured by activity ──────────────────────────────────────────
triangle = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2]])
ax_t.add_patch(Polygon(triangle, closed=True, fill=False, edgecolor='black', linewidth=2))

ina = ss[ss.active == 0]
act = ss[ss.active == 1]
ix, iy = ternary_to_cartesian(ina.Helix_Norm, ina.Beta_Sheet_Norm, ina.Coil_Norm)
axx, axy = ternary_to_cartesian(act.Helix_Norm, act.Beta_Sheet_Norm, act.Coil_Norm)
ax_t.scatter(ix, iy, s=26, c=COL_INACTIVE, alpha=0.30, edgecolors='none', zorder=2)
ax_t.scatter(axx, axy, s=110, c=COL_ACTIVE, alpha=0.85,
             edgecolors='black', linewidths=0.8, zorder=4)

for frame, colr in ((ina, COL_INACTIVE), (act, COL_ACTIVE)):
    cx, cy = ternary_to_cartesian(frame.Helix_Norm.mean(), frame.Beta_Sheet_Norm.mean(),
                                  frame.Coil_Norm.mean())
    ax_t.scatter(cx, cy, s=420, facecolors='none', edgecolors=colr,
                 linewidth=3.5, zorder=10)

finalize_ternary(ax_t)
# legend below the triangle: the apex and the right-hand tick labels occupy the
# upper corners, so an inset legend collides with them
ax_t.legend(handles=[
    Line2D([], [], marker='o', ls='none', ms=13, markerfacecolor=COL_INACTIVE,
           markeredgecolor='none', label='Inactive  (n = %d)' % len(ina)),
    Line2D([], [], marker='o', ls='none', ms=13, markerfacecolor=COL_ACTIVE,
           markeredgecolor='black', label='Active, ER > 2  (n = %d)' % len(act))],
    loc='upper center', bbox_to_anchor=(0.5, -0.09), ncol=2,
    frameon=False, handlelength=1.2, columnspacing=1.6, handletextpad=0.4,
    prop={'weight': 'bold', 'size': 18})

# ── boxplots with Mann-Whitney brackets ────────────────────────────────────
box_kws = dict(showfliers=False, widths=0.30, patch_artist=True,
               medianprops=dict(color='black', linewidth=2),
               whiskerprops=dict(color='black', linewidth=1.2),
               capprops=dict(color='black', linewidth=1.2))

rng = np.random.default_rng(0)
for i, (col, lab) in enumerate(COMPONENTS):
    b = ss.loc[ss.active == 0, col].dropna().values
    a = ss.loc[ss.active == 1, col].dropna().values
    bp = ax_b.boxplot([b], positions=[i - 0.19], **box_kws)
    bp["boxes"][0].set_facecolor(COL_INACTIVE)
    bp["boxes"][0].set_edgecolor("black"); bp["boxes"][0].set_linewidth(1.2)
    bp2 = ax_b.boxplot([a], positions=[i + 0.19], **box_kws)
    bp2["boxes"][0].set_facecolor(COL_ACTIVE)
    bp2["boxes"][0].set_edgecolor("black"); bp2["boxes"][0].set_linewidth(1.2)
    # every design is shown over its box, following the boxplot+stripplot idiom
    # of dms_potts_analysis.ipynb. The inactive cloud is 1,364 points, so it is
    # drawn smaller and fainter than the 33 actives.
    ax_b.scatter(i - 0.19 + rng.normal(0, 0.055, len(b)), b,
                 s=5, color="black", alpha=0.16, zorder=5, linewidths=0)
    ax_b.scatter(i + 0.19 + rng.normal(0, 0.045, len(a)), a,
                 s=26, color="black", alpha=0.55, zorder=5, linewidths=0)

    # ── the five characterized binders, labelled ───────────────────────────
    # all five are active, so they sit on the active box. Labels are fanned
    # upward with a minimum gap so the five never collide.
    vals = sorted(((DB[l][col], l) for l in TARGET_LABELS))
    y_prev = -1e9
    for v, lab in vals:
        ax_b.scatter([i + 0.19], [v], marker="D", s=120,
                     facecolor=TARGET_COLORS[lab], edgecolors="black",
                     linewidths=1.4, zorder=8)
        y_lab = max(v, y_prev + 6.5)
        y_prev = y_lab
        ax_b.annotate(lab, xy=(i + 0.19, v), xytext=(i + 0.40, y_lab),
                      textcoords="data", ha="left", va="center",
                      fontsize=15, fontweight="bold", zorder=9,
                      bbox=dict(boxstyle="round,pad=0.22",
                                facecolor=TARGET_COLORS[lab],
                                edgecolor="black", alpha=0.95),
                      arrowprops=dict(arrowstyle="-", color="black", lw=1))

# brackets, in the dms_potts idiom
ymax = 100
ax_b.set_ylim(-3, ymax * 1.18)
for i, (col, lab) in enumerate(COMPONENTS):
    r = S[S.column == col].iloc[0]
    # clear the full point cloud, now that inactive designs are plotted too
    hi = max(ss.loc[ss.active == 0, col].max(),
             ss.loc[ss.active == 1, col].max())
    y_b = hi + 6
    ax_b.plot([i - 0.19, i - 0.19, i + 0.19, i + 0.19],
              [y_b - 2.2, y_b, y_b, y_b - 2.2], color='#333', lw=1.4, zorder=6)
    ax_b.text(i, y_b + 0.8, "%s  P = %s" % (r.sig, ("%.3f" % r.p_holm)
                                            if r.p_holm >= 0.001 else "%.1e" % r.p_holm),
              ha='center', va='bottom', fontsize=SIG_SIZE, fontweight='bold', color='#333')

ax_b.set_xticks(range(len(COMPONENTS)))
ax_b.set_xticklabels([l for _, l in COMPONENTS])
# extra room on the right so the Coil DB labels are not clipped
ax_b.set_xlim(-0.55, len(COMPONENTS) - 0.15)
ax_b.set_ylabel("Secondary structure content (%)", fontsize=LABEL_SIZE, fontweight="bold")
ax_b.set_xlabel("")
ax_b.tick_params(axis="both", which="major", labelsize=TICK_SIZE, width=2)
for lb in ax_b.get_xticklabels() + ax_b.get_yticklabels():
    lb.set_fontweight("bold")
ax_b.grid(False)
ax_b.spines["top"].set_visible(False)
ax_b.spines["right"].set_visible(False)
for sp in ("left", "bottom"):
    ax_b.spines[sp].set_visible(True)
    ax_b.spines[sp].set_linewidth(1.5)
    ax_b.spines[sp].set_color("black")

# legend below the panel, mirroring the ternary
# Only the two groups are named here. The individual-design points and the
# DB1-DB5 diamonds stay on the plot but are identified in the caption, not the
# legend, so the legend stays narrow enough that the two panels remain cleanly
# separable by a vertical line.
ax_b.legend(handles=[
    Patch(facecolor=COL_INACTIVE, edgecolor='black', linewidth=1.2,
          label='Inactive  (n = %d)' % int((1 - ss.active).sum())),
    Patch(facecolor=COL_ACTIVE, edgecolor='black', linewidth=1.2,
          label='Active, ER > 2  (n = %d)' % int(ss.active.sum()))],
    loc='upper center', bbox_to_anchor=(0.5, -0.09), ncol=2,
    frameon=False, handlelength=1.2, columnspacing=1.6, handletextpad=0.5,
    prop={'weight': 'bold', 'size': 18})

# ── panel letters, lowercase Arial ─────────────────────────────────────────
# Use Arial where it is installed; fall back to a metric-compatible substitute
# rather than silently rendering in DejaVu.
from matplotlib import font_manager
_installed = {f.name for f in font_manager.fontManager.ttflist}
PANEL_FONT = next((f for f in ("Arial", "Liberation Sans", "Nimbus Sans")
                   if f in _installed), "sans-serif")
print("panel letters rendered in: %s" % PANEL_FONT)

# x offsets differ because panel b carries a y-axis label outside its plot area
# and panel a does not; this puts both letters at the visual top-left of their
# own panel, inside the panel's own column
for ax, letter, dx in ((ax_t, "a", 0.0), (ax_b, "b", -0.11)):
    ax.text(dx, 1.0, letter, transform=ax.transAxes,
            fontsize=34, fontweight="bold", fontfamily=PANEL_FONT,
            ha="left", va="top", zorder=20)

plt.savefig(os.path.join(OUT_DIR, "secondary_structure_by_activity.png"), dpi=300, bbox_inches="tight")
plt.close()
print()
print("wrote secondary_structure_by_activity.png")

ALL.to_csv(os.path.join(OUT_DIR, "secondary_structure_tests.csv"), index=False)
ss[["new_structure_name", "new_backbone_name", "Helix_Norm", "Beta_Sheet_Norm",
    "Coil_Norm", "Log2_Enrichment_S2", "active", "comp_pass"]].to_csv(
    os.path.join(OUT_DIR, "secondary_structure_by_design.csv"), index=False)
print("wrote secondary_structure_tests.csv  (%d rows)" % len(ALL))
print("wrote secondary_structure_by_design.csv  (%d rows)" % len(ss))
