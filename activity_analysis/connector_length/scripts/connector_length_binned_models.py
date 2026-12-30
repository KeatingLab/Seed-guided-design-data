#!/usr/bin/env python3
"""Connector length vs. pass rate, in two panels.

  A  Pass rate against inter-seed connector length: equal-n quintiles (points,
     Wilson 95% CI) over the cluster-robust logistic fit with its 95% band, and
     the optimum with its bootstrap CI.
  B  The quadratic coefficient under every adjustment - total scaffold length,
     seed-block separation, seed-family fixed effects, and dropping the shortest
     connectors.

Plot style follows library_analysis.ipynb and seed_vs_no_seed_analysis.ipynb
(bold 24/20 pt labels, viridis, red dashed reference lines, 300 dpi PNG + CSV).
The fitting machinery is shared with connector_length_models.py.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.abspath(os.path.join(HERE, os.pardir, "outputs"))
PAE_CUTOFF, CONTACTS_CUTOFF = 10, 26
SEED, N_BOOT = 0, 2000

# Style constants taken from seed_vs_no_seed_analysis.ipynb / library_analysis.ipynb:
# 24 pt bold axis labels and tick labels, plain 'red' dashed reference lines,
# viridis, no panel titles and no panel letters.
LABEL_SIZE = 24
TICK_SIZE = 24
MODEL_TICK_SIZE = 20            # panel 2 y-ticks are words, not numbers
CMAP = plt.cm.viridis
FIT_COLOR = CMAP(0.30)
ACCENT = "red"


# ── fitting machinery (identical to connector_length_analysis_v2.py) ────────
def _logistic(z):
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def glm_binomial(X, y, w=None, max_iter=200, tol=1e-11):
    X = np.asarray(X, float); y = np.asarray(y, float)
    n, k = X.shape
    w = np.ones(n) if w is None else np.asarray(w, float)
    beta = np.zeros(k)
    for _ in range(max_iter):
        eta = X @ beta; p = _logistic(eta)
        v = np.clip(p * (1 - p), 1e-10, None)
        W = w * v; z = eta + (y - p) / v
        new = np.linalg.solve(X.T @ (W[:, None] * X), X.T @ (W * z))
        if np.max(np.abs(new - beta)) < tol:
            beta = new; break
        beta = new
    eta = X @ beta; p = _logistic(eta)
    v = np.clip(p * (1 - p), 1e-10, None)
    return beta, X.T @ ((w * v)[:, None] * X), p


def cluster_robust_cov(X, y, p, groups, XtWX):
    X = np.asarray(X, float); n, k = X.shape
    u = (y - p)[:, None] * X
    bread = np.linalg.pinv(XtWX); meat = np.zeros((k, k))
    gs = pd.Series(groups)
    for _, idx in gs.groupby(gs).groups.items():
        s = u[gs.index.get_indexer(idx)].sum(axis=0)
        meat += np.outer(s, s)
    G = gs.nunique()
    c = (G / (G - 1.0)) * ((n - 1.0) / (n - k))
    return bread @ (c * meat) @ bread


def fit(X, y, groups):
    beta, XtWX, p = glm_binomial(X, y)
    V = cluster_robust_cov(X, y, p, groups, XtWX)
    se = np.sqrt(np.diag(V))
    return beta, V, se, 2 * stats.norm.sf(np.abs(beta / se))


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    pp = k / n; d = 1 + z * z / n
    c = (pp + z * z / (2 * n)) / d
    h = z * np.sqrt(pp * (1 - pp) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


# ── data ────────────────────────────────────────────────────────────────────
m = pd.read_csv(os.path.join(OUT_DIR, "connector_length_results.csv"), low_memory=False)
geo = pd.read_csv(os.path.join(OUT_DIR, "connector_length_seedgeom.csv"))
m = m.merge(geo[["new_backbone_name", "seed_gap_ca"]], on="new_backbone_name",
            how="left", validate="many_to_one")
m["comp_pass"] = ((m.pae_interaction < PAE_CUTOFF) &
                  (m.total_contacts >= CONTACTS_CUTOFF)).astype(int)
m["seed_family"] = m.new_backbone_name.str.extract(r"^(S\d+l?)_")[0]

y = m.comp_pass.values.astype(float)
grp = m.new_backbone_name.values
L = m.n_built_interseed.values.astype(float)
Lmean = L.mean(); Lc = L - Lmean
T = m.n_built_total.values.astype(float); Tc = T - T.mean()
G = m.seed_gap_ca.values.astype(float); Gc = G - G.mean()
one = np.ones(len(m))

beta, V, se, pv = fit(np.column_stack([one, Lc, Lc ** 2]), y, grp)
vertex = Lmean - beta[1] / (2 * beta[2])
print("unadjusted: beta_L2 = %+.5f  p = %.4g   optimum = %.1f res"
      % (beta[2], pv[2], vertex))

# bootstrap CI on the optimum (resampling backbones, seed 0 - same as v2)
rng = np.random.default_rng(SEED)
bbs = m.new_backbone_name.unique()
idx_by = {b: np.where(grp == b)[0] for b in bbs}
verts = []
for _ in range(N_BOOT):
    pick = rng.choice(bbs, size=len(bbs), replace=True)
    idx = np.concatenate([idx_by[b] for b in pick])
    Lb = L[idx] - Lmean
    try:
        bb, _, _ = glm_binomial(np.column_stack([np.ones(len(idx)), Lb, Lb ** 2]), y[idx])
    except Exception:
        continue
    if bb[2] < 0:
        verts.append(Lmean - bb[1] / (2 * bb[2]))
verts = np.asarray(verts)
inr = verts[(verts >= L.min()) & (verts <= L.max())]
ci = (np.percentile(inr, 2.5), np.percentile(inr, 97.5))
print("optimum 95%% CI = %.1f - %.1f  (%d/%d concave reps)"
      % (ci[0], ci[1], len(verts), N_BOOT))

# equal-n quintiles
q = pd.qcut(m.n_built_interseed, 5)
qrows = []
for b, g in m.groupby(q, observed=True):
    k, n = int(g.comp_pass.sum()), len(g)
    lo, hi = wilson(k, n)
    qrows.append(dict(quintile=str(b), x=g.n_built_interseed.median(),
                      lo_edge=b.left, hi_edge=b.right, n_designs=n,
                      n_backbones=g.new_backbone_name.nunique(),
                      n_pass=k, rate=k / n, ci_lo=lo, ci_hi=hi))
Q = pd.DataFrame(qrows)
print(Q[["quintile", "x", "n_designs", "rate"]].to_string(index=False))

# adjusted models for panel B
fam = pd.get_dummies(m.seed_family, prefix="f", drop_first=True).values.astype(float)
keep = L >= 10
Lk = L[keep]; Lkc = Lk - Lk.mean(); Tk = T[keep]

MODELS = [
    ("Unadjusted", np.column_stack([one, Lc, Lc ** 2]), y, grp),
    ("+ scaffold length", np.column_stack([one, Lc, Lc ** 2, Tc]), y, grp),
    ("+ seed separation", np.column_stack([one, Lc, Lc ** 2, Gc]), y, grp),
    ("+ both", np.column_stack([one, Lc, Lc ** 2, Tc, Gc]), y, grp),
    ("+ seed family", np.column_stack([one, Lc, Lc ** 2, fam]), y, grp),
    ("$L \\geq$ 10 res only", np.column_stack([np.ones(keep.sum()), Lkc, Lkc ** 2,
                                               Tk - Tk.mean()]), y[keep], grp[keep]),
]
mrows = []
for name, X, yy, gg in MODELS:
    b, Vv, s, p = fit(X, yy, gg)
    mrows.append(dict(model=name, beta_L2=b[2], se_L2=s[2], p_L2=p[2],
                      ci_lo=b[2] - 1.96 * s[2], ci_hi=b[2] + 1.96 * s[2],
                      optimum=(np.nan if b[2] >= 0 else
                               (Lk.mean() if name.startswith("excluding") else Lmean)
                               - b[1] / (2 * b[2])),
                      n=len(yy), n_clusters=pd.Series(gg).nunique()))
M = pd.DataFrame(mrows)
print(M[["model", "beta_L2", "p_L2", "optimum"]].to_string(index=False))


# ════════════════════════════════════════════════════════════════════════════
# Figure
# ════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(21, 8),
                         gridspec_kw={"width_ratios": [1.3, 1]})


def finish(ax, xl, yl):
    """No titles and no panel letters - the author's figures carry neither."""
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


# ── A: the relationship ─────────────────────────────────────────────────────
ax = axes[0]
grid = np.linspace(L.min(), L.max(), 300)
Xg = np.column_stack([np.ones(len(grid)), grid - Lmean, (grid - Lmean) ** 2])
eta = Xg @ beta
sef = np.sqrt(np.einsum("ij,jk,ik->i", Xg, V, Xg))

ax.axvspan(ci[0], ci[1], color=ACCENT, alpha=0.09, zorder=0)
ax.fill_between(grid, 100 * _logistic(eta - 1.96 * sef),
                100 * _logistic(eta + 1.96 * sef),
                color=FIT_COLOR, alpha=0.22, lw=0, zorder=1)
ax.plot(grid, 100 * _logistic(eta), color=FIT_COLOR, lw=4, zorder=3)
ax.axvline(vertex, color=ACCENT, ls="--", lw=2, zorder=4)
ax.errorbar(Q.x, 100 * Q.rate,
            yerr=[100 * (Q.rate - Q.ci_lo), 100 * (Q.ci_hi - Q.rate)],
            fmt="o", color="black", ms=13, capsize=6, lw=2, zorder=5)

# No in-panel annotation: the optimum and its CI are the dashed line and the
# shaded band, and the statistics belong in the caption.
ax.set_ylim(40, 100)
ax.set_xlim(L.min() - 1, L.max() + 1)
ax.set_xticks([10, 15, 20, 25, 30, 35, 40])
finish(ax, "Inter-seed connector length (residues)",
       "Computational success (%)")

# ── B: robustness of the curvature ──────────────────────────────────────────
ax = axes[1]
ypos = np.arange(len(M))[::-1]
for yy, (_, r) in zip(ypos, M.iterrows()):
    ax.errorbar(r.beta_L2, yy, xerr=1.96 * r.se_L2, fmt="o", ms=13, lw=2.6,
                color=FIT_COLOR, capsize=6, zorder=3)
ax.axvline(0, color=ACCENT, ls="--", lw=2, zorder=1)
ax.set_yticks(ypos)
ax.set_yticklabels(M.model)
ax.set_xlim(-0.0092, 0.0012)
ax.set_ylim(-0.7, len(M) - 0.3)
ax.set_xticks([-0.008, -0.004, 0])
finish(ax, "Quadratic coefficient $\\beta_{L^2}$", "")
ax.tick_params(axis="y", labelsize=MODEL_TICK_SIZE, length=0)
for lb in ax.get_yticklabels():
    lb.set_fontweight("bold")
ax.spines["left"].set_visible(False)

plt.tight_layout(w_pad=3.0)
plt.savefig(os.path.join(OUT_DIR, "connector_length_binned.png"), dpi=300, bbox_inches="tight")
plt.close()
print("wrote connector_length_binned.png")

Q.to_csv(os.path.join(OUT_DIR, "connector_length_binned_quintiles.csv"), index=False)
M.to_csv(os.path.join(OUT_DIR, "connector_length_binned_models.csv"), index=False)
print("wrote connector_length_binned_quintiles.csv")
print("wrote connector_length_binned_models.csv")

with open(os.path.join(OUT_DIR, "connector_length_binned_meta.json"), "w") as fh:
    json.dump(dict(figure="connector_length_binned.png",
                   beta_L2=float(beta[2]), p_L2=float(pv[2]),
                   optimum=float(vertex), optimum_ci=[float(ci[0]), float(ci[1])],
                   n_designs=int(len(m)),
                   n_backbones=int(m.new_backbone_name.nunique()),
                   seed=SEED, n_boot=N_BOOT), fh, indent=2)
print("wrote connector_length_binned_meta.json")
