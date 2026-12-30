#!/usr/bin/env python3
"""Connector length vs. design success.

Design-level logistic models of the computational pass rate against built-residue
length, with CR1 cluster-robust standard errors grouped by backbone: 946 of the
1,402 designs are reseq variants sharing only 456 backbones, so designs on a
backbone are not independent observations of length.

The inter-seed connector enters as a quadratic. The optimum and its bootstrap CI
are reported, together with the quadratic coefficient under adjustment for total
scaffold length, seed-block separation and seed-family fixed effects.

Lengths and outcomes come from connector_length_tables.py.
"""
import json
import os
import re
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from Bio.PDB import PDBParser

HERE = os.path.dirname(os.path.abspath(__file__))
SECTIONS = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir))
REPO = os.path.abspath(os.path.join(SECTIONS, os.pardir))

OUT_DIR = os.path.join(SECTIONS, "connector_length", "outputs")
BACKBONE_DIR = os.path.join(REPO, "library_backbones")

PAE_CUTOFF = 10
CONTACTS_CUTOFF = 26
SEED = 0
N_BOOT = 2000

LABEL_SIZE = 20
TICK_SIZE = 18
CMAP = plt.cm.viridis


# ════════════════════════════════════════════════════════════════════════════
# GLM machinery (statsmodels is not installed in `rla`)
# ════════════════════════════════════════════════════════════════════════════
def _logistic(z):
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def glm_binomial(X, y, w=None, max_iter=200, tol=1e-11):
    """Binomial GLM by IRLS. `y` is a proportion, `w` the trial count.

    Returns (beta, bread_inv=X'WX, p_hat, loglik).
    """
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, k = X.shape
    w = np.ones(n) if w is None else np.asarray(w, float)
    beta = np.zeros(k)
    for _ in range(max_iter):
        eta = X @ beta
        p = _logistic(eta)
        v = np.clip(p * (1 - p), 1e-10, None)
        W = w * v
        z = eta + (y - p) / v
        XtWX = X.T @ (W[:, None] * X)
        try:
            new = np.linalg.solve(XtWX, X.T @ (W * z))
        except np.linalg.LinAlgError:
            new = np.linalg.lstsq(XtWX, X.T @ (W * z), rcond=None)[0]
        if np.max(np.abs(new - beta)) < tol:
            beta = new
            break
        beta = new
    eta = X @ beta
    p = _logistic(eta)
    v = np.clip(p * (1 - p), 1e-10, None)
    XtWX = X.T @ ((w * v)[:, None] * X)
    pc = np.clip(p, 1e-12, 1 - 1e-12)
    ll = float(np.sum(w * (y * np.log(pc) + (1 - y) * np.log(1 - pc))))
    return beta, XtWX, p, ll


def cluster_robust_cov(X, y, p, groups, XtWX, w=None):
    """CR1 cluster-robust sandwich covariance for a binomial GLM."""
    X = np.asarray(X, float)
    n, k = X.shape
    w = np.ones(n) if w is None else np.asarray(w, float)
    u = (w * (y - p))[:, None] * X           # score contributions
    bread = np.linalg.pinv(XtWX)
    meat = np.zeros((k, k))
    gids = pd.Series(groups)
    for _, idx in gids.groupby(gids).groups.items():
        s = u[gids.index.get_indexer(idx)].sum(axis=0)
        meat += np.outer(s, s)
    G = gids.nunique()
    c = (G / (G - 1.0)) * ((n - 1.0) / (n - k))     # CR1 small-sample correction
    return bread @ (c * meat) @ bread, G


def wald(beta, V):
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    z = np.divide(beta, se, out=np.zeros_like(beta), where=se > 0)
    p = 2 * stats.norm.sf(np.abs(z))
    return se, z, p


def fit_report(X, y, groups, names, w=None, label=""):
    beta, XtWX, p_hat, ll = glm_binomial(X, y, w)
    V, G = cluster_robust_cov(X, y, p_hat, groups, XtWX, w)
    se, z, pv = wald(beta, V)
    return dict(label=label, names=names, beta=beta, se=se, z=z, p=pv,
                V=V, loglik=ll, n=len(y), n_groups=G)


def show(fit, keep=None):
    print("  %s   (n = %d, %d clusters)" % (fit["label"], fit["n"], fit["n_groups"]))
    for nm, b, s, p in zip(fit["names"], fit["beta"], fit["se"], fit["p"]):
        if keep and nm not in keep and nm != "const":
            continue
        print("     %-22s  beta %+9.5f   SE %8.5f   p %.4g" % (nm, b, s, p))


# ════════════════════════════════════════════════════════════════════════════
# 1. Load the derived lengths (already verified) + seed geometry
# ════════════════════════════════════════════════════════════════════════════
print("=" * 78)
print("connector length vs. design success - cluster-robust models")
print("=" * 78)

m = pd.read_csv(os.path.join(OUT_DIR, "connector_length_results.csv"), low_memory=False)
print("designs: %d   backbones: %d" % (len(m), m.new_backbone_name.nunique()))
assert m.n_built_interseed.notna().all(), "some designs lack lengths"

m["comp_pass"] = ((m.pae_interaction < PAE_CUTOFF) &
                  (m.total_contacts >= CONTACTS_CUTOFF)).astype(int)
m["seed_family"] = m.new_backbone_name.str.extract(r"^(S\d+l?)_")[0]


# ── 1b. physical separation of the two seed blocks ──────────────────────────
def seed_geometry(pdb_path, s1_start, s1_end, s2_start, s2_end):
    """Cα separation of the two seed blocks (positions are 1-based within chain A)."""
    st = PDBParser(QUIET=True).get_structure("p", pdb_path)
    res = [r for r in st[0]["A"]]
    ca = []
    for r in res:
        ca.append(r["CA"].get_coord() if "CA" in r else np.array([np.nan] * 3))
    ca = np.asarray(ca, float)
    a0, a1 = int(s1_start) - 1, int(s1_end) - 1
    b0, b1 = int(s2_start) - 1, int(s2_end) - 1
    gap = float(np.linalg.norm(ca[a1] - ca[b0]))           # seed1 C-term -> seed2 N-term
    c1 = np.nanmean(ca[a0:a1 + 1], axis=0)
    c2 = np.nanmean(ca[b0:b1 + 1], axis=0)
    cen = float(np.linalg.norm(c1 - c2))                   # centroid separation
    return gap, cen


print()
print("computing seed-block separation from the backbone PDBs ...")
bbinfo = (m.groupby("new_backbone_name")
            .agg(seed1_start=("seed1_start", "first"), seed1_end=("seed1_end", "first"),
                 seed2_start=("seed2_start", "first"), seed2_end=("seed2_end", "first"),
                 n_built_interseed=("n_built_interseed", "first"),
                 n_built_total=("n_built_total", "first"))
            .reset_index())
geo = []
for _, r in bbinfo.iterrows():
    pdb = os.path.join(BACKBONE_DIR, r.new_backbone_name + ".pdb")
    g, c = seed_geometry(pdb, r.seed1_start, r.seed1_end, r.seed2_start, r.seed2_end)
    geo.append(dict(new_backbone_name=r.new_backbone_name,
                    seed_gap_ca=g, seed_centroid_sep=c))
geo = pd.DataFrame(geo)
bbinfo = bbinfo.merge(geo, on="new_backbone_name", validate="one_to_one")
m = m.merge(geo, on="new_backbone_name", how="left", validate="many_to_one")
assert m.seed_gap_ca.notna().all()

r_gap = stats.pearsonr(bbinfo.n_built_interseed, bbinfo.seed_gap_ca)
r_cen = stats.pearsonr(bbinfo.n_built_interseed, bbinfo.seed_centroid_sep)
r_tot = stats.pearsonr(bbinfo.n_built_interseed, bbinfo.n_built_total)
print("  seed gap  (CA C-term1 -> N-term2): mean %.1f A, range %.1f-%.1f"
      % (bbinfo.seed_gap_ca.mean(), bbinfo.seed_gap_ca.min(), bbinfo.seed_gap_ca.max()))
print("  centroid separation:               mean %.1f A, range %.1f-%.1f"
      % (bbinfo.seed_centroid_sep.mean(), bbinfo.seed_centroid_sep.min(),
         bbinfo.seed_centroid_sep.max()))
print("  corr(inter-seed length, seed gap)      r = %+.3f  p = %.3g" % r_gap)
print("  corr(inter-seed length, centroid sep)  r = %+.3f  p = %.3g" % r_cen)
print("  corr(inter-seed length, total built)   r = %+.3f  p = %.3g" % r_tot)


# ════════════════════════════════════════════════════════════════════════════
# 2. Filter decomposition - which criterion actually binds?
# ════════════════════════════════════════════════════════════════════════════
print()
print("=" * 78)
print("2. What does the pass filter actually test?")
print("=" * 78)
fail_ipae = m.pae_interaction >= PAE_CUTOFF
fail_cont = m.total_contacts < CONTACTS_CUTOFF
dec = dict(
    n=len(m),
    pass_both=int((~fail_ipae & ~fail_cont).sum()),
    fail_ipae_only=int((fail_ipae & ~fail_cont).sum()),
    fail_contacts_only=int((~fail_ipae & fail_cont).sum()),
    fail_both=int((fail_ipae & fail_cont).sum()),
)
for k, v in dec.items():
    print("  %-20s %d" % (k, v))
print("  -> the contacts criterion binds alone for %d designs; the filter is"
      % dec["fail_contacts_only"])
print("     effectively 'ipAE < %d' for this library." % PAE_CUTOFF)


# ════════════════════════════════════════════════════════════════════════════
# 3. Primary models: design level, cluster-robust by backbone
# ════════════════════════════════════════════════════════════════════════════
print()
print("=" * 78)
print("3. Design-level logistic, cluster-robust SE by backbone (n = %d, G = %d)"
      % (len(m), m.new_backbone_name.nunique()))
print("=" * 78)

LENGTHS = [
    ("n_built_interseed", "Inter-seed connector"),
    ("n_built_nterm", "N-terminal extension"),
    ("n_built_cterm", "C-terminal extension"),
    ("n_built_total", "Total built residues"),
]

y = m.comp_pass.values.astype(float)
grp = m.new_backbone_name.values
rows = []


def add_rows(fit, model, outcome, unit, extra=None):
    for nm, b, s, z, p in zip(fit["names"], fit["beta"], fit["se"], fit["z"], fit["p"]):
        d = dict(model=model, outcome=outcome, unit=unit, term=nm,
                 beta=b, se=s, z=z, p=p, cluster_corrected=(unit == "design (cluster-robust)"),
                 n=fit["n"], n_clusters=fit["n_groups"], loglik=fit["loglik"])
        if extra:
            d.update(extra)
        rows.append(d)


fits = {}
for col, lab in LENGTHS:
    L = m[col].values.astype(float)
    Lc = L - L.mean()
    one = np.ones(len(L))

    f_lin = fit_report(np.column_stack([one, Lc]), y, grp, ["const", "L"],
                       label="%s: linear" % lab)
    f_qua = fit_report(np.column_stack([one, Lc, Lc ** 2]), y, grp,
                       ["const", "L", "L2"], label="%s: quadratic" % lab)
    fits[col] = (f_lin, f_qua, L.mean())

    lr = 2 * (f_qua["loglik"] - f_lin["loglik"])
    p_lr = stats.chi2.sf(lr, 1)

    b1, b2 = f_qua["beta"][1], f_qua["beta"][2]
    vertex = L.mean() - b1 / (2 * b2) if b2 != 0 else np.nan

    print()
    show(f_lin)
    show(f_qua)
    print("     LR test (quadratic vs linear): chi2 = %.3f, p = %.5g   [naive, "
          "not cluster-corrected]" % (lr, p_lr))
    if b2 < 0:
        print("     implied interior MAXIMUM at L = %.1f residues" % vertex)
    else:
        print("     quadratic opens upward (no interior maximum); vertex %.1f" % vertex)

    add_rows(f_lin, "linear", "comp_pass", "design (cluster-robust)",
             dict(length=col, length_label=lab))
    add_rows(f_qua, "quadratic", "comp_pass", "design (cluster-robust)",
             dict(length=col, length_label=lab, lr_chi2=lr, lr_p=p_lr, vertex=vertex))


# ── 3b. cluster bootstrap CI on the inter-seed vertex ───────────────────────
print()
print("cluster bootstrap on the inter-seed vertex (%d reps, resampling backbones)"
      % N_BOOT)
rng = np.random.default_rng(SEED)
bb_names = m.new_backbone_name.unique()
idx_by_bb = {b: np.where(m.new_backbone_name.values == b)[0] for b in bb_names}
Lfull = m.n_built_interseed.values.astype(float)
Lmean = Lfull.mean()

verts, concave = [], 0
for _ in range(N_BOOT):
    pick = rng.choice(bb_names, size=len(bb_names), replace=True)
    idx = np.concatenate([idx_by_bb[b] for b in pick])
    Lb = Lfull[idx] - Lmean
    Xb = np.column_stack([np.ones(len(idx)), Lb, Lb ** 2])
    try:
        beta, _, _, _ = glm_binomial(Xb, y[idx])
    except Exception:
        continue
    if beta[2] < 0:
        concave += 1
        verts.append(Lmean - beta[1] / (2 * beta[2]))
verts = np.asarray(verts)
inrange = verts[(verts >= Lfull.min()) & (verts <= Lfull.max())]
ci = (np.percentile(inrange, 2.5), np.percentile(inrange, 97.5)) if len(inrange) > 20 else (np.nan, np.nan)
print("  reps with a concave (interior-maximum) fit: %d / %d  (%.1f%%)"
      % (concave, N_BOOT, 100 * concave / N_BOOT))
print("  vertex inside the observed range in %d reps" % len(inrange))
print("  vertex 95%% CI (percentile, concave reps in range): %.1f - %.1f residues" % ci)
print("  vertex median: %.1f" % (np.median(inrange) if len(inrange) else np.nan))


# ════════════════════════════════════════════════════════════════════════════
# 4. Secondary: backbone-level weighted binomial GLM
# ════════════════════════════════════════════════════════════════════════════
print()
print("=" * 78)
print("4. Backbone-level binomial GLM weighted by designs per backbone")
print("=" * 78)
agg = (m.groupby("new_backbone_name")
         .agg(n_designs=("comp_pass", "size"), k=("comp_pass", "sum"),
              L=("n_built_interseed", "first"),
              n_built_total=("n_built_total", "first"),
              seed_gap_ca=("seed_gap_ca", "first"),
              seed_centroid_sep=("seed_centroid_sep", "first"),
              seed_family=("seed_family", "first"))
         .reset_index())
agg["rate"] = agg.k / agg.n_designs
Lc = agg.L.values - agg.L.values.mean()
Xq = np.column_stack([np.ones(len(agg)), Lc, Lc ** 2])
f = fit_report(Xq, agg.rate.values, agg.new_backbone_name.values,
               ["const", "L", "L2"], w=agg.n_designs.values.astype(float),
               label="backbone weighted GLM: quadratic")
show(f)
add_rows(f, "quadratic", "comp_pass", "backbone (weighted GLM)",
         dict(length="n_built_interseed", length_label="Inter-seed connector"))


# ════════════════════════════════════════════════════════════════════════════
# 5. Joint and adjusted models
# ════════════════════════════════════════════════════════════════════════════
print()
print("=" * 78)
print("5. Adjusted models (design level, cluster-robust)")
print("=" * 78)

L = m.n_built_interseed.values.astype(float)
Lc = L - L.mean()
T = m.n_built_total.values.astype(float)
Tc = T - T.mean()
Gp = m.seed_gap_ca.values.astype(float)
Gc = Gp - Gp.mean()
Cn = m.seed_centroid_sep.values.astype(float)
Cc = Cn - Cn.mean()
one = np.ones(len(m))

MODELS = [
    ("L + L2 + total",
     np.column_stack([one, Lc, Lc ** 2, Tc]), ["const", "L", "L2", "n_built_total"]),
    ("L + L2 + seed_gap",
     np.column_stack([one, Lc, Lc ** 2, Gc]), ["const", "L", "L2", "seed_gap_ca"]),
    ("L + L2 + centroid_sep",
     np.column_stack([one, Lc, Lc ** 2, Cc]), ["const", "L", "L2", "seed_centroid_sep"]),
    ("L + L2 + total + seed_gap",
     np.column_stack([one, Lc, Lc ** 2, Tc, Gc]),
     ["const", "L", "L2", "n_built_total", "seed_gap_ca"]),
]
for name, X, names in MODELS:
    fm = fit_report(X, y, grp, names, label=name)
    show(fm)
    b1, b2 = fm["beta"][1], fm["beta"][2]
    if b2 < 0:
        print("     vertex: %.1f residues" % (L.mean() - b1 / (2 * b2)))
    add_rows(fm, name, "comp_pass", "design (cluster-robust)",
             dict(length="n_built_interseed", length_label="Inter-seed connector"))
    print()

# seed-family fixed effects
fam = pd.get_dummies(m.seed_family, prefix="fam", drop_first=True)
Xfam = np.column_stack([one, Lc, Lc ** 2, fam.values.astype(float)])
names_fam = ["const", "L", "L2"] + list(fam.columns)
ffam = fit_report(Xfam, y, grp, names_fam, label="L + L2 + seed-family fixed effects")
show(ffam, keep={"L", "L2"})
b1, b2 = ffam["beta"][1], ffam["beta"][2]
if b2 < 0:
    print("     vertex: %.1f residues" % (L.mean() - b1 / (2 * b2)))
add_rows(ffam, "L + L2 + seed_family_FE", "comp_pass", "design (cluster-robust)",
         dict(length="n_built_interseed", length_label="Inter-seed connector"))

print()
print("  seed families: %s" % ", ".join("%s(n=%d)" % (k, v) for k, v in
                                        m.seed_family.value_counts().sort_index().items()))

# within the largest families
print()
print("  quadratic within the largest seed families:")
for famname, g in m.groupby("seed_family"):
    if len(g) < 150 or g.comp_pass.nunique() < 2:
        continue
    Lg = g.n_built_interseed.values.astype(float)
    Lgc = Lg - Lg.mean()
    fg = fit_report(np.column_stack([np.ones(len(g)), Lgc, Lgc ** 2]),
                    g.comp_pass.values.astype(float), g.new_backbone_name.values,
                    ["const", "L", "L2"], label="family %s" % famname)
    vx = Lg.mean() - fg["beta"][1] / (2 * fg["beta"][2]) if fg["beta"][2] != 0 else np.nan
    print("     %-5s n=%4d  L2 beta %+8.5f  p %.4g   vertex %s"
          % (famname, len(g), fg["beta"][2], fg["p"][2],
             ("%.1f" % vx) if fg["beta"][2] < 0 else "n/a (convex)"))
    add_rows(fg, "quadratic within family %s" % famname, "comp_pass",
             "design (cluster-robust)",
             dict(length="n_built_interseed", length_label="Inter-seed connector"))

# excluding the very short connectors
keep = m.n_built_interseed >= 10
Lk = m.loc[keep, "n_built_interseed"].values.astype(float)
Lkc = Lk - Lk.mean()
Tk = m.loc[keep, "n_built_total"].values.astype(float)
fk = fit_report(np.column_stack([np.ones(keep.sum()), Lkc, Lkc ** 2, Tk - Tk.mean()]),
                y[keep.values], grp[keep.values],
                ["const", "L", "L2", "n_built_total"],
                label="L + L2 + total, excluding inter-seed < 10")
print()
show(fk)
add_rows(fk, "L + L2 + total, inter-seed >= 10", "comp_pass",
         "design (cluster-robust)",
         dict(length="n_built_interseed", length_label="Inter-seed connector"))


# ════════════════════════════════════════════════════════════════════════════
# 6. Continuous ipAE outcome
# ════════════════════════════════════════════════════════════════════════════
print()
print("=" * 78)
print("6. Continuous outcome: ipAE (OLS with cluster-robust SE)")
print("=" * 78)


def ols_cluster(X, yv, groups, names, label):
    X = np.asarray(X, float)
    yv = np.asarray(yv, float)
    beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
    resid = yv - X @ beta
    XtX_inv = np.linalg.pinv(X.T @ X)
    k = X.shape[1]
    u = resid[:, None] * X
    gids = pd.Series(groups)
    meat = np.zeros((k, k))
    for _, idx in gids.groupby(gids).groups.items():
        s = u[gids.index.get_indexer(idx)].sum(axis=0)
        meat += np.outer(s, s)
    G = gids.nunique()
    c = (G / (G - 1.0)) * ((len(yv) - 1.0) / (len(yv) - k))
    V = XtX_inv @ (c * meat) @ XtX_inv
    se, z, p = wald(beta, V)
    return dict(label=label, names=names, beta=beta, se=se, z=z, p=p, V=V,
                loglik=np.nan, n=len(yv), n_groups=G)


ipae = m.pae_interaction.values.astype(float)
f_ip_lin = ols_cluster(np.column_stack([one, Lc]), ipae, grp, ["const", "L"],
                       "ipAE ~ L (linear)")
f_ip_qua = ols_cluster(np.column_stack([one, Lc, Lc ** 2]), ipae, grp,
                       ["const", "L", "L2"], "ipAE ~ L + L2")
show(f_ip_lin)
show(f_ip_qua)
add_rows(f_ip_lin, "linear", "pae_interaction", "design (cluster-robust)",
         dict(length="n_built_interseed", length_label="Inter-seed connector"))
add_rows(f_ip_qua, "quadratic", "pae_interaction", "design (cluster-robust)",
         dict(length="n_built_interseed", length_label="Inter-seed connector"))


# ════════════════════════════════════════════════════════════════════════════
# 7. Quintiles, bin-origin sensitivity
# ════════════════════════════════════════════════════════════════════════════
def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


print()
print("=" * 78)
print("7. Equal-n quintiles (replacing the fixed 5-residue bins)")
print("=" * 78)
qrows = []
for col, lab in LENGTHS:
    q = pd.qcut(m[col], 5, duplicates="drop")
    for b, g in m.groupby(q, observed=True):
        k, n = int(g.comp_pass.sum()), len(g)
        lo, hi = wilson(k, n)
        ka, na = int(g.active.sum()), int(g.active.notna().sum())
        alo, ahi = wilson(ka, na)
        qrows.append(dict(length=col, length_label=lab, quintile=str(b),
                          lo=b.left, hi=b.right, n_designs=n,
                          n_backbones=g.new_backbone_name.nunique(),
                          n_pass=k, pass_rate=k / n, pass_lo=lo, pass_hi=hi,
                          n_active=ka, n_with_ngs=na,
                          active_rate=ka / na if na else np.nan,
                          active_lo=alo, active_hi=ahi,
                          mean_ipae=g.pae_interaction.mean()))
quint = pd.DataFrame(qrows)
for col, lab in LENGTHS:
    s = quint[quint.length == col]
    print("  %-22s %s" % (lab, "  ".join("%.1f%%" % (100 * v) for v in s.pass_rate)))
    print("  %-22s %s" % ("", "  ".join("(n=%d)" % v for v in s.n_designs)))

print()
print("bin-origin sensitivity (5-residue bins, origin shifted 0-3):")
shift_rows = []
for sh in (0, 1, 2, 3):
    edges = np.arange(5 + sh, 50 + sh, 5)
    b = pd.cut(m.n_built_interseed, bins=edges, right=False)
    t = m.groupby(b, observed=True).comp_pass.agg(["mean", "size"])
    t = t[t["size"] >= 30]
    peak = t["mean"].idxmax()
    print("   shift %d: peak bin %s  rate %.1f%%  (n=%d)"
          % (sh, peak, 100 * t.loc[peak, "mean"], t.loc[peak, "size"]))
    shift_rows.append(dict(shift=sh, peak_bin=str(peak),
                           peak_lo=peak.left, peak_hi=peak.right,
                           peak_rate=t.loc[peak, "mean"], n=t.loc[peak, "size"]))
binshift = pd.DataFrame(shift_rows)


# ════════════════════════════════════════════════════════════════════════════
# 8. Experimental success
# ════════════════════════════════════════════════════════════════════════════
print()
print("=" * 78)
print("8. Experimental success (ER > 2) - underpowered")
print("=" * 78)
ok = m.active.notna()
ya = m.loc[ok, "active"].values.astype(float)
La = m.loc[ok, "n_built_interseed"].values.astype(float)
Lac = La - La.mean()
fa = fit_report(np.column_stack([np.ones(ok.sum()), Lac, Lac ** 2]), ya,
                grp[ok.values], ["const", "L", "L2"],
                label="active ~ L + L2 (cluster-robust)")
show(fa)
add_rows(fa, "quadratic", "active__ER_S2>4", "design (cluster-robust)",
         dict(length="n_built_interseed", length_label="Inter-seed connector"))
print("     %d actives on %d backbones - no useful power"
      % (int(ya.sum()), m.loc[ok & (m.active == 1), "new_backbone_name"].nunique()))


# ════════════════════════════════════════════════════════════════════════════
# 9. Verification against the numbers supplied in the prompt
# ════════════════════════════════════════════════════════════════════════════
print()
print("=" * 78)
print("9. Verification against the author-supplied numbers")
print("=" * 78)
f_lin_is, f_qua_is, Lmean_is = fits["n_built_interseed"]
lr_is = 2 * (f_qua_is["loglik"] - f_lin_is["loglik"])

jm = [r for r in rows if r["model"] == "L + L2 + total"]
jm_d = {r["term"]: r for r in jm}
tot_lin = [r for r in rows if r["model"] == "linear" and r.get("length") == "n_built_total"
           and r["outcome"] == "comp_pass"]
tot_d = {r["term"]: r for r in tot_lin}
ex = {r["term"]: r for r in rows if r["model"] == "L + L2 + total, inter-seed >= 10"}

ver = [
    ("linear logistic inter-seed, p", 0.32, f_lin_is["p"][1]),
    ("quadratic inter-seed, L p", 0.0199, f_qua_is["p"][1]),
    ("quadratic inter-seed, L2 p", 0.0312, f_qua_is["p"][2]),
    ("quadratic inter-seed, vertex", 26.4,
     Lmean_is - f_qua_is["beta"][1] / (2 * f_qua_is["beta"][2])),
    ("backbone weighted GLM, L2 p", 0.0001, f["p"][2]),
    ("LR test chi2", 14.76, lr_is),
    ("LR test p", 0.00012, stats.chi2.sf(lr_is, 1)),
    ("total built, design cluster-robust beta", -0.0204, tot_d["L"]["beta"]),
    ("total built, design cluster-robust p", 0.0204, tot_d["L"]["p"]),
    ("joint: inter-seed p", 0.0009, jm_d["L"]["p"]),
    ("joint: inter-seed^2 p", 0.0053, jm_d["L2"]["p"]),
    ("joint: total built p", 0.0001, jm_d["n_built_total"]["p"]),
    ("excl <10, L p", 0.0087, ex["L"]["p"]),
    ("excl <10, L2 p", 0.0285, ex["L2"]["p"]),
    ("fail ipAE only", 316, dec["fail_ipae_only"]),
    ("fail contacts only", 0, dec["fail_contacts_only"]),
    ("fail both", 8, dec["fail_both"]),
    ("ipAE continuous, L p", 0.126, f_ip_qua["p"][1]),
    ("ipAE continuous, L2 p", 0.147, f_ip_qua["p"][2]),
]
qis = quint[quint.length == "n_built_interseed"].pass_rate.values
for i, reported in enumerate([0.712, 0.725, 0.799, 0.861, 0.765]):
    if i < len(qis):
        ver.append(("inter-seed quintile %d pass rate" % (i + 1), reported, qis[i]))

vrows = []
print("%-42s %12s %12s   %s" % ("quantity", "reported", "computed", "agrees?"))
for name, reported, got in ver:
    if abs(reported) >= 1:
        agree = abs(got - reported) <= max(0.02 * abs(reported), 0.05)
    else:
        agree = abs(got - reported) <= max(0.25 * abs(reported), 0.002)
    print("%-42s %12.5g %12.5g   %s" % (name, reported, got, "yes" if agree else "** NO **"))
    vrows.append(dict(quantity=name, reported=reported, computed=got, agrees=bool(agree)))
vdf = pd.DataFrame(vrows)
print()
print("disagreements: %d / %d" % int((~vdf.agrees).sum()) if False else
      "disagreements: %d / %d" % (int((~vdf.agrees).sum()), len(vdf)))


# ════════════════════════════════════════════════════════════════════════════
# 10. Figure
# ════════════════════════════════════════════════════════════════════════════
def style(ax, xl, yl, title):
    ax.set_xlabel(xl, fontsize=LABEL_SIZE, fontweight="bold")
    ax.set_ylabel(yl, fontsize=LABEL_SIZE, fontweight="bold")
    ax.set_title(title, fontsize=LABEL_SIZE, fontweight="bold")
    ax.tick_params(axis="both", which="major", labelsize=TICK_SIZE)
    for lb in ax.get_xticklabels() + ax.get_yticklabels():
        lb.set_fontweight("bold")
    ax.spines[["top", "right"]].set_visible(False)


def curve(fit, Lgrid, Lmean_, extra_cols=()):
    """Predicted probability + 95% band for [1, Lc, Lc^2, (extras at mean=0)]."""
    Lg = Lgrid - Lmean_
    X = np.column_stack([np.ones(len(Lg)), Lg, Lg ** 2] +
                        [np.zeros(len(Lg)) for _ in extra_cols])
    eta = X @ fit["beta"]
    se = np.sqrt(np.einsum("ij,jk,ik->i", X, fit["V"], X))
    return _logistic(eta), _logistic(eta - 1.96 * se), _logistic(eta + 1.96 * se)


fig, axes = plt.subplots(2, 3, figsize=(26, 15))

# (a) equal-n quintiles, inter-seed
ax = axes[0, 0]
s = quint[quint.length == "n_built_interseed"].reset_index(drop=True)
xs = np.arange(len(s))
cols = [CMAP(v) for v in (s.pass_rate - s.pass_rate.min()) /
        max(s.pass_rate.max() - s.pass_rate.min(), 1e-9)]
ax.bar(xs, 100 * s.pass_rate, color=cols, edgecolor="black", linewidth=1.2)
ax.errorbar(xs, 100 * s.pass_rate,
            yerr=[100 * (s.pass_rate - s.pass_lo), 100 * (s.pass_hi - s.pass_rate)],
            fmt="none", ecolor="black", capsize=5, lw=1.5)
for x, (_, r) in zip(xs, s.iterrows()):
    ax.text(x, 100 * r.pass_hi + 1.2, "n=%d" % r.n_designs, ha="center",
            fontsize=13, fontweight="bold")
ax.axhline(100 * m.comp_pass.mean(), color="red", ls="--", lw=1.5)
ax.set_xticks(xs)
ax.set_xticklabels(["%.0f-%.0f" % (r.lo, r.hi) for _, r in s.iterrows()])
ax.set_ylim(0, 100)
style(ax, "Inter-seed connector length (residues)", "Computational pass rate (%)",
      "Equal-n quintiles")

# (b) fitted curve with band + vertex CI
ax = axes[0, 1]
Lgrid = np.linspace(Lfull.min(), Lfull.max(), 200)
pm, plo, phi = curve(f_qua_is, Lgrid, Lmean_is)
ax.plot(Lgrid, 100 * pm, color=CMAP(0.35), lw=4, label="Quadratic fit")
ax.fill_between(Lgrid, 100 * plo, 100 * phi, color=CMAP(0.35), alpha=0.22,
                label="95% CI (cluster-robust)")
vx = Lmean_is - f_qua_is["beta"][1] / (2 * f_qua_is["beta"][2])
ax.axvline(vx, color="red", ls="--", lw=2)
if np.isfinite(ci[0]):
    ax.axvspan(ci[0], ci[1], color="red", alpha=0.12)
mid = (s.lo + s.hi) / 2
ax.errorbar(mid, 100 * s.pass_rate,
            yerr=[100 * (s.pass_rate - s.pass_lo), 100 * (s.pass_hi - s.pass_rate)],
            fmt="o", color="black", ms=10, capsize=5, lw=1.5, label="Quintiles")
ax.text(0.03, 0.05, "optimum %.1f res\n95%% CI %.1f-%.1f\n$L^2$ p = %.4g"
        % (vx, ci[0], ci[1], f_qua_is["p"][2]),
        transform=ax.transAxes, fontsize=15, fontweight="bold", va="bottom")
ax.legend(fontsize=14, loc="upper right", frameon=False)
style(ax, "Inter-seed connector length (residues)", "Computational pass rate (%)",
      "Fitted curve, cluster-robust by backbone")

# (c) adjusted models - does the optimum survive?
ax = axes[0, 2]
adj = [("Unadjusted", f_qua_is, ()),
       ("+ total built", fit_report(np.column_stack([one, Lc, Lc ** 2, Tc]), y, grp,
                                    ["const", "L", "L2", "T"], label=""), ("T",)),
       ("+ seed separation", fit_report(np.column_stack([one, Lc, Lc ** 2, Gc]), y, grp,
                                        ["const", "L", "L2", "G"], label=""), ("G",)),
       ("+ both", fit_report(np.column_stack([one, Lc, Lc ** 2, Tc, Gc]), y, grp,
                             ["const", "L", "L2", "T", "G"], label=""), ("T", "G"))]
for i, (nm, ff, extra) in enumerate(adj):
    pmv, _, _ = curve(ff, Lgrid, L.mean(), extra)
    ax.plot(Lgrid, 100 * pmv, lw=3.5, color=CMAP(i / 3.4), label="%s  ($L^2$ p=%.3g)"
            % (nm, ff["p"][2]))
    if ff["beta"][2] < 0:
        ax.axvline(L.mean() - ff["beta"][1] / (2 * ff["beta"][2]),
                   color=CMAP(i / 3.4), ls=":", lw=2)
ax.legend(fontsize=13, loc="lower center", frameon=False)
style(ax, "Inter-seed connector length (residues)", "Computational pass rate (%)",
      "Optimum under adjustment")

# (d) experimental, underpowered
ax = axes[1, 0]
ax.bar(xs, 100 * s.active_rate, color="lightsteelblue", edgecolor="black", linewidth=1.2)
ax.errorbar(xs, 100 * s.active_rate,
            yerr=[100 * (s.active_rate - s.active_lo), 100 * (s.active_hi - s.active_rate)],
            fmt="none", ecolor="black", capsize=5, lw=1.5)
for x, (_, r) in zip(xs, s.iterrows()):
    ax.text(x, 100 * r.active_hi + 0.2, "%d/%d" % (r.n_active, r.n_with_ngs),
            ha="center", fontsize=13, fontweight="bold")
ax.axhline(100 * m.active.mean(), color="red", ls="--", lw=1.5)
ax.set_xticks(xs)
ax.set_xticklabels(["%.0f-%.0f" % (r.lo, r.hi) for _, r in s.iterrows()])
style(ax, "Inter-seed connector length (residues)", "Active rate (%)",
      "Experimental success ($L^2$ p = %.2f) - underpowered" % fa["p"][2])

# (e) the confounder
ax = axes[1, 1]
sc = ax.scatter(bbinfo.n_built_interseed, bbinfo.seed_gap_ca,
                c=agg.set_index("new_backbone_name").loc[
                    bbinfo.new_backbone_name, "rate"].values,
                cmap=CMAP, s=55, alpha=0.8, edgecolors="black", linewidth=0.3)
ax.text(0.03, 0.95, "Pearson r = %+.3f\np = %.2g" % r_gap, transform=ax.transAxes,
        fontsize=16, fontweight="bold", va="top")
cb = plt.colorbar(sc, ax=ax); cb.set_label("Pass rate", fontsize=15, fontweight="bold")
cb.ax.tick_params(labelsize=13)
style(ax, "Inter-seed connector length (residues)",
      "Seed-block C$\\alpha$ separation ($\\AA$)",
      "Connector length is set by seed geometry")

# (f) coefficient summary
ax = axes[1, 2]
terms = [("Unadjusted", f_qua_is, 2),
         ("+ total built", adj[1][1], 2),
         ("+ seed sep.", adj[2][1], 2),
         ("+ both", adj[3][1], 2),
         ("+ family FE", ffam, 2),
         ("excl. L<10", fk, 2)]
ypos = np.arange(len(terms))[::-1]
for yy, (nm, ff, j) in zip(ypos, terms):
    b, se_ = ff["beta"][j], ff["se"][j]
    ax.errorbar(b, yy, xerr=1.96 * se_, fmt="o", ms=11, lw=2.5,
                color=CMAP(0.25 if ff["p"][j] < 0.05 else 0.75),
                capsize=6)
    ax.text(b, yy - 0.34, "p=%.3g" % ff["p"][j], ha="center",
            fontsize=13, fontweight="bold")
ax.axvline(0, color="red", ls="--", lw=1.5)
ax.set_yticks(ypos); ax.set_yticklabels([t[0] for t in terms])
ax.set_ylim(-0.75, len(terms) - 0.4)
ax.locator_params(axis="x", nbins=5)
style(ax, "Quadratic coefficient $\\beta_{L^2}$ (95% CI)", "",
      "Curvature under every adjustment")

plt.suptitle("Connector length vs. computational success  "
             "(%d designs, %d backbones; cluster-robust by backbone)"
             % (len(m), m.new_backbone_name.nunique()),
             fontsize=LABEL_SIZE + 2, fontweight="bold", y=0.995)
plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig(os.path.join(OUT_DIR, "connector_length_diagnostics.png"), dpi=300, bbox_inches="tight")
plt.close()
print()
print("wrote connector_length_diagnostics.png (regenerated)")


# ════════════════════════════════════════════════════════════════════════════
# 11. Save
# ════════════════════════════════════════════════════════════════════════════
st = pd.DataFrame(rows)
st.to_csv(os.path.join(OUT_DIR, "connector_length_models.csv"), index=False)
print("wrote connector_length_models.csv  (%d rows)" % len(st))
quint.to_csv(os.path.join(OUT_DIR, "connector_length_quintiles.csv"), index=False)
print("wrote connector_length_quintiles.csv  (%d rows)" % len(quint))
binshift.to_csv(os.path.join(OUT_DIR, "connector_length_binshift.csv"), index=False)
print("wrote connector_length_binshift.csv  (%d rows)" % len(binshift))
bbinfo.to_csv(os.path.join(OUT_DIR, "connector_length_seedgeom.csv"), index=False)
print("wrote connector_length_seedgeom.csv  (%d rows)" % len(bbinfo))
vdf.to_csv(os.path.join(OUT_DIR, "connector_length_verification.csv"), index=False)
print("wrote connector_length_verification.csv  (%d rows)" % len(vdf))

meta = dict(
    script="connector_length_models.py",
    primary_model="design-level logistic, CR1 cluster-robust by new_backbone_name",
    n_designs=int(len(m)), n_backbones=int(m.new_backbone_name.nunique()),
    seed=SEED, n_boot=N_BOOT,
    # computed from the inter-seed quadratic rather than read from `vx`, which
    # the figure code above reassigns per seed-family group
    vertex=float(Lmean_is - f_qua_is["beta"][1] / (2 * f_qua_is["beta"][2])),
    vertex_ci=[float(ci[0]), float(ci[1])],
    L2_p_unadjusted=float(f_qua_is["p"][2]),
    filter_decomposition=dec,
    corr_interseed_seedgap=[float(r_gap[0]), float(r_gap[1])],
    corr_interseed_total=[float(r_tot[0]), float(r_tot[1])],
    versions=dict(pandas=pd.__version__, numpy=np.__version__,
                  scipy=__import__("scipy").__version__),
)
with open(os.path.join(OUT_DIR, "connector_length_run_metadata.json"), "w") as fh:
    json.dump(meta, fh, indent=2)
print("wrote connector_length_run_metadata.json")
