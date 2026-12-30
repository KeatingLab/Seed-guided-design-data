#!/usr/bin/env python3
"""All four built lengths against both outcomes, under one model.

Design-level logistic with CR1 cluster-robust standard errors by backbone,
reporting linear and quadratic terms, a shape classification, and equal-n
quintile rates so the shape can be read off the data rather than inferred from
a coefficient.

  computational  ipAE < 10 AND contacts >= 26      1,078 / 1,402 pass
  enrichment     Enrichment_S2 > 4                     33 / 1,397 active

4 lengths x 2 outcomes = 8 quadratic tests, so Holm-adjusted p is reported
alongside raw p. The inter-seed quadratic was pre-specified and is also reported
unadjusted in connector_length_models.py.
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.abspath(os.path.join(HERE, os.pardir, "outputs"))

PAE_CUTOFF, CONTACTS_CUTOFF = 10, 26


def _logistic(z):
    out = np.empty_like(z); pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos]); out[~pos] = ez / (1.0 + ez)
    return out


def glm(X, y, it=200, tol=1e-11):
    X = np.asarray(X, float); y = np.asarray(y, float)
    n, k = X.shape; b = np.zeros(k)
    for _ in range(it):
        eta = X @ b; p = _logistic(eta)
        v = np.clip(p * (1 - p), 1e-10, None)
        z = eta + (y - p) / v
        nb = np.linalg.solve(X.T @ (v[:, None] * X), X.T @ (v * z))
        if np.max(np.abs(nb - b)) < tol:
            b = nb; break
        b = nb
    eta = X @ b; p = _logistic(eta)
    v = np.clip(p * (1 - p), 1e-10, None)
    pc = np.clip(p, 1e-12, 1 - 1e-12)
    ll = float(np.sum(y * np.log(pc) + (1 - y) * np.log(1 - pc)))
    return b, X.T @ (v[:, None] * X), p, ll


def cr1(X, y, p, g, XtWX):
    X = np.asarray(X, float); n, k = X.shape
    u = (y - p)[:, None] * X
    bread = np.linalg.pinv(XtWX); meat = np.zeros((k, k))
    gs = pd.Series(g)
    for _, idx in gs.groupby(gs).groups.items():
        s = u[gs.index.get_indexer(idx)].sum(axis=0); meat += np.outer(s, s)
    G = gs.nunique(); c = (G / (G - 1.0)) * ((n - 1.0) / (n - k))
    return bread @ (c * meat) @ bread, G


def fit(X, y, g):
    b, XtWX, p, ll = glm(X, y)
    V, G = cr1(X, y, p, g, XtWX)
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    return b, se, 2 * stats.norm.sf(np.abs(b / se)), ll, G


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); n = len(ps)
    adj = np.empty(n); run = 0.0
    for i, j in enumerate(o):
        run = max(run, (n - i) * ps[j]); adj[j] = min(run, 1.0)
    return adj


m = pd.read_csv(os.path.join(OUT_DIR, "connector_length_results.csv"),
                low_memory=False)
m["comp_pass"] = ((m.pae_interaction < PAE_CUTOFF) &
                  (m.total_contacts >= CONTACTS_CUTOFF)).astype(int)

LENGTHS = [("n_built_interseed", "Inter-seed connector"),
           ("n_built_nterm", "N-terminal extension"),
           ("n_built_cterm", "C-terminal extension"),
           ("n_built_total", "Total built residues")]
OUTCOMES = [("comp_pass", "computational", m.comp_pass.notna()),
            ("active", "enrichment", m.active.notna())]

rows = []
for ocol, oname, ok in OUTCOMES:
    yv = m.loc[ok, ocol].values.astype(float)
    gv = m.loc[ok, "new_backbone_name"].values
    for lcol, llab in LENGTHS:
        Lv = m.loc[ok, lcol].values.astype(float)
        Lc = Lv - Lv.mean()
        one = np.ones(len(Lv))

        bl, sel, pl, lll, G = fit(np.column_stack([one, Lc]), yv, gv)
        bq, seq, pq, llq, _ = fit(np.column_stack([one, Lc, Lc ** 2]), yv, gv)
        lr = 2 * (llq - lll)

        vert = Lv.mean() - bq[1] / (2 * bq[2]) if bq[2] != 0 else np.nan
        inrange = Lv.min() <= vert <= Lv.max()
        if pq[2] >= 0.05:
            shape = "no curvature"
        elif bq[2] < 0:
            shape = "MAXIMUM at %.1f" % vert if inrange else "concave, vertex outside range"
        else:
            shape = "minimum at %.1f" % vert if inrange else "convex, vertex outside range"

        rows.append(dict(
            outcome=oname, length=lcol, length_label=llab, n=len(yv), n_clusters=G,
            n_positive=int(yv.sum()),
            beta_linear=bl[1], p_linear=pl[1],
            beta_L=bq[1], p_L=pq[1], beta_L2=bq[2], p_L2=pq[2],
            lr_chi2=lr, lr_p=stats.chi2.sf(lr, 1),
            # NB: not named `shape` - that collides with the pandas .shape attribute
            vertex=vert, vertex_in_range=bool(inrange), shape_class=shape))

S = pd.DataFrame(rows)
for oname in ("computational", "enrichment"):
    sel = S.outcome == oname
    S.loc[sel, "p_linear_holm"] = holm(S.loc[sel, "p_linear"].values)
    S.loc[sel, "p_L2_holm"] = holm(S.loc[sel, "p_L2"].values)

pd.set_option("display.width", 200)
for oname, title in [("computational", "COMPUTATIONAL SUCCESS (ipAE < 10 AND contacts >= 26)"),
                     ("enrichment", "ENRICHMENT (Enrichment_S2 > 4)")]:
    s = S[S.outcome == oname]
    print("=" * 112)
    print(title + "   n = %d, %d clusters, %d positive"
          % (s.n.iloc[0], s.n_clusters.iloc[0], s.n_positive.iloc[0]))
    print("=" * 112)
    print("%-22s %10s %9s %9s   %10s %9s %9s   %s"
          % ("length", "beta_lin", "p_lin", "p_lin_H", "beta_L2", "p_L2", "p_L2_H", "shape"))
    for _, r in s.iterrows():
        print("%-22s %+10.5f %9.4g %9.4g   %+10.5f %9.4g %9.4g   %s"
              % (r.length_label, r.beta_linear, r.p_linear, r.p_linear_holm,
                 r.beta_L2, r.p_L2, r.p_L2_holm, r["shape_class"]))
    print()

# quintile rates, so the shape is visible in the raw data
print("=" * 112)
print("Equal-n quintile rates (%)   [computational | enrichment]")
print("=" * 112)
qrows = []
for lcol, llab in LENGTHS:
    q = pd.qcut(m[lcol], 5)
    cr, er, ns = [], [], []
    for b, g in m.groupby(q, observed=True):
        cr.append(100 * g.comp_pass.mean())
        er.append(100 * g.active.mean())
        ns.append(len(g))
        qrows.append(dict(length=lcol, length_label=llab, quintile=str(b),
                          n_designs=len(g), n_backbones=g.new_backbone_name.nunique(),
                          comp_pass_rate=g.comp_pass.mean(),
                          active_rate=g.active.mean(),
                          n_active=int(g.active.sum())))
    print("  %-22s comp %s" % (llab, "  ".join("%5.1f" % v for v in cr)))
    print("  %-22s enr  %s" % ("", "  ".join("%5.2f" % v for v in er)))
S.to_csv(os.path.join(OUT_DIR, "connector_length_sweep_stats.csv"), index=False)
pd.DataFrame(qrows).to_csv(
    os.path.join(OUT_DIR, "connector_length_sweep_quintiles.csv"), index=False)
print()
print("wrote connector_length_sweep_stats.csv")
print("wrote connector_length_sweep_quintiles.csv")
