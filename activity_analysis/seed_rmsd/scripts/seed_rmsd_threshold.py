#!/usr/bin/env python3
"""Seed-RMSD bounds at each enrichment cutoff.

The median, 95th percentile and maximum seed backbone RMSD among the designs
passing each candidate activity cutoff, together with the smallest one-decimal
bound that still covers every design in the set.

Seed backbone RMSD is `RMSD_NonDesignable` in library_data.csv: backbone
(N, CA, C) RMSD of the non-designable (seed) residues of chain A between the
RFdiffusion backbone - the originally docked seed positions - and the AF2
initial-guess model.

ER = log2(post-selection frequency / input frequency), so ER > 1 is a two-fold
linear enrichment (46 designs) and a linear ratio > 1 is ER > 0 (63 designs).
All cutoffs are tabulated; ER > 2 is the primary activity label.
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir, os.pardir))
LIB = os.path.join(REPO, "library_analysis", "library_data.csv")

df = pd.read_csv(LIB, low_memory=False)
d = df[df.Sequence_ID.notna() & df.RMSD_NonDesignable.notna()].copy()
print("designs with NGS data and a seed RMSD: %d" % len(d))
print()

CUTS = [
    ("log2 ER > 0   (linear ratio > 1)", d.Log2_Enrichment_S2 > 0),
    ("log2 ER > 1   (linear ratio > 2)", d.Log2_Enrichment_S2 > 1),
    ("log2 ER > 2   (linear ratio > 4)  <- primary label", d.Log2_Enrichment_S2 > 2),
    ("all designs", pd.Series(True, index=d.index)),
]

print("%-46s %5s %8s %8s %8s %8s" % ("cutoff", "n", "median", "q95", "max", "ceil"))
rows = []
for lab, mask in CUTS:
    s = d.loc[mask, "RMSD_NonDesignable"]
    mx = s.max()
    # the smallest 1-decimal value that still bounds every design, as "< X"
    ceil1 = np.ceil(mx * 10) / 10
    print("%-46s %5d %8.3f %8.3f %8.3f %8.1f"
          % (lab, len(s), s.median(), s.quantile(0.95), mx, ceil1))
    rows.append(dict(cutoff=lab, n=len(s), median=s.median(),
                     q95=s.quantile(0.95), max=mx, bound_1dp=ceil1))

print()
print("Does '< 3.3 A' hold at each cutoff?")
for lab, mask in CUTS:
    s = d.loc[mask, "RMSD_NonDesignable"]
    n_over = int((s >= 3.3).sum())
    print("   %-46s max %6.3f   designs >= 3.3 A: %d" % (lab, s.max(), n_over))

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   os.pardir, "outputs", "seed_rmsd_by_cutoff.csv")
pd.DataFrame(rows).to_csv(OUT, index=False)
print()
print("wrote %s" % OUT)
