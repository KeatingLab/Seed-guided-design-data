#!/usr/bin/env python3
"""Reconcile the REMD cluster populations with the per-frame record.

The six k-means cluster populations sum to 9,000 while the trajectory supplies
10,000 strided frames, so one of the two numbers has to give. This recomputes
the counts and the mean helicities from remd_helicity_per_frame.csv and reports
each cluster as a fraction of both candidate denominators.

The 10,000 strided frames are every fifth frame of a 50,000-frame, 500 ns
trajectory. The first 1,000 strided frames (raw frames 0-4,995) carry
cluster = -1: they are equilibration and were not clustered, which leaves the
9,000 that the clustering actually partitioned.
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SECTIONS = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir))
SRC = os.path.join(SECTIONS, "input_data", "remd", "remd_helicity_per_frame.csv")
OUT = os.path.join(HERE, os.pardir, "outputs", "remd_frame_audit.csv")

# The cluster populations as reported, clusters 1-6.
REPORTED = {1: 855, 2: 902, 3: 1634, 4: 2428, 5: 1130, 6: 2051}

df = pd.read_csv(SRC)
print("source      :", SRC)
print("rows        :", len(df))
print("frame col   : min %d, max %d, step %s"
      % (df.frame.min(), df.frame.max(),
         sorted(set(np.diff(df.frame.values)))))
print("cluster vals:", sorted(df.cluster.unique()))
print()

n_total = len(df)
n_burn = int((df.cluster == -1).sum())
n_clust = int((df.cluster >= 0).sum())
print("STRIDED FRAME ACCOUNTING")
print("  strided frames written      : %d" % n_total)
print("  cluster == -1 (burn-in)      : %d   (raw frames %d-%d)"
      % (n_burn, df.loc[df.cluster == -1, "frame"].min(),
         df.loc[df.cluster == -1, "frame"].max()))
print("  cluster >=  0 (clustered)    : %d   (raw frames %d-%d)"
      % (n_clust, df.loc[df.cluster >= 0, "frame"].min(),
         df.loc[df.cluster >= 0, "frame"].max()))
print("  burn-in in RAW frames        : %d" % (n_burn * 5))
print()

rows = []
print("PER-CLUSTER COUNTS AND HELICITY (clustered frames only)")
print("%9s %7s %8s %8s %9s %9s %9s %8s"
      % ("cluster", "n", "pct/9000", "pct/10000", "helic_full",
         "helic_nterm", "helic_core", "reported"))
sub = df[df.cluster >= 0]
for cl in sorted(sub.cluster.unique()):
    g = sub[sub.cluster == cl]
    n = len(g)
    lab = int(cl) + 1
    rows.append(dict(
        cluster=lab, n_frames=n,
        pct_of_9000=100.0 * n / n_clust,
        pct_of_10000=100.0 * n / n_total,
        helicity_full_mean=g.helicity_full.mean(),
        helicity_full_sd=g.helicity_full.std(ddof=1),
        helicity_nterm_mean=g.helicity_nterm.mean(),
        helicity_core_mean=g.helicity_core.mean(),
        reported_n=REPORTED.get(lab),
        matches_reported=(REPORTED.get(lab) == n),
    ))
    print("%9d %7d %7.2f%% %8.2f%% %9.2f %9.2f %9.2f %8s"
          % (lab, n, 100.0 * n / n_clust, 100.0 * n / n_total,
             g.helicity_full.mean(), g.helicity_nterm.mean(),
             g.helicity_core.mean(), REPORTED.get(lab)))

out = pd.DataFrame(rows)
print()
print("sum of cluster counts        : %d" % out.n_frames.sum())
print("sum of reported counts       : %d" % sum(REPORTED.values()))
print("every count matches report   : %s" % bool(out.matches_reported.all()))
print()

# Weighted helicity under each candidate denominator.
w9 = np.average(out.helicity_full_mean, weights=out.n_frames)
print("WEIGHTED MEAN HELICITY (helicity_full)")
print("  over the 9,000 clustered frames, cluster-weighted : %.2f%%" % w9)
print("  plain mean over the same 9,000 frames             : %.2f%%"
      % sub.helicity_full.mean())
print("  plain mean over all 10,000 strided frames         : %.2f%%"
      % df.helicity_full.mean())
print("  plain mean over the 1,000 burn-in frames          : %.2f%%"
      % df.loc[df.cluster == -1, "helicity_full"].mean())
print()
print("CLUSTER 1 SHARE VERSUS THE REST")
c1 = out.loc[out.cluster == 1, "n_frames"].iloc[0]
rest = int(out.n_frames.sum() - c1)
print("  Cluster 1  : %d/%d = %.1f%%  (vs /10000 = %.1f%%)"
      % (c1, n_clust, 100.0 * c1 / n_clust, 100.0 * c1 / n_total))
print("  Clusters 2-6: %d/%d = %.1f%%  (vs /10000 = %.1f%%)"
      % (rest, n_clust, 100.0 * rest / n_clust, 100.0 * rest / n_total))

out.to_csv(OUT, index=False)
print("\nwrote %s" % OUT)
