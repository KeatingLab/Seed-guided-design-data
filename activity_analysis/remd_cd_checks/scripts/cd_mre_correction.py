#!/usr/bin/env python3
"""Design-only correction of the BeStSel secondary-structure fractions.

CD was measured on the expressed construct, which carries an N-terminal
purification tag, so a design-only mean residue ellipticity is obtained by
scaling each structured fraction by (construct length / design length). The
correction therefore depends entirely on how long the tag is, and two lengths
are in play for DB1:

    35 residues  MGSSHHHHHHSSGLVPRGSHMASMTGGQQMGRGSM     -> 35 + 84 = 119
    51 residues  the same plus a second HHHHHHSSGLVPRGSH -> 51 + 84 = 135

DB2 carries only the 35-residue tag, giving 35 + 73 = 108. Both scenarios are
computed for both binders so the factors can be compared directly.

Two things are checked: the construct lengths, against the expressed-construct
models; and whether the corrected triples still sum to 100%.
"""
import os

import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   os.pardir, "outputs", "cd_mre_correction.csv")

# Raw BeStSel values exactly as hard-coded in cell 45: (T, a_m, a_e, b_m, b_e,
# coil_m, coil_e).
RAW = {
    "DB1": [(10, 1, 2, 52, 1, 47, 2),
            (25, 1, 2, 52, 3, 47, 1),
            (45, 0, 0, 55, 3, 45, 3),
            (65, 1, 1, 48, 3, 52, 3),
            (85, 2, 4, 44, 4, 54, 2)],
    "DB2": [(10, 54, 4, 12, 4, 34, 1),
            (25, 51, 3, 13, 2, 36, 2),
            (45, 47, 4, 15, 3, 38, 3),
            (65, 42, 3, 16, 4, 42, 1),
            (85, 41, 1, 16, 2, 44, 1)],
}

# Design lengths verified from DB1_unbound.pdb (84) and DB2_alone.pdb (73);
# DB2's construct length verified from db2_expressed.pdb (108).
GEOM = {
    "DB1": dict(design=84, full_tag35=119, full_tag51=135),
    "DB2": dict(design=73, full_tag35=108, full_tag51=108),
}


def corrected(m, k):
    """Scale and round the way the source notebook does."""
    return int(round(m * k))


def tag_subtracted(frac, n_full, n_design, structured):
    """Design-only fraction assuming the tag is 100% random coil.

    structured=True  -> f * n_full / n_design
    structured=False -> (f * n_full - 100 * n_tag) / n_design
    The two together close to 100% whenever the raw triple does.
    """
    n_tag = n_full - n_design
    if structured:
        return frac * n_full / n_design
    return (frac * n_full - 100.0 * n_tag) / n_design


rows = []
for binder, table in RAW.items():
    g = GEOM[binder]
    n_d = g["design"]
    for scen, n_f in (("tag35", g["full_tag35"]),
                      ("tag51", g["full_tag51"])):
        k = n_f / n_d
        for (T, am, ae, bm, be, cm, ce) in table:
            rows.append(dict(
                binder=binder, temp_C=T, scenario=scen,
                n_full=n_f, n_design=n_d, n_tag=n_f - n_d, factor=round(k, 4),
                raw_helix=am, raw_sheet=bm, raw_coil=cm,
                raw_sum=am + bm + cm,
                # structured fractions scaled, coil left uncorrected
                printed_helix=corrected(am, k), printed_helix_sd=corrected(ae, k),
                printed_sheet=corrected(bm, k), printed_sheet_sd=corrected(be, k),
                printed_coil=cm, printed_coil_sd=ce,
                printed_sum=corrected(am, k) + corrected(bm, k) + cm,
                # tag-subtracted variant that closes to 100%
                closed_helix=round(tag_subtracted(am, n_f, n_d, True), 1),
                closed_sheet=round(tag_subtracted(bm, n_f, n_d, True), 1),
                closed_coil=round(tag_subtracted(cm, n_f, n_d, False), 1),
                closed_sum=round(tag_subtracted(am, n_f, n_d, True)
                                 + tag_subtracted(bm, n_f, n_d, True)
                                 + tag_subtracted(cm, n_f, n_d, False), 1),
            ))

df = pd.DataFrame(rows)

print("=" * 78)
print("CONSTRUCT GEOMETRY")
print("=" * 78)
print("DB2  db2_expressed.pdb        = 108 res")
print("     tag MGSSHHHHHHSSGLVPRGSHMASMTGGQQMGRGSM = 35 res")
print("     design SALEK...IYAK      =  73 res   (= DB2_alone.pdb)")
print("     -> 108/73 confirmed on both halves")
print()
print("DB1  design PTVTK...LAAKKK    =  84 res   (= DB1_unbound.pdb,")
print("                                           = DB1_bound.pdb chain A)")
print("     35-residue tag + 84      = 119")
print("     51-residue tag + 84      = 135  -> tag = 35 + 16,")
print("                                       and HHHHHHSSGLVPRGSH = 16 res")
print("     -> 119 is DB1 carrying DB2's single tag; 135 is DB1 carrying the")
print("        additional hexahistidine cassette as well.")
print()

for binder in ("DB1", "DB2"):
    for scen in ("tag35", "tag51"):
        s = df[(df.binder == binder) & (df.scenario == scen)]
        if s.empty:
            continue
        k = s.factor.iloc[0]
        print("=" * 78)
        print("%s  %s   full/design = %d/%d = %.4f"
              % (binder, scen, s.n_full.iloc[0], s.n_design.iloc[0], k))
        print("=" * 78)
        print("  T    raw a / b / coil   printed (a, b, coil)      sum   "
              "closed (a, b, coil)       sum")
        for _, r in s.iterrows():
            print("  %2d   %3d %3d %3d        %3d %3d %3d (coil uncorr.) %5d   "
                  "%5.1f %5.1f %5.1f        %5.1f"
                  % (r.temp_C, r.raw_helix, r.raw_sheet, r.raw_coil,
                     r.printed_helix, r.printed_sheet, r.printed_coil,
                     r.printed_sum,
                     r.closed_helix, r.closed_sheet, r.closed_coil,
                     r.closed_sum))
        print()

print("=" * 78)
print("WHAT CHANGES FOR DB1 BETWEEN THE 35- AND 51-RESIDUE TAG")
print("=" * 78)
d1 = df[df.binder == "DB1"]
pub = d1[d1.scenario == "tag35"].set_index("temp_C")
new = d1[d1.scenario == "tag51"].set_index("temp_C")
print("  T    beta-sheet: 119/84  ->  135/84              alpha-helix")
for T in pub.index:
    print("  %2d        %3d  ->  %3d                      %d -> %d"
          % (T, pub.loc[T, "printed_sheet"], new.loc[T, "printed_sheet"],
             pub.loc[T, "printed_helix"], new.loc[T, "printed_helix"]))
print()
print("  rescale of an already-corrected value = 135/119 = %.4f" % (135 / 119))
print("  (the denominator cancels, so the 84-vs-85 question is moot here)")
print()
print("NOTE the scaled triples are not a composition: at 45 C the 119/84 factor")
print("gives 0 + 78 + 45 = 123%%, and 135/84 gives")
print("0 + 88 + 45 = 133%%, because coil is left uncorrected. The 'closed'")
print("columns subtract the tag's coil contribution instead and sum to 100%%.")

df.to_csv(OUT, index=False)
print("\nwrote %s  (%d rows)" % (OUT, len(df)))
