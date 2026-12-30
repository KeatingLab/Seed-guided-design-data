#!/usr/bin/env python3
"""Per-design and per-backbone connector lengths.

Built-residue lengths are derived from the RFdiffusion backbone definitions
(library_backbones/, 456 PDBs), NOT from predicted structures, using the
designable-residue convention of a run of >= 7 consecutive glycines, which
`identify_designable_residues` below applies.

That function appends only non-GLY residues to `non_designable_residues`, so a
glycine inside a seed (in a run < 7) lands in neither list. Seed blocks are
therefore defined as maximal spans containing no designable residue, which keeps
such a glycine inside its seed instead of splitting the seed in two. All 403
such positions across the 456 backbones fall inside seed blocks, never in a
connector, so connector lengths are unaffected.

Lengths are a property of the backbone, not of the sequence: all 1,402 designs
sit on 456 backbones and every design on a given backbone has identical lengths
(asserted below).

Success is reported under both definitions: the joint AF2-IG filter
(`pae_interaction` < 10 AND `total_contacts` >= 26, from
seed_vs_noseed_analysis/seed_vs_no_seed_analysis.ipynb cell 8), and the activity
label `Enrichment_S2` > 4.

Outputs, into the sibling outputs/ directory:
  connector_length_results.csv   per-design lengths and outcomes
  connector_length_backbone.csv  per-backbone aggregate
"""
import os

import numpy as np
import pandas as pd
from Bio.PDB import PDBParser

HERE = os.path.dirname(os.path.abspath(__file__))
SECTION = os.path.abspath(os.path.join(HERE, os.pardir))
SECTIONS = os.path.abspath(os.path.join(SECTION, os.pardir))
REPO = os.path.abspath(os.path.join(SECTIONS, os.pardir))

OUT_DIR = os.path.join(SECTION, "outputs")
BACKBONE_DIR = os.path.join(REPO, "library_backbones")
MASTER = os.path.join(SECTIONS, "features", "outputs", "master_features.csv")

PAE_CUTOFF = 10
CONTACTS_CUTOFF = 26
SPECIFIC_CONTACTS_CUTOFF = 3
GLY_RUN_MIN = 7

LABEL_COL = "active__ER_S2>4"
LABEL_TEXT = "ER > 2"

LENGTHS = [
    ("n_built_interseed", "Inter-seed connector"),
    ("n_built_nterm", "N-terminal extension"),
    ("n_built_cterm", "C-terminal extension"),
    ("n_built_total", "Total built residues"),
]


def identify_designable_residues(pdb_file):
    """Built (scaffold) and seed residues of chain A, by glycine run."""
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("protein", pdb_file)

    chain_a = structure[0]['A']

    designable_residues = []
    non_designable_residues = []

    glycine_run = 0
    for residue in chain_a:
        res_id = residue.get_id()[1]
        if residue.get_resname() == "GLY":
            glycine_run += 1
        else:
            if glycine_run >= GLY_RUN_MIN:
                designable_residues.extend(range(res_id - glycine_run, res_id))
            glycine_run = 0
            non_designable_residues.append(res_id)

    if glycine_run >= GLY_RUN_MIN:
        designable_residues.extend(range(res_id - glycine_run + 1, res_id + 1))

    designable_residues = sorted(set(designable_residues))
    non_designable_residues = sorted(set(non_designable_residues))
    return designable_residues, non_designable_residues


def chain_a_resids(pdb_file):
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("protein", pdb_file)
    return [r.get_id()[1] for r in structure[0]['A']]


def index_runs(flags):
    """Maximal runs of True in a boolean list -> [(start_idx, end_idx), ...]."""
    out = []
    for i, f in enumerate(flags):
        if not f:
            continue
        if out and i == out[-1][1] + 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return [tuple(r) for r in out]


def segment_backbone(pdb_file):
    """Built-residue counts for one backbone.

    Works in sequence-index space rather than raw residue numbers, so a gap in
    PDB numbering cannot shift a boundary.
    """
    desig, nondesig = identify_designable_residues(pdb_file)
    resids = chain_a_resids(pdb_file)
    L = len(resids)
    pos = {rid: i for i, rid in enumerate(resids)}

    is_d = [False] * L
    is_n = [False] * L
    for r in desig:
        if r in pos:
            is_d[pos[r]] = True
    for r in nondesig:
        if r in pos:
            is_n[pos[r]] = True

    blocks = [b for b in index_runs([not d for d in is_d])
              if any(is_n[i] for i in range(b[0], b[1] + 1))]

    rec = {
        "chain_a_length": L,
        "n_seed_blocks": len(blocks),
        "n_built_total": sum(is_d),
        "n_seed_total": sum(1 for i in range(L) if not is_d[i]),
        "designable_resids": " ".join(str(r) for r in desig),
        "nondesignable_resids": " ".join(str(r) for r in nondesig),
    }
    if len(blocks) == 2:
        (a0, a1), (b0, b1) = blocks
        rec.update({
            "n_built_nterm": sum(1 for i in range(0, a0) if is_d[i]),
            "n_built_interseed": sum(1 for i in range(a1 + 1, b0) if is_d[i]),
            "n_built_cterm": sum(1 for i in range(b1 + 1, L) if is_d[i]),
            "seed1_start": a0 + 1, "seed1_end": a1 + 1,
            "seed2_start": b0 + 1, "seed2_end": b1 + 1,
            "seed1_length": a1 - a0 + 1, "seed2_length": b1 - b0 + 1,
        })
    else:
        for k in ("n_built_nterm", "n_built_interseed", "n_built_cterm",
                  "seed1_start", "seed1_end", "seed2_start", "seed2_end",
                  "seed1_length", "seed2_length"):
            rec[k] = np.nan
    return rec


pdbs = sorted(f for f in os.listdir(BACKBONE_DIR) if f.endswith(".pdb"))
print("backbone PDBs: %d  (%s)" % (len(pdbs), BACKBONE_DIR))

recs = []
for f in pdbs:
    rec = segment_backbone(os.path.join(BACKBONE_DIR, f))
    rec["new_backbone_name"] = f[:-4]
    recs.append(rec)
bb = pd.DataFrame(recs)

n_bad = int((bb.n_seed_blocks != 2).sum())
print("segmented into exactly 2 seed blocks: %d / %d" % (len(bb) - n_bad, len(bb)))
if n_bad:
    print("  not 2 blocks (lengths left as NaN, not dropped):")
    for _, r in bb[bb.n_seed_blocks != 2].iterrows():
        print("    %s  n_blocks=%d" % (r.new_backbone_name, r.n_seed_blocks))

chk = (bb.n_built_nterm + bb.n_built_interseed + bb.n_built_cterm) - bb.n_built_total
print("nterm+interseed+cterm == n_built_total: %s" % bool((chk.dropna() == 0).all()))

df = pd.read_csv(MASTER, low_memory=False)
assert df.design.is_unique, "design column is not unique"
assert bb.new_backbone_name.is_unique, "backbone name is not unique"

missing_bb = sorted(set(df.new_backbone_name) - set(bb.new_backbone_name))
if missing_bb:
    print("WARNING: %d backbone names have no PDB" % len(missing_bb))

m = df.merge(bb, on="new_backbone_name", how="left", validate="many_to_one")
assert len(m) == len(df), "merge changed the row count"
n_assigned = int(m.n_built_interseed.notna().sum())
print("designs assigned connector lengths: %d / %d" % (n_assigned, len(m)))


def as_set(s):
    return set(int(x) for x in str(s).split()) if isinstance(s, str) and s.strip() else set()


same_d = sum(1 for _, r in m.iterrows()
             if as_set(r.designable_resids) == as_set(r.Designable_Residues))
same_n = sum(1 for _, r in m.iterrows()
             if as_set(r.nondesignable_resids) == as_set(r.NonDesignable_Residues))
print("PDB-derived designable set matches the table column:    %d / %d" % (same_d, len(m)))
print("PDB-derived non-designable set matches the table column: %d / %d" % (same_n, len(m)))

# num_designable_residues comes from a different script (calculate_ipae_designable.py
# on the AF3 outputs) and disagrees for some designs, so it is not used as a length.
if "num_designable_residues" in m.columns:
    d2 = (m.num_designable_residues - m.n_built_total).dropna()
    print("num_designable_residues - n_built_total: %d designs differ (max %+d)"
          % (int((d2 != 0).sum()), int(d2.abs().max()) if len(d2) else 0))

grp = m.groupby("new_backbone_name")[["n_built_nterm", "n_built_interseed",
                                      "n_built_cterm"]].nunique()
assert (grp <= 1).all().all(), "built lengths vary within a backbone"
print("built lengths constant within every backbone: True  (%d backbones, %d designs)"
      % (m.new_backbone_name.nunique(), len(m)))

m["comp_pass"] = ((m.pae_interaction < PAE_CUTOFF) &
                  (m.total_contacts >= CONTACTS_CUTOFF)).astype(int)
m["comp_pass_strict"] = (m.comp_pass.astype(bool) &
                         (m.specific_contacts >= SPECIFIC_CONTACTS_CUTOFF)).astype(int)
m["active"] = m[LABEL_COL]

print()
print("computational pass (ipAE < %d AND contacts >= %d): %d / %d  (%.1f%%)"
      % (PAE_CUTOFF, CONTACTS_CUTOFF, m.comp_pass.sum(), len(m), 100 * m.comp_pass.mean()))
print("  + active-site contacts >= %d:                   %d / %d  (%.1f%%)"
      % (SPECIFIC_CONTACTS_CUTOFF, m.comp_pass_strict.sum(), len(m),
         100 * m.comp_pass_strict.mean()))
print("active (%s): %d / %d  (%.2f%%)   [%d designs have no NGS data]"
      % (LABEL_TEXT, int(m.active.sum()), int(m.active.notna().sum()),
         100 * m.active.mean(), int(m.active.isna().sum())))

print()
for col, lab in LENGTHS:
    s = m[col].dropna()
    print("%-22s n=%d  min %d  q1 %d  median %d  q3 %d  max %d"
          % (lab, len(s), s.min(), s.quantile(.25), s.median(), s.quantile(.75), s.max()))

agg = m.groupby("new_backbone_name").agg(
    n_designs=("design", "size"),
    n_built_interseed=("n_built_interseed", "first"),
    n_built_nterm=("n_built_nterm", "first"),
    n_built_cterm=("n_built_cterm", "first"),
    n_built_total=("n_built_total", "first"),
    chain_a_length=("chain_a_length", "first"),
    mean_ipae=("pae_interaction", "mean"),
    mean_contacts=("total_contacts", "mean"),
    mean_specific_contacts=("specific_contacts", "mean"),
    comp_pass_rate=("comp_pass", "mean"),
    comp_pass_strict_rate=("comp_pass_strict", "mean"),
    n_comp_pass=("comp_pass", "sum"),
    n_active=("active", "sum"),
    n_with_ngs=("active", "count"),
).reset_index()
agg["any_comp_pass"] = (agg.n_comp_pass > 0).astype(int)
agg["any_active"] = (agg.n_active > 0).astype(int)

print()
print("backbones: %d   designs per backbone: min %d median %.0f max %d"
      % (len(agg), agg.n_designs.min(), agg.n_designs.median(), agg.n_designs.max()))
print("backbones with >=1 computational pass: %d / %d  (%.1f%%)"
      % (agg.any_comp_pass.sum(), len(agg), 100 * agg.any_comp_pass.mean()))
print("backbones with >=1 active design:      %d / %d  (%.1f%%)"
      % (agg.any_active.sum(), len(agg), 100 * agg.any_active.mean()))

keep = ["design", "new_backbone_name", "chain_a_length", "Protein_Length",
        "n_built_total", "n_built_nterm", "n_built_interseed", "n_built_cterm",
        "seed1_start", "seed1_end", "seed1_length",
        "seed2_start", "seed2_end", "seed2_length", "n_seed_blocks",
        "pae_interaction", "total_contacts", "specific_contacts",
        "comp_pass", "comp_pass_strict",
        "Enrichment_S2", "Log2_Enrichment_S2", "active"]
m[keep].to_csv(os.path.join(OUT_DIR, "connector_length_results.csv"), index=False)
print()
print("wrote connector_length_results.csv  (%d rows)" % len(m))

agg.to_csv(os.path.join(OUT_DIR, "connector_length_backbone.csv"), index=False)
print("wrote connector_length_backbone.csv  (%d rows)" % len(agg))
