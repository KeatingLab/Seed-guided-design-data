#!/usr/bin/env python3
"""Predicted |ddG_bind| by interface class, over the DB2 deep mutational scan.

Mutations are grouped by where the position sits on the binder - non-interface,
interface, or interface AND seed - and the distributions compared with a
two-sided Mann-Whitney U test against the non-interface baseline.

The interface class comes from parsing DB2_RelE.pdb: a position is "interface"
if any of its atoms is within INTERFACE_CUTOFF_A of any atom of the other chain.
Seed positions are fixed by the design (residues 16-22 and 42-48). ddG values
are PottsMPNN predictions, not measurements, on the model's own scale, which the
y-axis label states.

Everything upstream is verbatim from DMS_analysis/dms_potts_analysis.ipynb
(cells 4, 6, 8, 22, 24).
"""
import os
import re
from collections import defaultdict

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
SECTIONS = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir))
REPO = os.path.abspath(os.path.join(SECTIONS, os.pardir))

DMS = os.path.join(REPO, "DMS_analysis") + os.sep
OUT_DIR = os.path.join(SECTIONS, "interface_ddG", "outputs")

# ── rcParams, verbatim from dms_potts_analysis.ipynb cell 2 ────────────────
mpl.rcParams.update({
    'font.family':         'sans-serif',
    'font.size':           11,
    'axes.linewidth':      1.2,
    'xtick.major.width':   1.2,
    'ytick.major.width':   1.2,
    'xtick.major.size':    5,
    'ytick.major.size':    5,
    'axes.spines.top':     False,
    'axes.spines.right':   False,
    'figure.dpi':          300,
})

# The original y-label '|ddG| (a.u.)' is plain text drawn with fontweight='bold'.
# The relabelled version needs mathtext for the subscript, and mathtext ignores
# fontweight - so without this the symbol would render light next to a bold
# '(a.u.)'. 'bf' gives upright bold, which is what the original plain-text
# label looked like.
mpl.rcParams['mathtext.default'] = 'bf'
mpl.rcParams['mathtext.fontset'] = 'dejavusans'

# ── configuration, verbatim from cell 4 ────────────────────────────────────
DMS_FILE = DMS + 'db2_dms_results_flexible_smart_300bp.csv'
POTTS_FILE = DMS + 'potts_ft_DB2_RelE_minus_db2_only.csv'
PDB_FILE = DMS + 'DB2_RelE.pdb'

SELECTED_MODEL = 'potts_ft_bound_minus_unbound'
selected_model_col = 'potts_ddG_%s' % SELECTED_MODEL

DB2_SEQUENCE = "SALEKALEELKKEFEGYDVRVITREQLTPEEIEALERLRELAWKAADGEEVDEEEARRLVERLKEALARIYAK"
ENRICHMENT_FLOOR = -15
SEED_POSITIONS = set(range(16, 23)) | set(range(42, 49))
INTERFACE_CUTOFF_A = 4.0


# ── cell 6: merge DMS and Potts ────────────────────────────────────────────
def parse_dms_variant(variant_id):
    if variant_id == 'DB2_DMS_WT':
        return None, None, None, True
    m = re.search(r'DB2_DMS_(\d+)([A-Z])([A-Z])', variant_id)
    if m:
        return int(m.group(1)), m.group(2), m.group(3), False
    return None, None, None, False


def extract_mutation_from_sequences(mutant_seq, wildtype_seq):
    m_parts, w_parts = mutant_seq.split(':'), wildtype_seq.split(':')
    if len(m_parts) != 2 or len(w_parts) != 2:
        return None, None, None
    m_db2, w_db2 = m_parts[0], w_parts[0]
    if len(m_db2) != len(w_db2):
        return None, None, None
    diffs = [(i + 1, w, m) for i, (m, w) in enumerate(zip(m_db2, w_db2)) if m != w]
    return diffs[0] if len(diffs) == 1 else (None, None, None)


dms_df = pd.read_csv(DMS_FILE)
print("Loaded DMS:    %5d rows" % len(dms_df))

dms_parsed = dms_df['variant_id'].apply(
    lambda x: pd.Series(parse_dms_variant(x),
                        index=['position', 'wildtype', 'mutant', 'is_wildtype']))
dms_df = pd.concat([dms_df, dms_parsed], axis=1)
dms_df['merge_key'] = dms_df.apply(
    lambda r: "%d_%s%s" % (int(r['position']), r['wildtype'], r['mutant'])
    if pd.notna(r['position']) else 'wildtype', axis=1)

potts_df = pd.read_csv(POTTS_FILE)
print("Loaded Potts:  %5d rows" % len(potts_df))

potts_parsed = potts_df.apply(
    lambda r: pd.Series(extract_mutation_from_sequences(r['mutant'], r['wildtype']),
                        index=['position', 'wt_aa', 'mut_aa']), axis=1)
potts_df = pd.concat([potts_df, potts_parsed], axis=1)
potts_df = potts_df[potts_df['position'].notna()].copy()
potts_df['merge_key'] = potts_df.apply(
    lambda r: "%d_%s%s" % (int(r['position']), r['wt_aa'], r['mut_aa']), axis=1)

df = dms_df.merge(
    potts_df[['merge_key', 'ddG_pred']].rename(columns={'ddG_pred': selected_model_col}),
    on='merge_key', how='left')
mask_wt = df['is_wildtype'] | (df['wildtype'] == df['mutant'])
df.loc[mask_wt, selected_model_col] = 0.0
df['log2_enrichment'] = df['log2_enrichment'].clip(lower=ENRICHMENT_FLOOR)
print("Merged: %d rows" % len(df))

# ── cell 8: derived per-mutation columns ───────────────────────────────────
wt_er = (df[df['wildtype'] == df['mutant']]
         .set_index('position')['log2_enrichment'].to_dict())
if not wt_er and df['is_wildtype'].any():
    global_er = df.loc[df['is_wildtype'], 'log2_enrichment'].iloc[0]
    wt_er = {pos: global_er for pos in range(1, len(DB2_SEQUENCE) + 1)}
elif df['is_wildtype'].any():
    global_er = df.loc[df['is_wildtype'], 'log2_enrichment'].iloc[0]
    for pos in range(1, len(DB2_SEQUENCE) + 1):
        wt_er.setdefault(pos, global_er)

non_wt = df[(df['wildtype'] != df['mutant']) & df['position'].notna()].copy()
non_wt['position_int'] = non_wt['position'].astype(int)
non_wt['abs_delta_er'] = (non_wt['log2_enrichment'] - non_wt['position'].map(wt_er)).abs()
non_wt['abs_ddg'] = non_wt[selected_model_col].abs()
print("Real mutations: %d   |ddG| median=%.3f"
      % (len(non_wt), non_wt['abs_ddg'].median()))


# ── cell 22: interface positions from the PDB ──────────────────────────────
def parse_pdb(filepath):
    atoms = []
    with open(filepath) as f:
        for line in f:
            if line.startswith("ATOM"):
                atoms.append({
                    'name': line[12:16].strip(),
                    'chain': line[21],
                    'resid': int(line[22:26]),
                    'x': float(line[30:38]),
                    'y': float(line[38:46]),
                    'z': float(line[46:54]),
                })
    return atoms


def chain_atoms_by_res(atoms, chain):
    out = defaultdict(list)
    for a in atoms:
        if a['chain'] == chain:
            out[a['resid']].append(np.array([a['x'], a['y'], a['z']]))
    return out


atoms = parse_pdb(PDB_FILE)
a_all = chain_atoms_by_res(atoms, 'A')
b_all = chain_atoms_by_res(atoms, 'B')

interface_positions = set()
for res_a, coords_a in a_all.items():
    found = False
    for res_b, coords_b in b_all.items():
        for ca in coords_a:
            for cb in coords_b:
                if np.linalg.norm(ca - cb) <= INTERFACE_CUTOFF_A:
                    interface_positions.add(res_a)
                    found = True
                    break
            if found: break
        if found: break

interface_seed_positions = interface_positions & SEED_POSITIONS
print("Interface n=%d   Interface n Seed n=%d"
      % (len(interface_positions), len(interface_seed_positions)))


# ── cell 24: grouping, styling, significance ───────────────────────────────
all_data = df.dropna(subset=['position']).copy()
all_data['position_int'] = all_data['position'].astype(int)

pos_raw_r = {}
for pos in sorted(all_data['position_int'].unique()):
    pos_data = (all_data[all_data['position_int'] == pos]
                [['log2_enrichment', selected_model_col]].dropna())
    if len(pos_data) > 2:
        r, _ = stats.spearmanr(pos_data['log2_enrichment'], pos_data[selected_model_col])
        pos_raw_r[pos] = r

all_pos_set = set(pos_raw_r.keys())

group_defs = {
    'Non-\nInterface': sorted(all_pos_set - interface_positions),
    'Interface':       sorted(all_pos_set & interface_positions),
    'Interface\nSeed': sorted(all_pos_set & interface_seed_positions),
}
colors = ['lavender', 'slateblue', 'darkmagenta']
labels = list(group_defs.keys())
label_idx = {label: i for i, label in enumerate(labels)}

group_abs_der, group_abs_ddg, group_raw_r = {}, {}, {}
for label, positions in group_defs.items():
    pos_set = set(positions)
    mask = non_wt['position_int'].isin(pos_set)
    group_abs_der[label] = non_wt.loc[mask, 'abs_delta_er'].dropna().values
    group_abs_ddg[label] = non_wt.loc[mask, 'abs_ddg'].dropna().values
    group_raw_r[label] = np.array([pos_raw_r[p] for p in positions if p in pos_raw_r])

non_wt_grouped = pd.concat([
    non_wt[non_wt['position_int'].isin(set(positions))].assign(group=label)
    for label, positions in group_defs.items()
], ignore_index=True)


def sig_label(p):
    if p < 0.001: return '***'
    if p < 0.01:  return '**'
    if p < 0.05:  return '*'
    return 'n.s.'


def add_sig_brackets(ax, data_dict, labels, negate=False):
    """Two-sided Mann-Whitney brackets vs the Non-Interface baseline."""
    pairs = [
        (label_idx['Non-\nInterface'], label_idx['Interface']),
        (label_idx['Non-\nInterface'], label_idx['Interface\nSeed']),
    ]

    sig_pairs = []
    for i, j in pairs:
        if len(data_dict[labels[i]]) < 2 or len(data_dict[labels[j]]) < 2:
            continue
        a, b = data_dict[labels[i]], data_dict[labels[j]]
        if negate: a, b = -a, -b
        _, p = stats.mannwhitneyu(a, b, alternative='two-sided')
        if p < 0.05:
            sig_pairs.append((i, j, p))
    if not sig_pairs:
        return

    sig_pairs.sort(key=lambda x: x[1] - x[0])
    layers = []
    for i, j, p in sig_pairs:
        for layer in layers:
            if all(j <= li or i >= lj for li, lj, _ in layer):
                layer.append((i, j, p)); break
        else:
            layers.append([(i, j, p)])

    y_max  = ax.get_ylim()[1]
    y_base = y_max * 1.04
    y_step = y_max * 0.2
    tick_h = y_step * 0.25
    inset  = 0.05
    for layer_i, layer in enumerate(layers):
        y_b = y_base + layer_i * y_step
        for i, j, p in layer:
            ax.plot([i + inset, i + inset, j - inset, j - inset],
                    [y_b - tick_h, y_b, y_b, y_b - tick_h],
                    color='#333', lw=1, zorder=5)
            ax.text((i + j) / 2, y_b + tick_h * 0.5, sig_label(p),
                    ha='center', va='bottom', fontsize=16,
                    fontweight='bold', color='#333')
    ax.set_ylim(ax.get_ylim()[0], y_base + len(layers) * y_step)


box_kws = dict(
    showfliers=False, width=0.5, linewidth=1.2,
    boxprops=dict(edgecolor='black', linewidth=1.2),
    medianprops=dict(color='black', linewidth=2),
    whiskerprops=dict(color='black', linewidth=1.2),
    capprops=dict(color='black', linewidth=1.2),
)
palette = dict(zip(labels, colors))

# ── the panel, at its original physical size ───────────────────────────────
# In the 3-panel figure: figsize (18, 5), wspace 0.45
#   total width = 3*w + 2*0.45*w = 4.9*w  ->  w = 18/4.9 = 3.673 in
#   default subplot margins give axes height = 5*(0.88 - 0.11) = 3.85 in
AXES_W, AXES_H = 18.0 / 4.9, 5.0 * (0.88 - 0.11)
LEFT_IN, BOTTOM_IN, RIGHT_IN, TOP_IN = 1.00, 0.70, 0.18, 0.55
FIG_W = LEFT_IN + AXES_W + RIGHT_IN
FIG_H = BOTTOM_IN + AXES_H + TOP_IN

fig = plt.figure(figsize=(FIG_W, FIG_H))
ax2 = fig.add_axes([LEFT_IN / FIG_W, BOTTOM_IN / FIG_H,
                    AXES_W / FIG_W, AXES_H / FIG_H])

sns.boxplot(data=non_wt_grouped.dropna(subset=['abs_ddg']),
            x='group', y='abs_ddg', order=labels,
            palette=palette, **box_kws, ax=ax2)
sns.stripplot(data=non_wt_grouped.dropna(subset=['abs_ddg']),
              x='group', y='abs_ddg', order=labels,
              color='black', size=2, alpha=0.3, jitter=0.2, ax=ax2)
ax2.set_xlabel('')
# THE ONLY CHANGE: |ddG| -> |ddG_bind|, "bind" subscripted inside the bars
ax2.set_ylabel(r'Predicted $|\Delta\Delta G_{bind}|$ (a.u.)',
               fontsize=16, fontweight='bold')
ax2.set_xticklabels(labels, fontsize=16)
add_sig_brackets(ax2, group_abs_ddg, labels, negate=False)

plt.suptitle('Interface: any inter-chain contact ≤ %s Å' % INTERFACE_CUTOFF_A,
             fontsize=11, fontstyle='italic', y=1.02)

plt.savefig(os.path.join(OUT_DIR, "ddG_by_contact_class.png"),
            dpi=300, bbox_inches='tight', transparent=True)
plt.savefig(os.path.join(OUT_DIR, "ddG_by_contact_class_white.png"),
            dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print()
print("wrote ddG_by_contact_class.png        (transparent, as the original)")
print("wrote ddG_by_contact_class_white.png  (white background, for viewing)")

# ── the numbers behind the panel ───────────────────────────────────────────
rows = []
sem = lambda x: np.std(x, ddof=1) / np.sqrt(len(x))
for label in labels:
    d = group_abs_ddg[label]
    rows.append(dict(group=label.replace('\n', ' '),
                     n_positions=len(group_defs[label]), n_mutations=len(d),
                     median=np.median(d), mean=np.mean(d), sem=sem(d),
                     q1=np.percentile(d, 25), q3=np.percentile(d, 75)))
for a_label, b_label in [('Non-\nInterface', 'Interface'),
                         ('Non-\nInterface', 'Interface\nSeed')]:
    u, p = stats.mannwhitneyu(group_abs_ddg[a_label], group_abs_ddg[b_label],
                              alternative='two-sided')
    rows.append(dict(group='%s vs %s' % (a_label.replace('\n', ' '),
                                         b_label.replace('\n', ' ')),
                     mannwhitney_u=u, p_value=p, significance=sig_label(p)))
out = pd.DataFrame(rows)
out.to_csv(os.path.join(OUT_DIR, "ddG_by_contact_class_stats.csv"), index=False)
print("wrote ddG_by_contact_class_stats.csv")
print()
print(out.to_string(index=False))
