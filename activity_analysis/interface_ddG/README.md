# interface_ddG

Predicted mutational cost by interface class, over the DB2 deep mutational scan.

| Script | Produces |
|---|---|
| `ddG_by_contact_class.py` | `ddG_by_contact_class_stats.csv`, `ddG_by_contact_class.png`, `ddG_by_contact_class_white.png` |

Mutations are grouped by where the position sits on the binder - non-interface,
interface, or interface **and** seed - and the distributions compared with a
two-sided Mann-Whitney U test against the non-interface baseline.

Interface class is parsed from `DB2_RelE.pdb`: a position is interface if any of
its atoms lies within `INTERFACE_CUTOFF_A` of any atom of the other chain. Seed
positions are fixed by the design, residues 16-22 and 42-48.

The ddG values are PottsMPNN predictions, not measurements, on the model's own
scale.

Everything upstream is taken verbatim from
`DMS_analysis/dms_potts_analysis.ipynb` (cells 4, 6, 8, 22, 24).
