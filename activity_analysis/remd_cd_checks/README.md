# remd_cd_checks

Two consistency checks on the biophysical characterisation of DB1 and DB2.

| Script | What it produces |
|---|---|
| `remd_frame_audit.py` | `remd_frame_audit.csv` |
| `cd_mre_correction.py` | `cd_mre_correction.csv` |

## REMD frame accounting

The six k-means cluster populations sum to 9,000 while the trajectory supplies
10,000 strided frames. The strided frames are every fifth frame of a
50,000-frame, 500 ns trajectory, and the first 1,000 of them (raw frames
0-4,995) carry `cluster = -1`: they are equilibration and were never clustered.
That leaves the 9,000 the clustering actually partitioned. The script recomputes
the counts and mean helicities from the per-frame record and reports each
cluster as a fraction of both candidate denominators.

## Design-only CD correction

CD was measured on the expressed construct, which carries an N-terminal
purification tag, so a design-only mean residue ellipticity scales each
structured fraction by (construct length / design length). The factor depends
entirely on the tag length, and two are in play for DB1:

| Tag | Sequence | Construct |
|---|---|---|
| 35 residues | `MGSSHHHHHHSSGLVPRGSHMASMTGGQQMGRGSM` | 35 + 84 = 119 |
| 51 residues | the same plus a second `HHHHHHSSGLVPRGSH` | 51 + 84 = 135 |

DB2 carries only the 35-residue tag, giving 35 + 73 = 108. Both scenarios are
computed for both binders so the factors can be compared directly. The script
checks the construct lengths against the expressed-construct models and checks
whether the corrected triples still sum to 100%.
