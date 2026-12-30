# design_pipeline

The scripts that produced the structures the analysis is built on, in three
arms: seed-guided design, an RFdiffusion-only control, and a BindCraft control.

These are SLURM batch scripts: the `sbatch` headers, module loads and
parameters for each step of the pipeline. They are a record of the settings
used, not a turnkey pipeline.

Paths are placeholders. Substitute your own for `/path/to/workdir` (the
project directory), `/path/to/RFdiffusion`, `/path/to/dl_binder_design`,
`/path/to/BindCraft`, `/path/to/inputs` (the target structure),
`/path/to/rla_shared` (the RLA model and its training shards),
`/path/to/tools`, `/path/to/conda`, and `/path/to/env/<name>` for the
RFdiffusion and RLA environments.

| Arm | Structures it produced | Where the analysis uses them |
|---|---|---|
| `seeded/` | the screened library, `S6`–`S11` backbone prefixes | everything in `../activity_analysis/`, and the seed arm of the seed-vs-no-seed comparison |
| `noseed_control/` | 12,000 AF2-predicted complexes, `1_RFD_control_*` and `2_RFD_control_*` | the non-seed arm of the seed-vs-no-seed comparison |
| `bindcraft_control/` | 502 designs named `2kc8_A_l<len>_s<seed>_mpnn<n>_model<m>` | the external benchmark in the secondary-structure comparison |

All three arms target the same 82-residue RelE construct, from PDB 2KC8. The
contig maps refer to it differently: the seeded runs as chain `E16-97`, within
the fused seed files, and the no-seed control as chain `A1-82` of a truncated
copy. The structure is not shipped here; it comes from the PDB.

---

## seeded/

Interface seeds generated against the target with `peptide_design` / Mosaist
(a separate codebase) are paired one from each side, fused into a single
two-segment chain A, and handed to RFdiffusion, which builds the connectors
around them while the seed segments stay fixed through the contig map.

```
1_seed_fusion      combine_seeds.sh | combine_seeds.py
2_rfdiffusion      rfdiffusion_batch{6..11}.sh
3_rla_filter       rla_filter.sh + write_WDS.py, run_RLA.py, WDS_functions.py,
                   select_top_rla.py
4_proteinmpnn      proteinmpnn_array.sh
5_af2_initial_guess af2_initial_guess_array.sh + example_af2_scores.sc
6_contact_filter   contact_filter.sh, contacts_filter.py,
                   contact_filter_target.sh, contacts_filter_target.py,
                   contacts_filter_target_dynamic.py, contacts.py
7_final_selection  apply_final_filter.py, copy_top_by_metric.py
```

**The six production RFdiffusion runs.** Batch number is the `S<n>` prefix on
the backbone names. The batches differ in the contig map, the designs sampled
per input, and the checkpoint.

| Batch | Contig map | designs/input | Checkpoint |
|---|---|---|---|
| 6 | `[0-20/B1-7/6-30/B8-14/0-20/0 E16-97]` | 5 | Complex_beta |
| 7 | `[10-30/B1-7/10-40/B8-14/10-30/0 E16-97]` | 5 | Complex_beta |
| 8 | `[10-30/B1-7/10-40/B8-14/10-30/0 E16-97]` | 1 | default |
| 9 | `[10-30/B1-7/10-40/B8-14/10-30/0 E16-97]` | 5 | default |
| 10 | `[10-30/B8-14/10-40/B1-7/10-30/0 E16-97]` | 5 | default |
| 11 | `[10-30/B8-14/10-40/B1-7/10-30/0 E16-97]` | 5 | Complex_beta |

`B1-7` and `B8-14` are the two fused seed segments; `E16-97` is the target
chain. The three sampled spans are the N-terminal extension, the inter-seed
connector and the C-terminal extension, the decomposition the
`connector_length` analysis uses.

The downstream scripts were identical across batches, so one copy of each is
kept here.

---

## noseed_control/

RFdiffusion binder design against RelE without seeds, guided by hotspots — the
comparison that isolates what the seeds contribute.

`rfdiffusion.sh` is the design step:

```
inference.input_pdb=2kc8_A_trunc.pdb
contigmap.contigs=[A1-82/0 44-114]
ppi.hotspot_res=[A15,A22,A26,A27,A44,A53,A60]
inference.num_designs=6000
inference.ckpt_override_path=Base_ckpt.pt
```

| | |
|---|---|
| Target | chain A residues 1–82 of RelE, truncated |
| Binder length | 44–114 residues |
| Hotspots | A15, A22, A26, A27, A44, A53, A60 |
| Designs | 6,000 per batch, run as two batches |

The 12,000 structures are in `seed_vs_noseed_analysis/noseed_pdbs/`, named
`1_RFD_control_<n>_dldesign_0_af2pred` and `2_RFD_control_<n>_...`, with design
indices 0–5999 under each prefix.

`rla_filter.sh`, `proteinmpnn.sh` and `af2_initial_guess.sh` are the steps that
follow, with `contact_filter.sh` applying the contact cutoff. The hotspot
residues are the same site as the BindCraft control; the numbering differs by
one because this arm uses the truncated target.

---

## bindcraft_control/

BindCraft as an external benchmark, run on the same target.

```
bindcraft_submit.sh   the submission
settings_target/      target definition: hotspots, length range, design count
settings_advanced/    the design protocol
settings_filters/     the acceptance filters
```

The settings used:

```
--settings ./settings_target/REL.json \
--advanced ./settings_advanced/default_4stage_multimer.json \
--filters  ./settings_filters/default_filters.json
```

| | |
|---|---|
| Target | chain A of RelE |
| Binder length | 44–114 residues |
| Hotspots | 16, 23, 27, 28, 45, 54, 61 |
| Final designs | 100 |
| Protocol | 4-stage multimer |

Design names carry their parameters, as in
`2kc8_A_l104_s626839_mpnn2`: binder length 104, seed 626839, MPNN sequence 2.

---

## Library filter

Applied to all three arms in the comparison:

```
pae_interaction < 10   AND   total_contacts_4A >= 26
```

That is the "computational success" definition throughout
`../activity_analysis/`.

## External codebases

Not vendored here; each requires its own citation.

| Tool | Source |
|---|---|
| RFdiffusion | `RosettaCommons/RFdiffusion`; `Complex_beta_ckpt.pt` for some batches |
| ProteinMPNN-FR, AF2 initial guess, silent_tools | `nrbennet/dl_binder_design` |
| BindCraft | `martinpacesa/BindCraft` |
| seed generation | `peptide_design` + Mosaist (Grigoryan lab) |
| RLA | `MadryLab/rla`, Residue Level Alignment |
