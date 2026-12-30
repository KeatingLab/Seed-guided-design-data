#!/usr/bin/env python3
"""Rosetta interface binding energy on the AF3 holo complexes.

`InterfaceAnalyzerMover` (ref2015) across the single jump of the two-chain
complex, with BOTH the input complex and the separated state repacked:

    ddG_bind = dG_separated = E(complex, repacked)
                              - [ E(chain A, repacked) + E(chain B, repacked) ]

Repacking the separated state is required. Separating the chains in place gives
a strongly POSITIVE "binding energy" (mean +273 REU over a six-design test),
because unrelaxed predicted interfaces carry large fa_rep clashes that ref2015
charges entirely to the complexed state. Repacking is what Rosetta's own
InterfaceAnalyzer does and is what makes dG_separated interpretable.

This is an interface term. The monomer stability term is run_rosetta_apo.py.
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from glob import glob

# AF3_DIR is the directory holding the output_holo/ prediction tree.
AF3_DIR = os.environ.get("AF3_DIR", "/path/to/af3_predictions")
HOLO = os.path.join(AF3_DIR, "output_holo")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir, os.pardir))
LIB = os.path.join(REPO, "library_analysis", "library_data.csv")
SUFFIX = "_precomputedMSA"
INIT_FLAGS = ("-mute all -ignore_unrecognized_res -ignore_zero_occupancy false "
              "-run:constant_seed -run:jran 11111")

_sf = None
_pyr = None


def _worker_init():
    global _sf, _pyr
    import pyrosetta
    pyrosetta.init(INIT_FLAGS)
    _pyr = pyrosetta
    _sf = pyrosetta.create_score_function("ref2015")


def discover():
    out = []
    for outer in sorted(os.listdir(HOLO)):
        if not outer.endswith(SUFFIX):
            continue
        name = outer[: -len(SUFFIX)]
        cifs = glob(os.path.join(HOLO, outer, "*", "*_model.cif"))
        out.append((name, cifs[0] if len(cifs) == 1 else None))
    return out


def score_one(job):
    name, cif = job
    if cif is None:
        return {"design": name, "status": "missing_input"}
    try:
        pose = _pyr.pose_from_file(cif)
        chains = pose.split_by_chain()
        if len(chains) != 2:
            return {"design": name, "status": "unexpected_n_chains_%d" % len(chains)}
        n_binder = chains[1].total_residue()

        # Constrained FastRelax of the complex before the interface analysis.
        # Repacking alone leaves the AF3 backbone clashes in place, which
        # ref2015 charges to the complexed state and which drove ddG positive
        # (see the module docstring). Coordinate constraints to the starting
        # coordinates keep the predicted pose from drifting.
        fr = _pyr.rosetta.protocols.relax.FastRelax(_sf, 1)
        fr.constrain_relax_to_start_coords(True)
        fr.ramp_down_constraints(False)
        fr.apply(pose)

        ia = _pyr.rosetta.protocols.analysis.InterfaceAnalyzerMover(1)
        ia.set_scorefunction(_sf)
        ia.set_pack_separated(True)    # repack the separated chains
        ia.set_pack_input(True)        # repack the complex too, same footing
        ia.set_compute_packstat(False)
        ia.set_use_centroid_dG(False)
        ia.apply(pose)

        ddg = float(ia.get_interface_dG())
        dsasa = float(ia.get_interface_delta_sasa())

        rec = {
            "design": name, "status": "ok",
            "n_res_complex": pose.total_residue(),
            "n_res_binder": n_binder,
            "n_res_target": chains[2].total_residue(),
            "rosetta_ddg_bind": ddg,
            "rosetta_ddg_bind_per_binder_res": ddg / n_binder,
            "rosetta_dsasa": dsasa,
            "rosetta_ddg_per_1000_dsasa": (1000.0 * ddg / dsasa) if dsasa else float("nan"),
        }
        try:
            rec["rosetta_n_interface_res"] = int(ia.get_num_interface_residues())
        except Exception:
            pass
        return rec
    except Exception as exc:  # noqa: BLE001
        return {"design": name, "status": "error", "error": str(exc)[:300]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), os.pardir, "outputs",
        "rosetta_interface.csv"))
    args = ap.parse_args()

    jobs = discover()
    print("discovered %d holo design dirs" % len(jobs), flush=True)
    print("missing inputs: %d" % sum(1 for j in jobs if j[1] is None), flush=True)
    if args.limit:
        jobs = jobs[: args.limit]

    t0 = time.time()
    results, done = [], 0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as ex:
        futs = [ex.submit(score_one, j) for j in jobs]
        for fut in as_completed(futs):
            results.append(fut.result())
            done += 1
            if done % 100 == 0 or done == len(jobs):
                print("  %d/%d  (%.0fs)" % (done, len(jobs), time.time() - t0), flush=True)

    import pandas as pd
    df = pd.DataFrame(results).sort_values("design").reset_index(drop=True)
    df.to_csv(args.out, index=False)
    print("\nwrote %s %s" % (args.out, df.shape), flush=True)
    print(df.status.value_counts().to_string(), flush=True)

    lib = pd.read_csv(LIB,
                      low_memory=False)
    L, D = set(lib.new_structure_name), set(df.design)
    print("\njoin to library: in lib not scored %d | scored not in lib %d"
          % (len(L - D), len(D - L)), flush=True)

    ok = df[df.status == "ok"]
    for c in ["rosetta_ddg_bind", "rosetta_ddg_bind_per_binder_res",
              "rosetta_dsasa", "rosetta_ddg_per_1000_dsasa"]:
        if c in ok:
            s = ok[c]
            print("%-34s n=%4d mean=%9.3f sd=%8.3f min=%9.3f max=%9.3f"
                  % (c, len(s), s.mean(), s.std(), s.min(), s.max()), flush=True)


if __name__ == "__main__":
    main()
