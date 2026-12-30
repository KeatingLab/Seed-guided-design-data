#!/usr/bin/env python3
"""Rosetta (PyRosetta) score of the AF3 unbound monomers.

A monomer stability term for use as a discrimination feature. Each design's
top-ranked AF3 apo model is scored with ref2015, both as predicted and after a
sidechain repack. Raw Rosetta energies scale with chain length and binder length
varies 32-86 residues here, so per-residue values are recorded alongside the
totals and are the ones used as features.

Inputs are discovered by glob; the design ID is the outer directory with the
`_chainA_noMSA` suffix stripped, and every ID is checked against the 1,402.

For the interface binding energy, a different quantity on a different structure,
see run_rosetta_interface.py.
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from glob import glob

# AF3_DIR is the directory holding the output_apo/ prediction tree.
AF3_DIR = os.environ.get("AF3_DIR", "/path/to/af3_predictions")
APO = os.path.join(AF3_DIR, "output_apo")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir, os.pardir))
LIB = os.path.join(REPO, "library_analysis", "library_data.csv")
SUFFIX = "_chainA_noMSA"
INIT_FLAGS = "-mute all -ignore_unrecognized_res -ignore_zero_occupancy false"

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
    for outer in sorted(os.listdir(APO)):
        if not outer.endswith(SUFFIX):
            continue
        name = outer[: -len(SUFFIX)]
        cifs = glob(os.path.join(APO, outer, "*", "*_model.cif"))
        out.append((name, cifs[0] if len(cifs) == 1 else None))
    return out


TERMS = ["fa_atr", "fa_rep", "fa_sol", "fa_elec", "hbond_sr_bb", "hbond_lr_bb",
         "hbond_bb_sc", "hbond_sc", "rama_prepro", "p_aa_pp", "omega"]


def score_one(job):
    name, cif = job
    if cif is None:
        return {"design": name, "status": "missing_input"}
    try:
        pose = _pyr.pose_from_file(cif)
        n = pose.total_residue()
        raw = float(_sf(pose))
        rec = {"design": name, "status": "ok", "n_res": n,
               "rosetta_score": raw, "rosetta_score_per_res": raw / n}
        # per-term energies (from the scored pose), normalised per residue
        e = pose.energies().total_energies()
        for t in TERMS:
            try:
                st = getattr(_pyr.rosetta.core.scoring, t)
                rec["ros_%s_per_res" % t] = float(e[st]) / n
            except Exception:
                pass
        # sidechain repack, then rescore
        try:
            tf = _pyr.rosetta.core.pack.task.TaskFactory()
            tf.push_back(_pyr.rosetta.core.pack.task.operation.InitializeFromCommandline())
            tf.push_back(_pyr.rosetta.core.pack.task.operation.RestrictToRepacking())
            packer = _pyr.rosetta.protocols.minimization_packing.PackRotamersMover(_sf)
            packer.task_factory(tf)
            p2 = pose.clone()
            packer.apply(p2)
            rp = float(_sf(p2))
            rec["rosetta_score_repacked"] = rp
            rec["rosetta_score_repacked_per_res"] = rp / n
        except Exception as exc:  # noqa: BLE001
            rec["repack_error"] = str(exc)[:200]
        return rec
    except Exception as exc:  # noqa: BLE001
        return {"design": name, "status": "error", "error": str(exc)[:300]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), os.pardir, "outputs",
        "rosetta_scores.csv"))
    args = ap.parse_args()

    jobs = discover()
    print("discovered %d apo design dirs" % len(jobs), flush=True)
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
            if done % 200 == 0 or done == len(jobs):
                print("  %d/%d  (%.0fs)" % (done, len(jobs), time.time() - t0), flush=True)

    import pandas as pd
    df = pd.DataFrame(results).sort_values("design").reset_index(drop=True)
    df.to_csv(args.out, index=False)
    print("\nwrote", args.out, df.shape, flush=True)
    print(df.status.value_counts().to_string(), flush=True)

    lib = pd.read_csv(LIB, low_memory=False)
    L = set(lib.new_structure_name)
    D = set(df.design)
    print("\njoin to library: in lib not scored %d | scored not in lib %d"
          % (len(L - D), len(D - L)), flush=True)
    ok = df[df.status == "ok"]
    for c in ["rosetta_score", "rosetta_score_per_res", "rosetta_score_repacked_per_res"]:
        if c in ok:
            s = ok[c]
            print("%-32s n=%4d mean=%9.3f sd=%8.3f min=%9.3f max=%9.3f"
                  % (c, len(s), s.mean(), s.std(), s.min(), s.max()), flush=True)


if __name__ == "__main__":
    main()

