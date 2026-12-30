#!/usr/bin/env python3
"""ESM3dG on the AF3 unbound monomers.

A stability term for the discrimination models. Model: ESM3dG from
github.com/yehlincho/absolute-stability-predictor - LoRA adapters over
ESM3-sm-open-v1 plus a stability head, predicting absolute folding free energy.

ESM3dG_predict returns (per_residue_dG, [mean_dG], sequence); the mean is
already length-normalised, so it is comparable across the 32-86 residue range of
these binders. Each of the six released checkpoints (three base, three
augmented) is run over all designs and the ensemble mean and SD reported.
Deterministic: eval mode, no sampling, fixed weights.
"""
import argparse
import os
import sys
import time
from glob import glob

import numpy as np
import pandas as pd
import torch

# ESM3DG_DIR is the absolute-stability-predictor checkout, which must hold the
# esm3dg_weights/ directory; AF3_DIR holds the output_apo/ prediction tree.
ESM3DG_DIR = os.environ.get("ESM3DG_DIR", "/path/to/absolute-stability-predictor")
AF3_DIR = os.environ.get("AF3_DIR", "/path/to/af3_predictions")
APO = os.path.join(AF3_DIR, "output_apo")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir, os.pardir))
LIB = os.path.join(REPO_ROOT, "library_analysis", "library_data.csv")
SUFFIX = "_chainA_noMSA"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   os.pardir, "outputs", "esm3dg_scores.csv")

sys.path.insert(0, ESM3DG_DIR)


def discover():
    out = []
    for outer in sorted(os.listdir(APO)):
        if not outer.endswith(SUFFIX):
            continue
        name = outer[: -len(SUFFIX)]
        cifs = glob(os.path.join(APO, outer, "*", "*_model.cif"))
        out.append((name, cifs[0] if len(cifs) == 1 else None))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--augmented", action="store_true",
                    help="also run the 3 augmented checkpoints")
    args = ap.parse_args()

    from ESM3dG import ESM3dG, ESM3dG_predict

    jobs = discover()
    print("discovered %d apo designs; missing inputs %d"
          % (len(jobs), sum(1 for j in jobs if j[1] is None)), flush=True)
    if args.limit:
        jobs = jobs[: args.limit]

    names = ["1", "2", "3"] + (["augmented_1", "augmented_2", "augmented_3"]
                               if args.augmented else [])
    weights = [(n, os.path.join(ESM3DG_DIR, "esm3dg_weights",
                                "ESM3dG_weights_%s_lora.ckpt" % n)) for n in names]
    for n, w in weights:
        if not os.path.exists(w):
            sys.exit("missing checkpoint: " + w)

    torch.manual_seed(0)
    results = {name: {} for name, _ in weights}
    seqs, nres = {}, {}

    for wname, wpath in weights:
        print("\n=== checkpoint %s ===" % wname, flush=True)
        t0 = time.time()
        model = ESM3dG(wpath)
        try:
            model = model.to(args.device)
        except Exception:
            pass
        model.eval()
        print("  loaded in %.0fs" % (time.time() - t0), flush=True)

        t0, done = time.time(), 0
        for name, cif in jobs:
            if cif is None:
                results[wname][name] = np.nan
                continue
            try:
                per_res, mean_dg, seq = ESM3dG_predict(model, cif, "A")
                if mean_dg is None:
                    results[wname][name] = np.nan
                    continue
                results[wname][name] = float(mean_dg[0])
                if name not in seqs:
                    seqs[name] = seq
                    nres[name] = len(seq) if seq else np.nan
            except Exception as exc:  # noqa: BLE001
                results[wname][name] = np.nan
                if done < 3:
                    print("   error on %s: %s" % (name, str(exc)[:200]), flush=True)
            done += 1
            if done % 200 == 0:
                el = time.time() - t0
                print("   %d/%d  (%.0fs, %.2fs/design)" % (done, len(jobs), el, el / done),
                      flush=True)
        print("  checkpoint %s done in %.0fs" % (wname, time.time() - t0), flush=True)
        del model
        torch.cuda.empty_cache()

    rows = []
    for name, _ in jobs:
        rec = {"design": name, "n_res_esm": nres.get(name, np.nan)}
        base_vals, aug_vals = [], []
        for wname, _ in weights:
            v = results[wname].get(name, np.nan)
            rec["esm3dg_ckpt_%s" % wname] = v
            (aug_vals if wname.startswith("augmented") else base_vals).append(v)
        bv = [v for v in base_vals if v == v]
        rec["esm3dg_mean"] = float(np.mean(bv)) if bv else np.nan
        rec["esm3dg_sd"] = float(np.std(bv)) if len(bv) > 1 else np.nan
        if aug_vals:
            av = [v for v in aug_vals if v == v]
            rec["esm3dg_aug_mean"] = float(np.mean(av)) if av else np.nan
            rec["esm3dg_aug_sd"] = float(np.std(av)) if len(av) > 1 else np.nan
        rec["status"] = "ok" if bv else "failed"
        rows.append(rec)

    df = pd.DataFrame(rows).sort_values("design").reset_index(drop=True)
    df.to_csv(args.out, index=False)
    print("\nwrote %s %s" % (args.out, df.shape), flush=True)
    print(df.status.value_counts().to_string(), flush=True)

    lib = pd.read_csv(LIB,
                      low_memory=False)
    L, D = set(lib.new_structure_name), set(df.design)
    print("join to library: in lib not scored %d | scored not in lib %d"
          % (len(L - D), len(D - L)), flush=True)
    s = df.esm3dg_mean.dropna()
    if len(s):
        print("esm3dg_mean: n=%d mean=%.4f sd=%.4f min=%.4f max=%.4f"
              % (len(s), s.mean(), s.std(), s.min(), s.max()), flush=True)
        print("ensemble disagreement (esm3dg_sd): mean %.4f max %.4f"
              % (df.esm3dg_sd.mean(), df.esm3dg_sd.max()), flush=True)


if __name__ == "__main__":
    main()

