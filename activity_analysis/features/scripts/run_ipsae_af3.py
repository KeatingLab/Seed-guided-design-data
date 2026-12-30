#!/usr/bin/env python3
"""Dunbrack ipsae.py on the AF3 bound (holo) predictions.

Discovers inputs by glob, never reconstructing design names, runs ipsae.py at
PAE/distance cutoffs 10/10, and parses the per-chain-pair output.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from glob import glob

# AF3_DIR is the directory holding the output_holo/ and output_apo/ prediction
# trees; IPSAE_PY is the Dunbrack ipsae.py. Both can be set in the environment.
AF3_DIR = os.environ.get("AF3_DIR", "/path/to/af3_predictions")
IPSAE = os.environ.get("IPSAE_PY", "/path/to/IPSAE/ipsae.py")
SUFFIX = "_precomputedMSA"
# Cutoffs are set per run via --pae/--dist. The IPSAE repository is internally
# inconsistent (the usage block says 10 15; the README says 15 15 for AF2 and
# 10 10 for AF3/Boltz), so both are computed and compared.
PAE_CUT = "10"
DIST_CUT = "10"


def discover(state):
    """Return list of (design_name, confidences_json, model_cif, summary_json)."""
    base = "%s/output_%s" % (AF3_DIR, state)
    out = []
    for outer in sorted(os.listdir(base)):
        if not outer.endswith(SUFFIX):
            continue
        name = outer[: -len(SUFFIX)]
        cifs = glob(os.path.join(base, outer, "*", "*_model.cif"))
        if len(cifs) != 1:
            out.append((name, None, None, None))
            continue
        cif = cifs[0]
        stem = cif[: -len("_model.cif")]
        conf = stem + "_confidences.json"
        summ = stem + "_summary_confidences.json"
        if not (os.path.exists(conf) and os.path.exists(summ)):
            out.append((name, None, None, None))
            continue
        out.append((name, conf, cif, summ))
    return out


def parse_ipsae_txt(path):
    """Parse ipsae.py .txt output -> list of dicts."""
    with open(path) as fh:
        lines = [l.rstrip("\n") for l in fh if l.strip()]
    if not lines:
        return []
    hdr = lines[0].split()
    rows = []
    for line in lines[1:]:
        parts = line.split()
        if len(parts) < len(hdr):
            continue
        rows.append(dict(zip(hdr, parts)))
    return rows


def run_one(job):
    name, conf, cif, summ = job
    pae_cut, dist_cut = PAE_CUT, DIST_CUT
    if conf is None:
        return {"name": name, "status": "missing_input"}
    work = tempfile.mkdtemp(prefix="ipsae_", dir="/tmp")
    try:
        # symlink so ipsae.py's "confidences"->"summary_confidences" path swap resolves
        lconf = os.path.join(work, os.path.basename(conf))
        lcif = os.path.join(work, os.path.basename(cif))
        lsumm = os.path.join(work, os.path.basename(summ))
        os.symlink(conf, lconf)
        os.symlink(cif, lcif)
        os.symlink(summ, lsumm)

        proc = subprocess.run(
            [sys.executable, IPSAE, lconf, lcif, pae_cut, dist_cut],
            capture_output=True, text=True, cwd=work, timeout=900,
        )
        stem = lcif[: -len(".cif")]
        txt = "%s_%s_%s.txt" % (stem, pae_cut, dist_cut)
        if not os.path.exists(txt):
            return {"name": name, "status": "no_output",
                    "stderr": (proc.stderr or proc.stdout or "")[-300:]}

        rows = parse_ipsae_txt(txt)
        rec = {"name": name, "status": "ok", "n_rows": len(rows)}
        for r in rows:
            t = r.get("Type")
            c1, c2 = r.get("Chn1"), r.get("Chn2")
            if t == "max":
                rec["ipsae"] = float(r["ipSAE"])
                rec["ipsae_d0chn"] = float(r["ipSAE_d0chn"])
                rec["ipsae_d0dom"] = float(r["ipSAE_d0dom"])
                rec["iptm_af"] = float(r["ipTM_af"])
                rec["pdockq"] = float(r["pDockQ"])
                rec["pdockq2"] = float(r["pDockQ2"])
                rec["lis"] = float(r["LIS"])
                rec["n0res"] = float(r["n0res"])
                rec["nres1"] = float(r["nres1"])
                rec["nres2"] = float(r["nres2"])
                rec["max_chn1"] = c1
                rec["max_chn2"] = c2
            elif t == "asym":
                rec["ipsae_asym_%s%s" % (c1, c2)] = float(r["ipSAE"])
        if "ipsae" not in rec:
            rec["status"] = "no_max_row"
        return rec
    except subprocess.TimeoutExpired:
        return {"name": name, "status": "timeout"}
    except Exception as exc:  # noqa: BLE001
        return {"name": name, "status": "error", "stderr": str(exc)[:300]}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="holo", choices=["holo", "apo"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pae", default="10", help="PAE cutoff")
    ap.add_argument("--dist", default="10", help="distance cutoff")
    args = ap.parse_args()

    # set before the pool forks so workers inherit the cutoffs
    global PAE_CUT, DIST_CUT
    PAE_CUT, DIST_CUT = args.pae, args.dist
    print("cutoffs: PAE=%s dist=%s" % (PAE_CUT, DIST_CUT), flush=True)

    jobs = discover(args.state)
    print("discovered %d design dirs (state=%s)" % (len(jobs), args.state), flush=True)
    missing = [j[0] for j in jobs if j[1] is None]
    print("missing/incomplete inputs: %d" % len(missing), flush=True)
    for m in missing[:5]:
        print("   ", m, flush=True)
    if args.limit:
        jobs = jobs[: args.limit]

    results = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, j): j[0] for j in jobs}
        for fut in as_completed(futs):
            results.append(fut.result())
            done += 1
            if done % 100 == 0 or done == len(jobs):
                print("  %d/%d" % (done, len(jobs)), flush=True)

    import pandas as pd
    df = pd.DataFrame(results).sort_values("name").reset_index(drop=True)
    df.to_csv(args.out, index=False)
    print("\nwrote", args.out, len(df), "rows", flush=True)
    print(df.status.value_counts().to_string(), flush=True)
    if "ipsae" in df:
        s = df.ipsae.dropna()
        print("ipsae n=%d mean=%.4f sd=%.4f min=%.4f max=%.4f" % (
            len(s), s.mean(), s.std(), s.min(), s.max()), flush=True)
    bad = df[df.status != "ok"]
    if len(bad):
        print("\nfailures:", flush=True)
        print(bad.head(10).to_string(), flush=True)


if __name__ == "__main__":
    main()

