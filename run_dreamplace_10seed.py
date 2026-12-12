#!/usr/bin/env python3
"""
Resumable 10-Seed (2023-2032) Deterministic CPU DREAMPlace Evaluator.
Runs inside our pre-built `dreamplace-cpu:local` Docker container.

Pre-registered confirmatory holdout: seeds 2028-2032 (90 untouched layouts) evaluated
under DREAMPlace's stock termination criterion `stop_overflow <= 0.07` (from
`test/ispd2005/<chip>.json`), combined with completed seeds 2023-2027 (90 layouts)
for a complete 180-run 10-seed mixed-size evaluation.
"""

import csv
import filecmp
import json
import os
import re
import shutil
import subprocess
import sys
import time

WORKSPACE = "/workspace"
DP_INSTALL = os.path.join(WORKSPACE, ".dreamplace_docker", "install")
BENCH_SRC = os.path.join(WORKSPACE, "WireMask-BBO", "benchmark")
PL_DIR = os.path.join(
    WORKSPACE, "WireMask-BBO", "result", "c2f_ca_10seed_1k", "dreamplace_export_5seed"
)
PRIOR_BEST_PL_DIR = os.path.join(
    WORKSPACE, "WireMask-BBO", "result", "c2f_ca_10seed_1k", "dreamplace_export"
)
PRIOR_BEST_JSON = os.path.join(
    WORKSPACE, "WireMask-BBO", "result", "c2f_ca_10seed_1k", "dreamplace_mixed_size_results.json"
)
PRIOR_5SEED_JSON = os.path.join(
    WORKSPACE, "WireMask-BBO", "result", "c2f_ca_10seed_1k", "dreamplace_5seed_results.json"
)
OUT_DIR = os.path.join(
    WORKSPACE, "WireMask-BBO", "result", "c2f_ca_10seed_1k", "dreamplace_runs_5seed"
)
OUT_JSON = os.path.join(
    WORKSPACE, "WireMask-BBO", "result", "c2f_ca_10seed_1k", "dreamplace_10seed_results.json"
)
OUT_CSV = os.path.join(
    WORKSPACE, "WireMask-BBO", "result", "c2f_ca_10seed_1k", "dreamplace_10seed_results.csv"
)

CIRCUITS = ["adaptec1", "adaptec2", "adaptec3", "adaptec4", "bigblue1", "bigblue3"]
VARIANTS = ["WireMask-EA", "VarB_C2F_lam0", "VarC1_C2F_CA_0.10"]
SEEDS = [2023, 2024, 2025, 2026, 2027, 2028, 2029, 2030, 2031, 2032]
NUM_THREADS = int(os.environ.get("DP_THREADS", str(min(8, os.cpu_count() or 4))))


def make_custom_aux(circuit, tag, custom_pl_abs, work_bench_dir):
    circuit_dir = os.path.join(work_bench_dir, circuit)
    orig_aux = os.path.join(circuit_dir, f"{circuit}.aux")
    with open(orig_aux, "r") as f:
        line = f.read().strip()

    local_pl_name = f"{circuit}_{tag}.pl"
    local_pl_path = os.path.join(circuit_dir, local_pl_name)
    if os.path.islink(local_pl_path) or os.path.exists(local_pl_path):
        os.remove(local_pl_path)
    shutil.copy2(custom_pl_abs, local_pl_path)

    new_line = re.sub(rf"\b{re.escape(circuit)}\.pl\b", local_pl_name, line)
    custom_aux = os.path.join(circuit_dir, f"{circuit}_{tag}.aux")
    with open(custom_aux, "w") as f:
        f.write(new_line + "\n")
    return custom_aux, local_pl_path


def parse_dreamplace_log(stdout):
    whpwls = re.findall(r"wHPWL\s+([0-9.eE+-]+)", stdout)
    final_hpwl = float(whpwls[-1]) if whpwls else None
    # Exact last GP iteration overflow (stock stop_overflow = 0.07)
    gp_ov = None
    re_gp = re.compile(r"iteration\s+\d+,.*wHPWL\s+[0-9.eE+-]+.*Overflow\s+([0-9.eE+-]+)", re.IGNORECASE)
    for ln in stdout.splitlines():
        if "overflow" in ln.lower() and "iteration" in ln and "wHPWL" in ln:
            m = re_gp.search(ln)
            if m:
                gp_ov = float(m.group(1))
    has_lg = "legalization takes" in stdout.lower()
    has_dp = "detailed placement takes" in stdout.lower()
    return final_hpwl, gp_ov, has_lg, has_dp


def verify_fixed_macros_preserved(in_pl, out_pl):
    if not os.path.exists(out_pl):
        return None
    in_fixed = {}
    with open(in_pl) as f:
        for ln in f:
            p = ln.strip().split()
            if len(p) >= 6 and p[-1] == "/FIXED":
                in_fixed[p[0]] = (int(float(p[1])), int(float(p[2])))
    moved = 0
    with open(out_pl) as f:
        for ln in f:
            p = ln.strip().split()
            if len(p) >= 3 and p[0] in in_fixed:
                if (int(float(p[1])), int(float(p[2]))) != in_fixed[p[0]]:
                    moved += 1
    return moved


def save_results(rows):
    with open(OUT_JSON, "w") as f:
        json.dump(rows, f, indent=2)
    if rows:
        fieldnames = list(rows[0].keys())
        for r in rows:
            for k in r.keys():
                if k not in fieldnames:
                    fieldnames.append(k)
        with open(OUT_CSV, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)


def main():
    assert os.path.exists(os.path.join(DP_INSTALL, "dreamplace", "Placer.py")), "Pre-built DREAMPlace missing!"
    os.makedirs(OUT_DIR, exist_ok=True)

    work_bench_dir = "/tmp/ispd2005_work_10seed"
    os.makedirs(work_bench_dir, exist_ok=True)
    for c in CIRCUITS:
        src_c = os.path.join(BENCH_SRC, c)
        dst_c = os.path.join(work_bench_dir, c)
        os.makedirs(dst_c, exist_ok=True)
        for fn in os.listdir(src_c):
            s = os.path.join(src_c, fn)
            d = os.path.join(dst_c, fn)
            if not os.path.exists(d):
                os.symlink(s, d)

    # Load existing completed runs from 5-seed and 10-seed JSONs
    existing = {}
    for src_j in [PRIOR_5SEED_JSON, OUT_JSON]:
        if os.path.exists(src_j):
            for r in json.load(open(src_j)):
                if r.get("exit_code") == 0 and r.get("final_hpwl") is not None and r.get("dp_verified"):
                    existing[(r["circuit"], r["variant"], int(r["seed"]))] = r
    print(f"[RESUME] Loaded {len(existing)} already-completed runs.", flush=True)

    # Load prior 1-seed best results so byte-identical .pl layouts reuse exact deterministic result
    prior_map = {}
    if os.path.exists(PRIOR_BEST_JSON):
        for r in json.load(open(PRIOR_BEST_JSON)):
            if r.get("exit_code") == 0 and r.get("fixed_macros_moved") == 0:
                prior_map[(r["circuit"], r["variant"])] = r

    rows = []
    t_all = time.time()
    base_cfg_dir = os.path.join(DP_INSTALL, "test", "ispd2005")
    total_jobs = len(CIRCUITS) * len(VARIANTS) * len(SEEDS)
    idx_job = 0

    for c in CIRCUITS:
        base_json = os.path.join(base_cfg_dir, f"{c}.json")
        for v in VARIANTS:
            for seed in SEEDS:
                idx_job += 1
                key = (c, v, seed)
                if key in existing:
                    r = existing[key]
                    rows.append(r)
                    continue

                pl_path = os.path.join(PL_DIR, f"{c}_{v}_seed{seed}.pl")
                assert os.path.exists(pl_path), f"Missing {pl_path}"

                # Reuse prior best-seed run if .pl is byte-identical
                prior_pl = os.path.join(PRIOR_BEST_PL_DIR, f"{c}_{v}.pl")
                if (c, v) in prior_map and os.path.exists(prior_pl) and filecmp.cmp(pl_path, prior_pl, shallow=False):
                    pr = prior_map[(c, v)]
                    row = {
                        "circuit": c,
                        "variant": v,
                        "seed": seed,
                        "final_hpwl": pr["final_hpwl"],
                        "final_hpwl_1e7": pr["final_hpwl_1e7"],
                        "overflow": pr["overflow"],
                        "fixed_macros_moved": pr["fixed_macros_moved"],
                        "lg_verified": True,
                        "dp_verified": True,
                        "time_s": pr["time_s"],
                        "exit_code": 0,
                        "reused_from_best": True,
                    }
                    rows.append(row)
                    save_results(rows)
                    print(
                        f"[{idx_job:3d}/{total_jobs}] [REUSE-EXACT] {c:8s} | {v:18s} | s={seed} | Final={row['final_hpwl_1e7']:.3f}e7 | moved=0",
                        flush=True,
                    )
                    continue

                tag = f"{v}_s{seed}"
                aux_path, copied_pl = make_custom_aux(c, tag, pl_path, work_bench_dir)
                with open(base_json, "r") as f:
                    cfg = json.load(f)

                cfg["aux_input"] = aux_path
                cfg["gpu"] = 0
                cfg["deterministic_flag"] = 1
                cfg["num_threads"] = NUM_THREADS
                cfg["global_place_flag"] = 1
                cfg["legalize_flag"] = 1
                cfg["detailed_place_flag"] = 1
                cfg["plot_flag"] = 0
                cfg["result_dir"] = os.path.join(OUT_DIR, f"{c}_{tag}")

                tmp_json = f"/tmp/{c}_{tag}.json"
                with open(tmp_json, "w") as f:
                    json.dump(cfg, f, indent=2)

                t0 = time.time()
                proc = subprocess.run(
                    [sys.executable, "dreamplace/Placer.py", tmp_json],
                    cwd=DP_INSTALL,
                    capture_output=True,
                    text=True,
                )
                dt = time.time() - t0
                full_log = proc.stdout + "\n" + proc.stderr
                with open(os.path.join(OUT_DIR, f"{c}_{tag}.log"), "w") as lf:
                    lf.write(full_log)

                final_hpwl, gp_ov, has_lg, has_dp = parse_dreamplace_log(full_log)
                out_pl = os.path.join(cfg["result_dir"], f"{c}_{tag}", f"{c}_{tag}.gp.pl")
                moved = verify_fixed_macros_preserved(pl_path, out_pl)

                if os.path.isdir(cfg["result_dir"]):
                    shutil.rmtree(cfg["result_dir"], ignore_errors=True)
                if os.path.exists(copied_pl):
                    os.remove(copied_pl)
                if os.path.exists(aux_path):
                    os.remove(aux_path)

                row = {
                    "circuit": c,
                    "variant": v,
                    "seed": seed,
                    "final_hpwl": final_hpwl,
                    "final_hpwl_1e7": round(final_hpwl / 1e7, 4) if final_hpwl else None,
                    "overflow": gp_ov,
                    "fixed_macros_moved": moved,
                    "lg_verified": has_lg,
                    "dp_verified": has_dp,
                    "time_s": round(dt, 2),
                    "exit_code": proc.returncode,
                    "reused_from_best": False,
                }
                rows.append(row)
                save_results(rows)

                val_str = f"{final_hpwl/1e7:.3f}e7" if final_hpwl else "FAILED"
                ov_str = f"{gp_ov:.4f}" if gp_ov is not None else "None"
                print(
                    f"[{idx_job:3d}/{total_jobs}] {c:8s} | {v:18s} | s={seed} | Final={val_str:>9s} | ov={ov_str} | DP={has_dp} | moved={moved} | {dt:5.1f}s | rc={proc.returncode}",
                    flush=True,
                )

    save_results(rows)
    print(f"\nALL 180 10-SEED RUNS DONE in {(time.time() - t_all)/60:.1f} min!", flush=True)
    print(f"Saved JSON: {OUT_JSON}", flush=True)
    print(f"Saved CSV : {OUT_CSV}", flush=True)


if __name__ == "__main__":
    main()
