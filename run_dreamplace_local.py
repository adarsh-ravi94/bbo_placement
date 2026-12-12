#!/usr/bin/env python3
"""
Ultra-lean Native ARM64 CPU DREAMPlace Evaluator for Table 11.
Runs inside our ~1 GB `dreamplace-cpu:local` Docker image (Ubuntu 22.04 + PyTorch 2.1.2 CPU).

Features:
- Uses existing local ISPD2005 benchmarks in /workspace/WireMask-BBO/benchmark/
- Uses existing 30 verified Bookshelf .pl files in /workspace/WireMask-BBO/result/c2f_ca_10seed_1k/dreamplace_export/
- Pure CPU OpenMP build with Ninja (~2-3 min), cleans build intermediates immediately to save disk
- Resumable: saves JSON/CSV incrementally after every single placement
- Verifies that 0 /FIXED macros were moved by DREAMPlace
"""

import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time

WORKSPACE = "/workspace"
DP_REPO = os.path.join(WORKSPACE, ".dreamplace_docker")
DP_BUILD = os.path.join(DP_REPO, "build")
DP_INSTALL = os.path.join(DP_REPO, "install")

BENCH_SRC = os.path.join(WORKSPACE, "WireMask-BBO", "benchmark")
CUSTOM_PL_DIR = os.path.join(
    WORKSPACE, "WireMask-BBO", "result", "c2f_ca_10seed_1k", "dreamplace_export"
)
OUT_DIR = os.path.join(
    WORKSPACE, "WireMask-BBO", "result", "c2f_ca_10seed_1k", "dreamplace_runs"
)
OUT_JSON = os.path.join(
    WORKSPACE, "WireMask-BBO", "result", "c2f_ca_10seed_1k", "dreamplace_mixed_size_results.json"
)
OUT_CSV = os.path.join(
    WORKSPACE, "WireMask-BBO", "result", "c2f_ca_10seed_1k", "dreamplace_mixed_size_results.csv"
)

CIRCUITS = ["adaptec1", "adaptec2", "adaptec3", "adaptec4", "bigblue1", "bigblue3"]
VARIANTS = [
    "WireMask-EA",
    "VarA_WaOA_G0",
    "VarB_C2F_lam0",
    "VarC1_C2F_CA_0.10",
    "VarC2_C2F_CA_0.20",
]

NUM_THREADS = int(os.environ.get("DP_THREADS", str(min(8, os.cpu_count() or 4))))


def run_cmd(cmd, env=None, cwd=None):
    print(f"[CMD] {cmd}", flush=True)
    res = subprocess.run(cmd, shell=True, env=env, cwd=cwd)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed (rc={res.returncode}): {cmd}")


def ensure_dreamplace_built():
    placer_py = os.path.join(DP_INSTALL, "dreamplace", "Placer.py")
    if os.path.exists(placer_py):
        test = subprocess.run(
            [sys.executable, "-c", "import sys; sys.path.insert(0, 'dreamplace'); import PlaceDB; print('IMPORT_OK')"],
            cwd=DP_INSTALL,
            capture_output=True,
            text=True,
        )
        if test.returncode == 0 and "IMPORT_OK" in test.stdout:
            print(f"[OK] Pre-built DREAMPlace verified at {DP_INSTALL}", flush=True)
            return
        print(f"[WARN] Existing install failed import check:\n{test.stderr}", flush=True)

    if not os.path.exists(os.path.join(DP_REPO, "CMakeLists.txt")):
        if os.path.exists(DP_REPO):
            shutil.rmtree(DP_REPO)
        run_cmd(f"git clone --depth 1 --recursive --shallow-submodules https://github.com/limbo018/DREAMPlace.git {DP_REPO}")

    # Skip optional timing/STA submodules and C++ unittests to keep compile fast and lean
    root_cmake = os.path.join(DP_REPO, "CMakeLists.txt")
    if os.path.exists(root_cmake):
        s = open(root_cmake).read()
        s = re.sub(r"(?i)add_subdirectory\s*\(\s*unittest\s*\)", "", s)
        open(root_cmake, "w").write(s)

    tp_cmake = os.path.join(DP_REPO, "thirdparty", "CMakeLists.txt")
    if os.path.exists(tp_cmake):
        s = open(tp_cmake).read()
        s = re.sub(r"(?i)add_subdirectory\s*\(\s*OpenTimer\s*\)", "", s)
        s = re.sub(r"(?i)add_subdirectory\s*\(\s*HeteroSTA\s*\)", "", s)
        open(tp_cmake, "w").write(s)

    ops_cmake = os.path.join(DP_REPO, "dreamplace", "ops", "CMakeLists.txt")
    if os.path.exists(ops_cmake):
        s = open(ops_cmake).read()
        s = re.sub(r"(?i)add_subdirectory\s*\(\s*timing\s*\)", "", s)
        s = re.sub(r"(?i)add_subdirectory\s*\(\s*timing_heterosta\s*\)", "", s)
        s = re.sub(r"(?i)add_subdirectory\s*\(\s*gift_init\s*\)", "", s)
        open(ops_cmake, "w").write(s)

    os.makedirs(DP_BUILD, exist_ok=True)
    env = os.environ.copy()
    env["USE_CUDA"] = "0"

    py_exec = sys.executable
    nproc = min(6, os.cpu_count() or 4)

    # Detect exact PyTorch CXX11 ABI dynamically so we NEVER get an ABI mismatch!
    import torch
    abi = 1 if torch._C._GLIBCXX_USE_CXX11_ABI else 0
    print(f"[INFO] PyTorch {torch.__version__} | CXX11_ABI={abi} | nproc={nproc}", flush=True)

    cmake_cmd = (
        f"cmake .. -GNinja "
        f"-DCMAKE_INSTALL_PREFIX={DP_INSTALL} "
        f"-DPYTHON_EXECUTABLE={py_exec} "
        f"-DPython_EXECUTABLE={py_exec} "
        f"-DPython3_EXECUTABLE={py_exec} "
        f"-DCMAKE_DISABLE_FIND_PACKAGE_CUDA=TRUE "
        f"-DCMAKE_DISABLE_FIND_PACKAGE_CUDAToolkit=TRUE "
        f"-DENABLE_TIMING=OFF "
        f"-DBUILD_TESTS=OFF "
        f"-DBUILD_BENCHMARKS=OFF "
        f"-DCMAKE_BUILD_TYPE=Release "
        f'-DCMAKE_CXX_FLAGS="-D_GLIBCXX_USE_CXX11_ABI={abi}"'
    )
    run_cmd(cmake_cmd, env=env, cwd=DP_BUILD)
    run_cmd(f"ninja -j{nproc}", env=env, cwd=DP_BUILD)
    run_cmd("ninja install", env=env, cwd=DP_BUILD)

    # Free build object files immediately to preserve host disk space
    shutil.rmtree(DP_BUILD, ignore_errors=True)

    run_cmd(
        f"{py_exec} -c \"import sys; sys.path.insert(0, 'dreamplace'); import PlaceDB; print('DREAMPLACE_CPU_READY')\"",
        cwd=DP_INSTALL,
    )


def make_custom_aux(circuit, variant, custom_pl_abs, work_bench_dir):
    circuit_dir = os.path.join(work_bench_dir, circuit)
    orig_aux = os.path.join(circuit_dir, f"{circuit}.aux")
    with open(orig_aux, "r") as f:
        line = f.read().strip()

    local_pl_name = f"{circuit}_{variant}.pl"
    local_pl_path = os.path.join(circuit_dir, local_pl_name)
    if os.path.islink(local_pl_path) or os.path.exists(local_pl_path):
        os.remove(local_pl_path)
    shutil.copy2(custom_pl_abs, local_pl_path)

    new_line = re.sub(rf"\b{re.escape(circuit)}\.pl\b", local_pl_name, line)
    custom_aux = os.path.join(circuit_dir, f"{circuit}_{variant}.aux")
    with open(custom_aux, "w") as f:
        f.write(new_line + "\n")
    return custom_aux


def parse_hpwls(stdout):
    def last_match(patterns):
        for pat in patterns:
            m = re.findall(pat, stdout, flags=re.IGNORECASE)
            if m:
                return float(m[-1])
        return None

    gp = last_match([
        r"global placement.*?HPWL[:\s=]+([0-9.eE+-]+)",
        r"iteration\s+\d+.*?HPWL\s+([0-9.eE+-]+)",
    ])
    lg = last_match([
        r"after legalization.*?HPWL[:\s=]+([0-9.eE+-]+)",
        r"legalization.*?HPWL[:\s=]+([0-9.eE+-]+)",
    ])
    dp = last_match([
        r"after detailed placement.*?HPWL[:\s=]+([0-9.eE+-]+)",
        r"detailed placement.*?HPWL[:\s=]+([0-9.eE+-]+)",
    ])
    ov = last_match([r"overflow\s+([0-9.eE+-]+)"])
    return gp, lg, dp, ov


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
        with open(OUT_CSV, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


def main():
    ensure_dreamplace_built()
    os.makedirs(OUT_DIR, exist_ok=True)

    work_bench_dir = "/tmp/ispd2005_work"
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

    existing = {}
    if os.path.exists(OUT_JSON):
        try:
            for r in json.load(open(OUT_JSON)):
                if r.get("exit_code") == 0 and r.get("final_hpwl") is not None:
                    existing[(r["circuit"], r["variant"])] = r
            print(f"[RESUME] Loaded {len(existing)} completed runs from {OUT_JSON}", flush=True)
        except Exception as e:
            print(f"[WARN] Could not parse existing JSON: {e}", flush=True)

    rows = []
    t_all = time.time()
    base_cfg_dir = os.path.join(DP_INSTALL, "test", "ispd2005")

    for c in CIRCUITS:
        base_json = os.path.join(base_cfg_dir, f"{c}.json")
        for v in VARIANTS:
            if (c, v) in existing:
                r = existing[(c, v)]
                rows.append(r)
                print(
                    f"[SKIP-DONE] {c:9s} | {v:18s} | Final={r['final_hpwl_1e7']:.3f}e7 | moved={r['fixed_macros_moved']}",
                    flush=True,
                )
                continue

            pl_path = os.path.join(CUSTOM_PL_DIR, f"{c}_{v}.pl")
            if not os.path.exists(pl_path):
                print(f"[SKIP-MISSING] {pl_path}", flush=True)
                continue

            aux_path = make_custom_aux(c, v, pl_path, work_bench_dir)
            with open(base_json, "r") as f:
                cfg = json.load(f)

            cfg["aux_input"] = aux_path
            cfg["gpu"] = 0
            cfg["num_threads"] = 4 if c == "bigblue3" else NUM_THREADS
            cfg["global_place_flag"] = 1
            cfg["legalize_flag"] = 1
            cfg["detailed_place_flag"] = 1
            cfg["plot_flag"] = 0
            cfg["result_dir"] = os.path.join(OUT_DIR, f"{c}_{v}")

            tmp_json = f"/tmp/{c}_{v}.json"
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
            with open(os.path.join(OUT_DIR, f"{c}_{v}.log"), "w") as lf:
                lf.write(full_log)

            gp, lg, dp, ov = parse_hpwls(full_log)
            final_hpwl = dp if dp is not None else (lg if lg is not None else gp)
            out_pl = os.path.join(cfg["result_dir"], f"{c}_{v}", f"{c}_{v}.gp.pl")
            moved = verify_fixed_macros_preserved(pl_path, out_pl)

            # Remove bulky output .pl right after checking moved==0 to keep disk usage tiny
            if os.path.isdir(cfg["result_dir"]):
                shutil.rmtree(cfg["result_dir"], ignore_errors=True)

            row = {
                "circuit": c,
                "variant": v,
                "gp_hpwl": gp,
                "lg_hpwl": lg,
                "dp_hpwl": dp,
                "final_hpwl": final_hpwl,
                "final_hpwl_1e7": round(final_hpwl / 1e7, 4) if final_hpwl else None,
                "overflow": ov,
                "fixed_macros_moved": moved,
                "time_s": round(dt, 2),
                "exit_code": proc.returncode,
            }
            rows.append(row)
            save_results(rows)

            val_str = f"{final_hpwl/1e7:.3f}e7" if final_hpwl else "FAILED"
            print(
                f"{c:9s} | {v:18s} | Final={val_str:>10s} | GP={gp} LG={lg} DP={dp} | moved={moved} | {dt:5.1f}s | rc={proc.returncode}",
                flush=True,
            )

    print(f"\nALL DONE in {(time.time() - t_all)/60:.1f} min!", flush=True)
    print(f"Saved JSON: {OUT_JSON}", flush=True)
    print(f"Saved CSV : {OUT_CSV}", flush=True)


if __name__ == "__main__":
    main()
