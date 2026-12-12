"""Audit all 180 10-seed DREAMPlace runs (2023-2032) and pre-registered 2028-2032 holdout."""
import json
import os
import re
import numpy as np
from scipy.stats import binomtest, wilcoxon

BASE = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(BASE, "WireMask-BBO/result/c2f_ca_10seed_1k/dreamplace_10seed_results.json")
LOG_DIR = os.path.join(BASE, "WireMask-BBO/result/c2f_ca_10seed_1k/dreamplace_runs_5seed")
PRIOR_LOG_DIR = os.path.join(BASE, "WireMask-BBO/result/c2f_ca_10seed_1k/dreamplace_runs")

CIRCUITS = ["adaptec1", "adaptec2", "adaptec3", "adaptec4", "bigblue1", "bigblue3"]
VARIANTS = ["WireMask-EA", "VarB_C2F_lam0", "VarC1_C2F_CA_0.10"]


def parse_log_details(log_path):
    if not os.path.exists(log_path):
        return {}
    gp_iter = gp_hpwl = gp_ov = None
    in_legal = k_legal = avg_disp = None
    n_err = 0
    stop_msgs = []
    re_gp = re.compile(
        r"iteration\s+(\d+),.*wHPWL\s+([0-9.eE+-]+).*Overflow\s+([0-9.eE+-]+)",
        re.IGNORECASE,
    )
    re_inL = re.compile(r"ABCDPlace input legal flag\s*=\s*(\d+)")
    re_kL = re.compile(r"K-Reorder legal flag\s*=\s*(\d+)")
    re_disp = re.compile(r"average displace\s*=\s*([0-9.eE+-]+)")
    with open(log_path, errors="ignore") as f:
        for ln in f:
            if "overflow" in ln.lower() and "iteration" in ln and "wHPWL" in ln:
                m = re_gp.search(ln)
                if m:
                    gp_iter = int(m.group(1))
                    gp_hpwl = float(m.group(2)) / 1e7
                    gp_ov = float(m.group(3))
            elif "ABCDPlace input legal flag" in ln:
                m = re_inL.search(ln)
                if m:
                    in_legal = int(m.group(1))
            elif "K-Reorder legal flag" in ln:
                m = re_kL.search(ln)
                if m:
                    k_legal = int(m.group(1))
            elif "average displace" in ln:
                m = re_disp.search(ln)
                if m:
                    avg_disp = float(m.group(1))
            elif "[ERROR" in ln:
                n_err += 1
            low = ln.lower()
            if (
                "diverge" in low
                or "stop at" in low
                or "stops at" in low
                or "stop due to" in low
                or "nan" in low
            ) and "stop_overflow" not in low and "stop_ratio" not in low:
                stop_msgs.append(ln.strip())
    return {
        "gp_iter": gp_iter,
        "gp_hpwl_1e7": gp_hpwl,
        "gp_ov": gp_ov,
        "in_legal": in_legal,
        "k_legal": k_legal,
        "avg_disp": avg_disp,
        "n_err": n_err,
        "stop_msgs": stop_msgs[:3],
    }


def holm_adjust(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def mcnemar_exact(a_pass, b_pass):
    # b01: a passes, b fails; b10: a fails, b passes
    b01 = int(np.sum(a_pass & (~b_pass)))
    b10 = int(np.sum((~a_pass) & b_pass))
    n = b01 + b10
    p = float(binomtest(min(b01, b10), n, 0.5).pvalue) if n > 0 else 1.0
    return b01, b10, p


def geomean_ratio(num, den):
    return (float(np.exp(np.mean(np.log(np.asarray(num) / np.asarray(den))))) - 1.0) * 100.0


def analyze_subset(rows, label, seeds_subset):
    print(f"\n{'=' * 110}")
    print(f"ANALYSIS: {label} (seeds {min(seeds_subset)}-{max(seeds_subset)}, n={len(seeds_subset)}/circuit, {len(rows)} runs)")
    print(f"{'=' * 110}")

    by_cv = {}
    for r in rows:
        by_cv.setdefault((r["circuit"], r["variant"]), []).append(r)

    # Overflow threshold sensitivity
    print("\n[Overflow threshold sensitivity]")
    for thr in [0.07, 0.08, 0.10, 0.15, 0.20]:
        cnts = {}
        for v in VARIANTS:
            cnts[v] = sum(
                1 for c in CIRCUITS for x in by_cv[(c, v)]
                if x["eff_ov"] is not None and x["eff_ov"] <= thr
            )
        tot = len(CIRCUITS) * len(seeds_subset)
        print(
            f"  ov <= {thr:.2f}: EA={cnts['WireMask-EA']}/{tot} ({100*cnts['WireMask-EA']/tot:.1f}%) | "
            f"VarB={cnts['VarB_C2F_lam0']}/{tot} ({100*cnts['VarB_C2F_lam0']/tot:.1f}%) | "
            f"VarC1={cnts['VarC1_C2F_CA_0.10']}/{tot} ({100*cnts['VarC1_C2F_CA_0.10']/tot:.1f}%)"
        )

    # Matched-pair McNemar at stock stop_overflow <= 0.07 (and 0.15 for check)
    for thr in [0.07, 0.15]:
        ea_p = np.array([x["eff_ov"] <= thr for c in CIRCUITS for x in sorted(by_cv[(c, "WireMask-EA")], key=lambda r: r["seed"])])
        vb_p = np.array([x["eff_ov"] <= thr for c in CIRCUITS for x in sorted(by_cv[(c, "VarB_C2F_lam0")], key=lambda r: r["seed"])])
        vc_p = np.array([x["eff_ov"] <= thr for c in CIRCUITS for x in sorted(by_cv[(c, "VarC1_C2F_CA_0.10")], key=lambda r: r["seed"])])
        b01_ea, b10_ea, p_ea = mcnemar_exact(vc_p, ea_p)
        b01_vb, b10_vb, p_vb = mcnemar_exact(vc_p, vb_p)
        # Pooled vs unregularized (comparing VarC1 against EA and VarB on matched seeds: 2*N pairs)
        vc_dup = np.concatenate([vc_p, vc_p])
        unreg = np.concatenate([ea_p, vb_p])
        b01_u, b10_u, p_u = mcnemar_exact(vc_dup, unreg)
        print(
            f"  McNemar (ov<={thr:.2f}): "
            f"VarC1 vs EA ({b01_ea}:{b10_ea}, p={p_ea:.4f}) | "
            f"VarC1 vs VarB ({b01_vb}:{b10_vb}, p={p_vb:.4f}) | "
            f"VarC1 vs pooled lam=0 ({b01_u}:{b10_u}, p={p_u:.4f})"
        )

    # Per-circuit table
    print("\n[Per-circuit summary (stock stop_overflow <= 0.07)]")
    hdr = (
        f"{'Circuit':9s} | {'Variant':18s} | {'All Mean ± SD':>16s} | {'Median [Min, Max]':>23s} | "
        f"{'Conv':>5s} | {'Conv Mean':>9s} | {'dAll/EA':>8s} | {'dConv/EA':>8s} | {'dAll/VB':>8s} | {'dConv/VB':>8s}"
    )
    print(hdr)
    print("-" * len(hdr))

    ea_m_l, vb_m_l, vc_m_l = [], [], []
    ea_med_l, vb_med_l, vc_med_l = [], [], []
    ea_cm_l, vb_cm_l, vc_cm_l = [], [], []
    p_ea_raw, p_vb_raw = [], []
    wins_ea_l, wins_vb_l = [], []

    for c in CIRCUITS:
        vals = {}
        cvals = {}
        for v in VARIANTS:
            rs = sorted(by_cv[(c, v)], key=lambda x: x["seed"])
            vals[v] = np.array([x["final_hpwl_1e7"] for x in rs])
            cvals[v] = np.array([x["final_hpwl_1e7"] for x in rs if x["eff_ov"] <= 0.07])

        ea_m, vb_m, vc_m = np.mean(vals["WireMask-EA"]), np.mean(vals["VarB_C2F_lam0"]), np.mean(vals["VarC1_C2F_CA_0.10"])
        ea_med, vb_med, vc_med = np.median(vals["WireMask-EA"]), np.median(vals["VarB_C2F_lam0"]), np.median(vals["VarC1_C2F_CA_0.10"])
        ea_cm, vb_cm, vc_cm = np.mean(cvals["WireMask-EA"]), np.mean(cvals["VarB_C2F_lam0"]), np.mean(cvals["VarC1_C2F_CA_0.10"])
        ea_m_l.append(ea_m); vb_m_l.append(vb_m); vc_m_l.append(vc_m)
        ea_med_l.append(ea_med); vb_med_l.append(vb_med); vc_med_l.append(vc_med)
        ea_cm_l.append(ea_cm); vb_cm_l.append(vb_cm); vc_cm_l.append(vc_cm)

        for v in VARIANTS:
            arr = vals[v]
            carr = cvals[v]
            m, sd, med = float(np.mean(arr)), float(np.std(arr)), float(np.median(arr))
            mn, mx = float(np.min(arr)), float(np.max(arr))
            cm = float(np.mean(carr))
            da_ea = (m - ea_m) / ea_m * 100.0
            dc_ea = (cm - ea_cm) / ea_cm * 100.0
            da_vb = (m - vb_m) / vb_m * 100.0
            dc_vb = (cm - vb_cm) / vb_cm * 100.0
            print(
                f"{c:9s} | {v:18s} | {m:6.2f} ± {sd:7.2f} | {med:6.2f} [{mn:5.2f}, {mx:6.2f}] | "
                f"{len(carr):2d}/{len(arr):<2d} | {cm:9.3f} | {da_ea:+7.2f}% | {dc_ea:+7.2f}% | {da_vb:+7.2f}% | {dc_vb:+7.2f}%"
            )

        pe = float(wilcoxon(vals["VarC1_C2F_CA_0.10"] - vals["WireMask-EA"]).pvalue)
        pv = float(wilcoxon(vals["VarC1_C2F_CA_0.10"] - vals["VarB_C2F_lam0"]).pvalue)
        we = int(np.sum(vals["VarC1_C2F_CA_0.10"] < vals["WireMask-EA"]))
        wv = int(np.sum(vals["VarC1_C2F_CA_0.10"] < vals["VarB_C2F_lam0"]))
        p_ea_raw.append(pe); p_vb_raw.append(pv)
        wins_ea_l.append(we); wins_vb_l.append(wv)
        print("-" * len(hdr))

    p_ea_holm = holm_adjust(p_ea_raw)
    p_vb_holm = holm_adjust(p_vb_raw)
    print("\n[Per-circuit exact paired Wilcoxon signed-rank + Holm-Bonferroni (m=6)]")
    for i, c in enumerate(CIRCUITS):
        print(
            f"  {c:9s}: VarC1<EA {wins_ea_l[i]:2d}/{len(seeds_subset)} (p={p_ea_raw[i]:.4f}, p_Holm={p_ea_holm[i]:.4f}) | "
            f"VarC1<VarB {wins_vb_l[i]:2d}/{len(seeds_subset)} (p={p_vb_raw[i]:.4f}, p_Holm={p_vb_holm[i]:.4f})"
        )

    print("\n[6-Chip Geometric Mean Summaries]")
    print(
        f"  All-seed Mean   geomean: VarC1 vs EA = {geomean_ratio(vc_m_l, ea_m_l):+.2f}% | "
        f"VarC1 vs VarB = {geomean_ratio(vc_m_l, vb_m_l):+.2f}% | "
        f"VarB vs EA = {geomean_ratio(vb_m_l, ea_m_l):+.2f}%"
    )
    print(
        f"  All-seed Median geomean: VarC1 vs EA = {geomean_ratio(vc_med_l, ea_med_l):+.2f}% | "
        f"VarC1 vs VarB = {geomean_ratio(vc_med_l, vb_med_l):+.2f}% | "
        f"VarB vs EA = {geomean_ratio(vb_med_l, ea_med_l):+.2f}%"
    )
    print(
        f"  Conv (<=0.07)   geomean: VarC1 vs EA = {geomean_ratio(vc_cm_l, ea_cm_l):+.2f}% | "
        f"VarC1 vs VarB = {geomean_ratio(vc_cm_l, vb_cm_l):+.2f}% | "
        f"VarB vs EA = {geomean_ratio(vb_cm_l, ea_cm_l):+.2f}%"
    )
    tot_pairs = len(CIRCUITS) * len(seeds_subset)
    print(
        f"  Total matched pairs ({tot_pairs}): VarC1 < EA on {sum(wins_ea_l)}/{tot_pairs} | "
        f"VarC1 < VarB on {sum(wins_vb_l)}/{tot_pairs}"
    )


def main():
    rows = json.load(open(JSON_PATH))
    print(f"Total rows: {len(rows)}")
    bad = [r for r in rows if r["exit_code"] != 0 or not r["dp_verified"] or r["fixed_macros_moved"] != 0]
    print(f"Bad rc/dp/moved: {len(bad)}")

    print("\n--- All non-converged runs (eff_ov > 0.07) across all 180 runs ---")
    for r in rows:
        c, v, s = r["circuit"], r["variant"], r["seed"]
        lp = os.path.join(PRIOR_LOG_DIR, f"{c}_{v}.log") if r.get("reused_from_best") else os.path.join(LOG_DIR, f"{c}_{v}_s{s}.log")
        det = parse_log_details(lp)
        r.update(det)
        r["eff_ov"] = det["gp_ov"] if det.get("gp_ov") is not None else r.get("overflow")
        if r["eff_ov"] is None or r["eff_ov"] > 0.07:
            print(
                f"  {c:9s} | {v:18s} | s={s} | GP_it={str(det.get('gp_iter')):>4s} "
                f"| ov={r['eff_ov']:.4f} | Final={r['final_hpwl_1e7']:7.3f}e7 | disp={det.get('avg_disp')} | msgs={det.get('stop_msgs')}"
            )

    holdout = [r for r in rows if r["seed"] >= 2028]
    analyze_subset(holdout, "PRE-REGISTERED CONFIRMATORY HOLDOUT", [2028, 2029, 2030, 2031, 2032])
    analyze_subset(rows, "FULL 10-SEED EVALUATION", list(range(2023, 2033)))


if __name__ == "__main__":
    main()
