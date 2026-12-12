"""Audit all 90 5-seed DREAMPlace runs (GP convergence, LG legality, DP legality, wHPWL stats)."""
import json
import os
import re
import numpy as np
from scipy.stats import wilcoxon

BASE = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(BASE, "WireMask-BBO/result/c2f_ca_10seed_1k/dreamplace_5seed_results.json")
LOG_DIR = os.path.join(BASE, "WireMask-BBO/result/c2f_ca_10seed_1k/dreamplace_runs_5seed")
PRIOR_LOG_DIR = os.path.join(BASE, "WireMask-BBO/result/c2f_ca_10seed_1k/dreamplace_runs")

CIRCUITS = ["adaptec1", "adaptec2", "adaptec3", "adaptec4", "bigblue1", "bigblue3"]
VARIANTS = ["WireMask-EA", "VarB_C2F_lam0", "VarC1_C2F_CA_0.10"]
SEEDS = [2023, 2024, 2025, 2026, 2027]


def parse_log_details(log_path):
    if not os.path.exists(log_path):
        return {}
    gp_iter = gp_hpwl = gp_ov = None
    in_legal = k_legal = avg_disp = None
    n_err = 0
    stop_msgs = []
    re_gp = re.compile(r"iteration\s+(\d+),.*wHPWL\s+([0-9.eE+-]+).*Overflow\s+([0-9.eE+-]+)", re.IGNORECASE)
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
                if m: in_legal = int(m.group(1))
            elif "K-Reorder legal flag" in ln:
                m = re_kL.search(ln)
                if m: k_legal = int(m.group(1))
            elif "average displace" in ln:
                m = re_disp.search(ln)
                if m: avg_disp = float(m.group(1))
            elif "[ERROR" in ln:
                n_err += 1
            low = ln.lower()
            if ("diverge" in low or "stop at" in low or "stops at" in low or "stop due to" in low or "nan" in low) and "stop_overflow" not in low and "stop_ratio" not in low:
                stop_msgs.append(ln.strip())
    diverged = (gp_ov is not None and gp_ov > 0.20) or any("diverge" in s.lower() or "nan" in s.lower() for s in stop_msgs)
    return {
        "gp_iter": gp_iter,
        "gp_hpwl_1e7": gp_hpwl,
        "gp_ov": gp_ov,
        "diverged": diverged,
        "in_legal": in_legal,
        "k_legal": k_legal,
        "avg_disp": avg_disp,
        "n_err": n_err,
        "stop_msgs": stop_msgs[:3],
    }


def main():
    rows = json.load(open(JSON_PATH))
    print(f"Total rows: {len(rows)}")
    bad_rc = [r for r in rows if r["exit_code"] != 0 or not r["dp_verified"] or r["fixed_macros_moved"] != 0]
    print(f"Bad rc/dp/moved: {len(bad_rc)}")

    print("\n--- Per-run log audit (diverged or overflow > 0.15 or K-Reorder legal=0 or high wHPWL) ---")
    by_cv = {}
    for r in rows:
        c, v, s = r["circuit"], r["variant"], r["seed"]
        if r.get("reused_from_best"):
            lp = os.path.join(PRIOR_LOG_DIR, f"{c}_{v}.log")
        else:
            lp = os.path.join(LOG_DIR, f"{c}_{v}_s{s}.log")
        det = parse_log_details(lp)
        r.update(det)
        by_cv.setdefault((c, v), []).append(r)
        if det.get("gp_ov") is None or det["gp_ov"] > 0.15 or det.get("diverged"):
            gp_ov_v = det.get("gp_ov") if det.get("gp_ov") is not None else -1.0
            gp_h_v = det.get("gp_hpwl_1e7") if det.get("gp_hpwl_1e7") is not None else -1.0
            disp_v = det.get("avg_disp") if det.get("avg_disp") is not None else -1.0
            print(
                f"  {c:8s} | {v:18s} | s={s} | GP_it={str(det.get('gp_iter')):>4s} "
                f"GP_ov={gp_ov_v:.4f} GP={gp_h_v:6.2f}e7 "
                f"Final={r['final_hpwl_1e7']:7.3f}e7 | disp={disp_v:7.1f} "
                f"| inL={det.get('in_legal')} kL={det.get('k_legal')} err={det.get('n_err')} "
                f"| msgs={det.get('stop_msgs')}"
            )

    print("\n--- 5-Seed Summary Table (ALL 5 seeds: Mean ± SD | Median [Min, Max] | GP-Conv Count) ---")
    header = f"{'Circuit':9s} | {'Variant':18s} | {'Mean ± SD (1e7)':>18s} | {'Median [Min, Max]':>24s} | {'Conv':>4s} | {'dMean/EA':>9s} | {'dMed/EA':>8s} | {'dMean/VarB':>10s}"
    print(header)
    print("-" * len(header))

    ea_means, vb_means, vc_means = [], [], []
    ea_meds, vb_meds, vc_meds = [], [], []
    ea_conv_means, vb_conv_means, vc_conv_means = [], [], []

    for c in CIRCUITS:
        vals_by_v = {}
        conv_by_v = {}
        for v in VARIANTS:
            rs = sorted(by_cv[(c, v)], key=lambda x: x["seed"])
            vals_by_v[v] = np.array([x["final_hpwl_1e7"] for x in rs])
            conv_by_v[v] = np.array([x["final_hpwl_1e7"] for x in rs if (x.get("gp_ov") is not None and x["gp_ov"] <= 0.15)])

        ea_m, ea_med = np.mean(vals_by_v["WireMask-EA"]), np.median(vals_by_v["WireMask-EA"])
        vb_m, vb_med = np.mean(vals_by_v["VarB_C2F_lam0"]), np.median(vals_by_v["VarB_C2F_lam0"])
        vc_m, vc_med = np.mean(vals_by_v["VarC1_C2F_CA_0.10"]), np.median(vals_by_v["VarC1_C2F_CA_0.10"])
        ea_means.append(ea_m); vb_means.append(vb_m); vc_means.append(vc_m)
        ea_meds.append(ea_med); vb_meds.append(vb_med); vc_meds.append(vc_med)
        ea_conv_means.append(np.mean(conv_by_v["WireMask-EA"]))
        vb_conv_means.append(np.mean(conv_by_v["VarB_C2F_lam0"]))
        vc_conv_means.append(np.mean(conv_by_v["VarC1_C2F_CA_0.10"]))

        for v in VARIANTS:
            arr = vals_by_v[v]
            m, sd, med = float(np.mean(arr)), float(np.std(arr)), float(np.median(arr))
            mn, mx = float(np.min(arr)), float(np.max(arr))
            nc = len(conv_by_v[v])
            dm_ea = (m - ea_m) / ea_m * 100.0
            dmed_ea = (med - ea_med) / ea_med * 100.0
            dm_vb = (m - vb_m) / vb_m * 100.0
            print(
                f"{c:9s} | {v:18s} | {m:7.3f} ± {sd:7.3f} | {med:7.3f} [{mn:6.2f}, {mx:6.2f}] | {nc}/5 | {dm_ea:+8.2f}% | {dmed_ea:+7.2f}% | {dm_vb:+9.2f}%"
            )
        # Matched-seed paired Wilcoxon p-values (n=5, min exact two-sided p=0.0625)
        p_c1_ea = float(wilcoxon(vals_by_v["VarC1_C2F_CA_0.10"] - vals_by_v["WireMask-EA"]).pvalue)
        p_c1_vb = float(wilcoxon(vals_by_v["VarC1_C2F_CA_0.10"] - vals_by_v["VarB_C2F_lam0"]).pvalue)
        w_ea = int(np.sum(vals_by_v["VarC1_C2F_CA_0.10"] < vals_by_v["WireMask-EA"]))
        w_vb = int(np.sum(vals_by_v["VarC1_C2F_CA_0.10"] < vals_by_v["VarB_C2F_lam0"]))
        print(
            f"  >> {c} paired seed wins (VarC1<EA: {w_ea}/5, p={p_c1_ea:.4f} | VarC1<VarB: {w_vb}/5, p={p_c1_vb:.4f}) "
            f"| Converged-only means: EA={np.mean(conv_by_v['WireMask-EA']):.3f}, VarB={np.mean(conv_by_v['VarB_C2F_lam0']):.3f}, VarC1={np.mean(conv_by_v['VarC1_C2F_CA_0.10']):.3f}"
        )
        print("-" * len(header))

    def geomean_ratio(num, den):
        return (float(np.exp(np.mean(np.log(np.asarray(num) / np.asarray(den))))) - 1.0) * 100.0

    print("\n--- 6-Chip Geomean Summaries ---")
    print(f"All-5-seed Mean   geomean: VarC1 vs EA = {geomean_ratio(vc_means, ea_means):+.2f}% | VarC1 vs VarB = {geomean_ratio(vc_means, vb_means):+.2f}% | VarB vs EA = {geomean_ratio(vb_means, ea_means):+.2f}%")
    print(f"All-5-seed Median geomean: VarC1 vs EA = {geomean_ratio(vc_meds, ea_meds):+.2f}% | VarC1 vs VarB = {geomean_ratio(vc_meds, vb_meds):+.2f}% | VarB vs EA = {geomean_ratio(vb_meds, ea_meds):+.2f}%")
    print(f"GP-Converged-only geomean: VarC1 vs EA = {geomean_ratio(vc_conv_means, ea_conv_means):+.2f}% | VarC1 vs VarB = {geomean_ratio(vc_conv_means, vb_conv_means):+.2f}% | VarB vs EA = {geomean_ratio(vb_conv_means, ea_conv_means):+.2f}%")

    # Pooled matched-seed sign/Wilcoxon across all 30 matched chip-seed pairs (for info)
    all_ea = np.concatenate([np.array([x["final_hpwl_1e7"] for x in sorted(by_cv[(c, "WireMask-EA")], key=lambda x: x["seed"])]) for c in CIRCUITS])
    all_vb = np.concatenate([np.array([x["final_hpwl_1e7"] for x in sorted(by_cv[(c, "VarB_C2F_lam0")], key=lambda x: x["seed"])]) for c in CIRCUITS])
    all_vc = np.concatenate([np.array([x["final_hpwl_1e7"] for x in sorted(by_cv[(c, "VarC1_C2F_CA_0.10")], key=lambda x: x["seed"])]) for c in CIRCUITS])
    print(f"Total matched seed pairs (30): VarC1 < EA on {int(np.sum(all_vc < all_ea))}/30 | VarC1 < VarB on {int(np.sum(all_vc < all_vb))}/30")
    print(f"Total GP-converged runs (ov<=0.15): EA={sum(len([x for x in by_cv[(c,'WireMask-EA')] if (x.get('gp_ov') or 1)<=0.15]) for c in CIRCUITS)}/30 | VarB={sum(len([x for x in by_cv[(c,'VarB_C2F_lam0')] if (x.get('gp_ov') or 1)<=0.15]) for c in CIRCUITS)}/30 | VarC1={sum(len([x for x in by_cv[(c,'VarC1_C2F_CA_0.10')] if (x.get('gp_ov') or 1)<=0.15]) for c in CIRCUITS)}/30")


if __name__ == "__main__":
    main()
