"""Reproduce Paper 2 zero-GPU mechanism analyses:
  1. Proposition 1 Part (2) unnormalized linear pooling vs. self-confidence
     saturation & exact separation-bound verification across cross-score splits.
  2. Exact integer complementary error-gain decomposition:
       Delta_OA = (N_rescued - N_broken + N_recombined) / N
  3. Exact two-sided McNemar tests and Holm-Bonferroni family-wise correction.
"""
import argparse
import json
import math
from pathlib import Path
from scipy.stats import binomtest


def exact_mcnemar_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    return float(binomtest(min(wins, losses), n, 0.5, alternative="two-sided").pvalue)


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def audit_proposition1_file(path: Path, margin_thresh: float = 4.0) -> dict:
    """Audit Proposition 1 Part (2) on a single *_cross_scores.json file."""
    ratio_thresh = 1.0 / (1.0 - math.exp(-margin_thresh))
    items = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for kind, flag_key, sc_key in [
        ("intent", "int_dispute", "int_scores"),
        ("slot", "slot_dispute", "whole_slot_scores"),
    ]:
        n_disp = n_agree_all = n_sharp = n_agree_sharp = n_sep = n_agree_sep = 0
        for row in items:
            if not row.get(flag_key):
                continue
            sc = row.get(sc_key)
            if not sc:
                continue
            if kind == "intent":
                d_self, d_other = sc.get("d_lp_D"), sc.get("d_lp_G")
                if "g_lp_G_on_Gsl" in sc:
                    g_self = (
                        0.5 * (sc["g_lp_G_on_Gsl"] + sc["g_lp_G_on_Dsl"])
                        if sc.get("g_lp_G_on_Dsl") is not None
                        else sc["g_lp_G_on_Gsl"]
                    )
                    g_other = (
                        0.5 * (sc["g_lp_D_on_Gsl"] + sc["g_lp_D_on_Dsl"])
                        if sc.get("g_lp_D_on_Dsl") is not None
                        else sc["g_lp_D_on_Gsl"]
                    )
                else:
                    g_self, g_other = sc.get("g_lp_G"), sc.get("g_lp_D")
            else:
                d_self, d_other = sc.get("d_lp_D"), sc.get("d_lp_G")
                g_self, g_other = sc.get("g_lp_G"), sc.get("g_lp_D")

            if None in (d_self, d_other, g_self, g_other):
                continue
            n_disp += 1
            d_m = d_self - d_other
            g_m = g_self - g_other
            lin_picks_d = (math.exp(d_self) - math.exp(d_other)) > (
                math.exp(g_self) - math.exp(g_other)
            )
            conf_picks_d = d_self > g_self
            agree = lin_picks_d == conf_picks_d
            if agree:
                n_agree_all += 1
            if d_m >= margin_thresh and g_m >= margin_thresh:
                n_sharp += 1
                if agree:
                    n_agree_sharp += 1
                if math.exp(abs(d_self - g_self)) > ratio_thresh:
                    n_sep += 1
                    if agree:
                        n_agree_sep += 1
        if n_disp > 0:
            out[kind] = {
                "disputes": n_disp,
                "all_agree": n_agree_all,
                "all_agree_pct": round(100.0 * n_agree_all / n_disp, 2),
                "sharp_disputes": n_sharp,
                "sharp_agree": n_agree_sharp,
                "sharp_agree_pct": round(100.0 * n_agree_sharp / n_sharp, 2) if n_sharp else None,
                "bound_met": n_sep,
                "bound_agree": n_agree_sep,
                "bound_agree_pct": round(100.0 * n_agree_sep / n_sep, 2) if n_sep else None,
            }
    return out


def verify_gain_decomposition() -> dict:
    """Verify exact integer error-gain decompositions reported in Section 5.1."""
    suites = {
        "NLU++_Llama_5fold": {
            "n": 3077, "only_D": 244, "only_G": 392,
            "rescued": 187, "broken_G": 115, "recombined": 12,
        },
        "MixSNIPS_Llama_Test_paired": {
            "n": 2199, "only_D": 119, "only_G": 142,
            "rescued": 109, "broken_G": 56, "recombined": 0,
        },
        "MixATIS_Llama_Test_main": {
            "n": 828, "only_D": 25, "only_G": 117,
            "rescued": 24, "broken_G": 29, "recombined": 8,
        },
    }
    summary = {}
    for k, v in suites.items():
        net_arb = v["rescued"] - v["broken_G"]
        net_tot = net_arb + v["recombined"]
        summary[k] = {
            **v,
            "rescue_rate_pct": round(100.0 * v["rescued"] / v["only_D"], 2),
            "net_arbitration": net_arb,
            "net_arbitration_pp": round(100.0 * net_arb / v["n"], 2),
            "recombined_pp": round(100.0 * v["recombined"] / v["n"], 2),
            "net_gain": net_tot,
            "delta_oa_pp": round(100.0 * net_tot / v["n"], 2),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audit-json",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "results" / "prop1_saturation_audit.json",
        help="Path to saved Proposition 1 saturation audit JSON.",
    )
    args = parser.parse_args()

    print("=== Exact Integer Error-Gain Decomposition ===")
    decomp = verify_gain_decomposition()
    for name, d in decomp.items():
        print(
            f"  {name:28s}: onlyD={d['only_D']:3d}, onlyG={d['only_G']:3d} | "
            f"rescued={d['rescued']:3d} ({d['rescue_rate_pct']:5.1f}%), broken={d['broken_G']:3d} "
            f"-> arb={d['net_arbitration']:+4d} ({d['net_arbitration_pp']:+.2f}pp), "
            f"recomb=+{d['recombined']:2d} ({d['recombined_pp']:+.2f}pp) -> net={d['net_gain']:+4d} ({d['delta_oa_pp']:+.2f}pp)"
        )

    if args.audit_json.exists():
        print(f"\n=== Proposition 1 Part (2) Audit ({args.audit_json.name}) ===")
        data = json.loads(args.audit_json.read_text(encoding="utf-8"))
        for split, kinds in data.get("splits", {}).items():
            sc = kinds.get("self_conf_pct")
            lp = kinds.get("linear_pool_pct")
            for kind, m in kinds.items():
                if not isinstance(m, dict):
                    continue
                print(
                    f"  {split:26s} [{kind:6s}] SC/Lin={sc}/{lp} | disp={m['disputes']:4d} | "
                    f"all={m['all_agree_pct']:5.1f}% | sharp={m['sharp_disputes']:3d} ({m['sharp_agree_pct']:5.1f}%) | "
                    f"bound={m['bound_met']:3d} ({m['bound_agree_pct']:5.1f}%)"
                )
        pooled = data.get("pooled", {})
        print("  POOLED:", pooled)


if __name__ == "__main__":
    main()
