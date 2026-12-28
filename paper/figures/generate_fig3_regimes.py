"""Generate Figure 3 (Operating Regimes & Weight Sensitivity) for ACL 2026 Paper 2."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = Path(__file__).resolve().parent

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 1.0,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 2.55), dpi=300)

# Panel (a): Mixed ID/OOD Stream (Qwen2.5-7B MixSNIPS Test -> BlendSNIPS ZO)
x = np.array([0, 10, 25, 50, 75, 100])
ax1.plot(x, [95.95, 95.44, 94.67, 93.38, 92.09, 90.81], "o--", color="#64748B", lw=1.5, ms=4.5, label="View D")
ax1.plot(x, [96.45, 95.78, 94.76, 93.08, 91.39, 89.70], "s--", color="#94A3B8", lw=1.5, ms=4.5, label="View G")
ax1.plot(x, [96.63, 96.25, 95.68, 94.72, 93.77, 92.82], "^-.", color="#D97706", lw=1.8, ms=5.0, label="Linear MoE")
ax1.plot(x, [97.27, 96.80, 96.10, 94.93, 93.76, 92.59], "d-", color="#2563EB", lw=2.2, ms=5.2, label="Margin PoE")
ax1.plot(x, [96.91, 96.59, 96.11, 95.31, 94.51, 93.71], "o-", color="#059669", lw=2.4, ms=5.5, label="CompPoE Full")
ax1.plot(x, [96.73, 96.47, 96.07, 95.41, 94.76, 94.10], "v:", color="#DC2626", lw=1.8, ms=5.0, label="Subset Always-D")

ax1.axvspan(0, 24.3, color="#EFF6FF", alpha=0.65, zorder=0)
ax1.axvspan(24.3, 31.6, color="#ECFDF5", alpha=0.80, zorder=0)
ax1.axvspan(31.6, 100, color="#FEF2F2", alpha=0.45, zorder=0)
ax1.axvline(24.3, color="#2563EB", ls=":", lw=1.0, alpha=0.75)
ax1.axvline(31.6, color="#DC2626", ls=":", lw=1.0, alpha=0.75)

ax1.text(12.0, 98.18, "PoE", fontsize=9.2, ha="center", va="top", color="#1D4ED8", fontweight="bold")
ax1.text(28.0, 97.62, "Full", fontsize=8.8, ha="center", va="top", color="#047857", fontweight="bold")
ax1.text(66.5, 98.18, "Always-D (Full = minimax regret)", fontsize=9.0, ha="center", va="top", color="#B91C1C", fontweight="bold")
ax1.set_title("(a) Mixed ID/OOD Stream (Qwen2.5 SNIPS \u2192 ZO)", fontsize=10.6, fontweight="bold", pad=7)
ax1.set_xlabel("OOD Traffic Share q (%)", fontsize=10.0)
ax1.set_ylabel("Intent Accuracy (%)", fontsize=10.0)
ax1.set_xticks(x)
ax1.set_ylim(89.0, 98.55)
ax1.tick_params(labelsize=9.2)
ax1.grid(True, ls=":", alpha=0.45)
ax1.legend(loc="lower left", fontsize=8.6, frameon=True, framealpha=0.96, ncol=2, handlelength=1.45, columnspacing=0.6, borderpad=0.35, labelspacing=0.25)

# Panel (b): Parameter-Free Lambda Sensitivity
lams = [0.25, 0.5, 1.0, 2.0, 4.0]
xi = np.arange(len(lams))
curves = [
    ("Llama SNIPS", [85.13, 85.99, 86.45, 85.95, 85.68], "#2563EB", "o-"),
    ("Qwen SNIPS", [85.31, 86.08, 86.72, 86.58, 85.99], "#059669", "s-"),
    ("Llama Bl.SNIPS", [93.58, 93.96, 94.00, 93.31, 92.73], "#0D9488", "^--"),
    ("Llama NLU++", [69.26, 70.72, 72.60, 73.06, 72.25], "#7C3AED", "d-"),
    ("Qwen NLU++", [69.35, 70.78, 71.37, 72.05, 72.05], "#D97706", "v--"),
    ("Llama ATIS", [54.23, 56.76, 59.90, 61.11, 60.75], "#DB2777", "P-"),
    ("Llama Bl.ATIS", [73.78, 73.42, 73.51, 72.71, 71.73], "#DC2626", "x:"),
]
ax2.axvline(2, color="#334155", ls="--", lw=1.1, alpha=0.75)
ax2.axhline(0, color="#94A3B8", ls="-", lw=0.85, alpha=0.65)
for lbl, vals, col, fmt in curves:
    rel = [v - vals[2] for v in vals]
    ax2.plot(xi, rel, fmt, color=col, lw=1.8, ms=5.0, label=lbl)
ax2.text(2.08, 1.58, r"$\lambda=1$ (ours)", fontsize=9.2, color="#1E293B", fontweight="bold")
ax2.set_title(r"(b) Log-Linear Weight Sweep ($\ell_D + \lambda\ell_G$)", fontsize=10.6, fontweight="bold", pad=7)
ax2.set_xlabel(r"View G Weight $\lambda$ (log scale)", fontsize=10.0)
ax2.set_ylabel(r"$\Delta$ Accuracy vs. $\lambda=1$ (pp)", fontsize=10.0)
ax2.set_xticks(xi)
ax2.set_xticklabels(["0.25", "0.5", "1.0", "2.0", "4.0"])
ax2.set_ylim(-6.2, 2.15)
ax2.tick_params(labelsize=9.2)
ax2.grid(True, ls=":", alpha=0.45)
ax2.legend(loc="lower right", fontsize=8.4, frameon=True, framealpha=0.96, ncol=2, handlelength=1.4, columnspacing=0.5, borderpad=0.32, labelspacing=0.24)

fig.tight_layout(pad=0.75)
out = OUT_DIR / "fig3_operating_regimes.pdf"
fig.savefig(out, bbox_inches="tight")
print("Saved crisp large-font Figure 3:", out)
