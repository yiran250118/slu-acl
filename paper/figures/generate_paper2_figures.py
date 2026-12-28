"""Generate crisp, publication-grade ACL vector figures for Paper 2 (CompPoE)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

OUT_DIR = Path(__file__).resolve().parent

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.85,
})

BLUE_DARK = "#1E4E8C"
BLUE_MID = "#3B82C4"
BLUE_LIGHT = "#EAF2FB"
CORAL_DARK = "#B84A27"
CORAL_MID = "#E07A5F"
CORAL_LIGHT = "#FDF0EC"
GREEN_DARK = "#1F6E50"
GREEN_MID = "#3B9B72"
GREEN_LIGHT = "#E9F6F0"
SLATE_DARK = "#1E293B"
SLATE_MID = "#475569"
SLATE_LIGHT = "#F1F5F9"
SLATE_BORDER = "#94A3B8"
GOLD_DARK = "#9A6700"
GOLD_LIGHT = "#FEF8E6"


def box(ax, x, y, w, h, fc, ec, lw=1.0, r=0.5, ls="-", zorder=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def arrow(ax, x0, y0, x1, y1, color=SLATE_DARK, lw=1.2, style="-|>", rad=0.0, ls="-", zorder=5):
    a = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle=style, mutation_scale=11,
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=zorder,
    )
    ax.add_patch(a)
    return a


def make_fig1_overview():
    """Single-column Page 1 overview figure: (a) concrete complementarity, (b) benchmark gains."""
    fig = plt.figure(figsize=(4.4, 4.55), dpi=300)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.15, 1.0], hspace=0.28)

    # --- Panel (a): Concrete 3-intent BlendATIS complementarity schematic ---
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(0.5, 99, "(a) Complementary Error Modes on a 3-Intent Query",
            fontsize=9.4, fontweight="bold", color=SLATE_DARK, va="top")

    # Input utterance box
    box(ax, 0.5, 67, 99, 25, SLATE_LIGHT, SLATE_BORDER, lw=0.9, r=2.0)
    ax.text(3.0, 88.5, "BlendATIS K=3 Query:", fontsize=7.6, fontweight="bold", color=SLATE_MID, va="top")
    ax.text(3.0, 79.8, "“while telling me about the [m80] aircraft list airports", fontsize=7.5, color=SLATE_DARK, va="top")
    ax.text(3.0, 72.0, " after how many [canadian airlines] flights use [dh8]”", fontsize=7.5, color=SLATE_DARK, va="top")

    # Left card: View D
    box(ax, 0.5, 23, 48.0, 36.5, BLUE_LIGHT, BLUE_DARK, lw=1.05, r=2.0)
    ax.text(24.5, 56.5, "View D: Echo BIO-CRF", fontsize=7.9, fontweight="bold", color=BLUE_DARK, ha="center", va="top")
    ax.text(3.0, 47.0, "✓ All 3 intents (parallel):", fontsize=7.1, color=GREEN_DARK, va="top")
    ax.text(3.0, 39.2, "  {aircraft, airport, qty}", fontsize=6.9, family="monospace", color=SLATE_DARK, va="top")
    ax.text(3.0, 30.2, "✗ Weaker span boundaries", fontsize=7.1, color=CORAL_DARK, va="top")

    # Right card: View G
    box(ax, 51.5, 23, 48.0, 36.5, CORAL_LIGHT, CORAL_DARK, lw=1.05, r=2.0)
    ax.text(75.5, 56.5, "View G: Slots-First JSON", fontsize=7.9, fontweight="bold", color=CORAL_DARK, ha="center", va="top")
    ax.text(54.0, 47.0, "✓ Crisp joint slot spans", fontsize=7.1, color=GREEN_DARK, va="top")
    ax.text(54.0, 39.2, "✗ Stops early at K=2:", fontsize=7.1, color=CORAL_DARK, va="top")
    ax.text(54.0, 30.2, "  [aircraft, airport]", fontsize=6.9, family="monospace", color=SLATE_DARK, va="top")

    arrow(ax, 24.5, 67.0, 24.5, 59.5, color=BLUE_DARK, lw=1.15)
    arrow(ax, 75.5, 67.0, 75.5, 59.5, color=CORAL_DARK, lw=1.15)
    arrow(ax, 24.5, 23.0, 39.0, 15.5, color=BLUE_DARK, lw=1.15)
    arrow(ax, 75.5, 23.0, 61.0, 15.5, color=CORAL_DARK, lw=1.15)

    # CompPoE outcome bar
    box(ax, 0.5, 0.8, 99.0, 14.5, GREEN_LIGHT, GREEN_DARK, lw=1.15, r=2.0)
    ax.text(50.0, 8.0, "CompPoE (1 LLM): Margin PoE + Verify  →  ✓ Exact Spans & 3 Intents",
            fontsize=6.3, fontweight="bold", color=GREEN_DARK, ha="center", va="center")

    # --- Panel (b): Empirical accuracy gains across regimes (Llama-3.1-8B BIO-CRF) ---
    ax2 = fig.add_subplot(gs[1])
    regimes = ["MixATIS\nTest OA", "MixSNIPS\nTest OA", "BlendATIS\nK=3 IA", "NLU++\n5-Fold OA"]
    vd_vals = [48.4, 83.0, 68.1, 65.1]
    vg_vals = [59.5, 84.0, 53.5, 69.9]
    cp_vals = [59.9, 86.3, 72.4, 72.6]

    x = np.arange(len(regimes))
    w = 0.255
    b1 = ax2.bar(x - w, vd_vals, width=w, color=BLUE_MID, edgecolor=BLUE_DARK, linewidth=0.65, label="View D (BIO-CRF)")
    b2 = ax2.bar(x,     vg_vals, width=w, color=CORAL_MID, edgecolor=CORAL_DARK, linewidth=0.65, label="View G (JSON)")
    b3 = ax2.bar(x + w, cp_vals, width=w, color=GREEN_MID, edgecolor=GREEN_DARK, linewidth=0.75, label="CompPoE (Ours)")

    for bars, col, fw in [(b1, BLUE_DARK, "normal"), (b2, CORAL_DARK, "normal"), (b3, GREEN_DARK, "bold")]:
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=6.9, color=col, fontweight=fw)

    ax2.set_title("(b) Accuracy Across ID, OOD, and Realistic Dialogue (Llama-3.1-8B)",
                  fontsize=8.9, fontweight="bold", color=SLATE_DARK, loc="left", pad=19)
    ax2.set_xticks(x)
    ax2.set_xticklabels(regimes, fontsize=8.0, color=SLATE_DARK)
    ax2.set_ylabel("Accuracy (%)", fontsize=8.4, color=SLATE_DARK)
    ax2.set_ylim(38, 96)
    ax2.set_yticks([40, 55, 70, 85])
    ax2.tick_params(axis="y", labelsize=7.8)
    ax2.yaxis.grid(True, linestyle="--", linewidth=0.55, alpha=0.55, color=SLATE_BORDER)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), frameon=True, facecolor="white",
               edgecolor="#CBD5E1", fontsize=7.3, ncol=3, columnspacing=0.9, handletextpad=0.35, borderpad=0.25)

    fig.subplots_adjust(left=0.13, right=0.98, top=0.97, bottom=0.10)
    fig.savefig(OUT_DIR / "fig1_comppoe_overview.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT_DIR / "fig1_comppoe_overview.png", dpi=260, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def make_fig2_architecture():
    """Full-width ACL architecture diagram (NSA Fig. 2 clean flat-vector engineering style)."""
    fig, ax = plt.subplots(figsize=(9.2, 3.45), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 41)
    ax.axis("off")

    # Stage headers with clean spacing
    headers = [
        (0.5, 13.0, "1. Input"),
        (15.2, 45.8, "2. Single Frozen LLM (17.9 GiB) + Isolated LoRAs"),
        (62.8, 36.7, "3. Disagreement-Gated Reconciliation"),
    ]
    for hx, hw, htxt in headers:
        box(ax, hx, 37.2, hw, 3.3, SLATE_LIGHT, SLATE_BORDER, lw=0.75, r=0.55)
        ax.text(hx + hw / 2, 38.85, htxt, fontsize=8.3, fontweight="bold", color=SLATE_DARK, ha="center", va="center")

    # --- Column 1: Input utterance ---
    box(ax, 0.5, 12.2, 13.0, 15.6, "white", SLATE_DARK, lw=1.05, r=0.8)
    ax.text(7.0, 26.0, "Utterance $x$", fontsize=8.6, fontweight="bold", color=SLATE_DARK, ha="center", va="top")
    ax.text(7.0, 22.4, "$w_1, w_2, \\dots, w_N$", fontsize=8.0, color=SLATE_MID, ha="center", va="top")
    ax.text(7.0, 18.0, "“list airports in la\n and list la”", fontsize=7.4, style="italic", color=SLATE_DARK, ha="center", va="top")

    # --- Column 2: Single Frozen Backbone container ---
    box(ax, 15.2, 0.8, 45.8, 35.4, "#FAFBFD", SLATE_BORDER, lw=0.9, r=1.0, ls="--")

    # Shared frozen backbone central strip
    box(ax, 25.0, 16.0, 23.0, 5.4, "#E2E8F0", SLATE_DARK, lw=1.15, r=0.65, zorder=4)
    ax.text(36.5, 19.6, "Frozen LLM Weights $W_0$", fontsize=8.1, fontweight="bold", color=SLATE_DARK, ha="center", va="center", zorder=5)
    ax.text(36.5, 17.3, "Llama-3.1-8B / Qwen2.5-7B (bf16)", fontsize=7.0, color=SLATE_MID, ha="center", va="center", zorder=5)

    # Top branch: View D (Parallel Tagging)
    box(ax, 16.4, 23.2, 43.4, 11.8, BLUE_LIGHT, BLUE_DARK, lw=1.05, r=0.8)
    ax.text(17.5, 33.9, "View D: Parallel Two-Read Echo BIO-CRF", fontsize=8.3, fontweight="bold", color=BLUE_DARK, va="top")

    box(ax, 17.4, 24.4, 11.2, 6.9, "white", BLUE_MID, lw=0.85, r=0.5)
    ax.text(23.0, 30.1, "Two-Read Echo", fontsize=7.3, fontweight="bold", color=BLUE_DARK, ha="center", va="top")
    ax.text(23.0, 27.6, "[Read 1: $x$]\n[Read 2: $x$]", fontsize=6.9, color=SLATE_DARK, ha="center", va="top")

    box(ax, 30.2, 24.4, 11.2, 6.9, "#DBEAFE", BLUE_DARK, lw=0.95, r=0.5)
    ax.text(35.8, 30.1, "LoRA-D ($r{=}16$)", fontsize=7.3, fontweight="bold", color=BLUE_DARK, ha="center", va="top")
    ax.text(35.8, 27.6, "Isolated\n41.9M params", fontsize=6.8, color=SLATE_DARK, ha="center", va="top")

    box(ax, 43.0, 24.4, 15.8, 6.9, "white", BLUE_MID, lw=0.85, r=0.5)
    ax.text(50.9, 30.2, "BIO-CRF + Sigmoid", fontsize=7.3, fontweight="bold", color=BLUE_DARK, ha="center", va="top")
    ax.text(50.9, 27.6, "Exact Joint NLL\n$\\rightarrow (S_D, I_D),\\; \\ell_D$", fontsize=6.9, color=SLATE_DARK, ha="center", va="top")

    arrow(ax, 28.6, 27.85, 30.2, 27.85, color=BLUE_DARK, lw=1.05)
    arrow(ax, 41.4, 27.85, 43.0, 27.85, color=BLUE_DARK, lw=1.05)
    arrow(ax, 35.8, 21.4, 35.8, 24.4, color=BLUE_DARK, lw=1.15, style="<|-|>")

    # Bottom branch: View G (Autoregressive JSON)
    box(ax, 16.4, 1.4, 43.4, 12.8, CORAL_LIGHT, CORAL_DARK, lw=1.05, r=0.8)
    ax.text(17.5, 3.3, "View G: Slots-First Autoregressive JSON", fontsize=8.3, fontweight="bold", color=CORAL_DARK, va="top")

    box(ax, 17.4, 4.6, 11.2, 7.1, "white", CORAL_MID, lw=0.85, r=0.5)
    ax.text(23.0, 10.5, "Prompt [$x$]", fontsize=7.3, fontweight="bold", color=CORAL_DARK, ha="center", va="top")
    ax.text(23.0, 7.9, "Slots first,\nthen intents", fontsize=6.9, color=SLATE_DARK, ha="center", va="top")

    box(ax, 30.2, 4.6, 11.2, 7.1, "#FDE2D8", CORAL_DARK, lw=0.95, r=0.5)
    ax.text(35.8, 10.5, "LoRA-G ($r{=}16$)", fontsize=7.3, fontweight="bold", color=CORAL_DARK, ha="center", va="top")
    ax.text(35.8, 7.9, "Isolated\n41.9M params", fontsize=6.8, color=SLATE_DARK, ha="center", va="top")

    box(ax, 43.0, 4.6, 15.8, 7.1, "white", CORAL_MID, lw=0.85, r=0.5)
    ax.text(50.9, 10.6, "Lazy Byte Automaton", fontsize=7.2, fontweight="bold", color=CORAL_DARK, ha="center", va="top")
    ax.text(50.9, 8.0, "1-to-1 BIO bijection\n$\\rightarrow (S_G, I_G),\\; \\ell_G$", fontsize=6.9, color=SLATE_DARK, ha="center", va="top")

    arrow(ax, 28.6, 8.15, 30.2, 8.15, color=CORAL_DARK, lw=1.05)
    arrow(ax, 41.4, 8.15, 43.0, 8.15, color=CORAL_DARK, lw=1.05)
    arrow(ax, 35.8, 16.0, 35.8, 11.7, color=CORAL_DARK, lw=1.15, style="<|-|>")

    # Input arrows into View D and View G
    arrow(ax, 13.5, 22.8, 17.4, 27.85, color=BLUE_DARK, lw=1.15)
    arrow(ax, 13.5, 17.2, 17.4, 8.15, color=CORAL_DARK, lw=1.15)

    # --- Column 3: Disagreement-Gated Reconciliation ---
    # Case A: Agreement fast exit
    box(ax, 62.8, 28.4, 36.7, 7.8, GREEN_LIGHT, GREEN_DARK, lw=1.05, r=0.8)
    ax.text(64.2, 34.9, "Case A: Agreement  ($u_D = u_G$)", fontsize=8.0, fontweight="bold", color=GREEN_DARK, va="top")
    ax.text(64.2, 31.6, "Fast exit immediately  •  Zero extra forward passes", fontsize=7.2, color=SLATE_DARK, va="top")

    # Case B: General Dispute -> Margin PoE
    box(ax, 62.8, 15.8, 36.7, 11.2, "white", SLATE_DARK, lw=1.05, r=0.8)
    ax.text(64.2, 25.8, "Case B: General Dispute  ($u_D \\neq u_G$)", fontsize=8.0, fontweight="bold", color=SLATE_DARK, va="top")
    ax.text(64.2, 22.5, "Cross-score candidates via $\\ell_D$ and teacher-forced $\\ell_G$", fontsize=7.0, color=SLATE_MID, va="top")
    box(ax, 64.2, 16.9, 33.9, 4.1, SLATE_LIGHT, SLATE_BORDER, lw=0.75, r=0.45)
    ax.text(81.15, 18.95, "$\\hat{u}_{\\mathrm{PoE}} = \\arg\\max_{u \\in \\{u_D, u_G\\}} [\\ell_D(u\\mid x) + \\ell_G(u\\mid x)]$",
            fontsize=7.3, fontweight="bold", color=SLATE_DARK, ha="center", va="center")

    # Case C: Strict Subset -> Blind Subset Consensus Verification
    box(ax, 62.8, 0.8, 36.7, 13.6, GOLD_LIGHT, GOLD_DARK, lw=1.05, r=0.8)
    ax.text(64.2, 13.3, "Case C: Strict Subset ($I_G \\subsetneq I_D$)  [Modular]", fontsize=7.9, fontweight="bold", color=GOLD_DARK, va="top")
    ax.text(64.2, 10.1, "1. Hold $S_G$ fixed; constrain View G to $|I_D|$ intents", fontsize=7.0, color=SLATE_DARK, va="top")
    ax.text(64.2, 7.5, "   (or 4.3$\\times$ faster Prefix-KV scoring over unseen labels)", fontsize=6.8, color=SLATE_MID, va="top")
    ax.text(64.2, 4.7, "2. Blind Consensus: if $I_G^{(|I_D|)} = I_D \\;\\rightarrow$ Accept $I_D$", fontsize=7.2, fontweight="bold", color=GREEN_DARK, va="top")
    ax.text(64.2, 2.2, "   otherwise fall back cleanly to Margin PoE", fontsize=6.8, color=SLATE_DARK, va="top")

    # Arrows from View D & View G into Reconciliation
    arrow(ax, 58.8, 28.4, 62.8, 32.0, color=BLUE_DARK, lw=1.1)
    arrow(ax, 58.8, 27.0, 62.8, 22.2, color=BLUE_DARK, lw=1.1)
    arrow(ax, 58.8, 7.6, 62.8, 20.3, color=CORAL_DARK, lw=1.1)
    arrow(ax, 58.8, 6.2, 62.8, 7.6, color=CORAL_DARK, lw=1.1)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(OUT_DIR / "fig2_comppoe_architecture.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT_DIR / "fig2_comppoe_architecture.png", dpi=260, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_overview()
    make_fig2_architecture()
    print("Regenerated clean Paper 2 figures in", OUT_DIR)
