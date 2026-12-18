from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


C_BLUE = "#3B6E8C"
C_BLUE_BG = "#EFF4F8"
C_BLUE_DARK = "#24475C"

C_GREEN = "#6E917C"
C_GREEN_BG = "#F1F6F3"
C_GREEN_DARK = "#3B5947"

C_SAND = "#B88A5A"
C_SAND_BG = "#FAF5EE"
C_SAND_DARK = "#75532E"

C_ROSE = "#B86B6B"
C_ROSE_BG = "#FBF2F2"

C_SLATE = "#647480"
C_SLATE_BG = "#F6F8FA"
C_TEXT = "#263038"
C_SUBTEXT = "#4A5863"


def draw_box(
    ax, x, y, w, h, *,
    facecolor="white", edgecolor="#444444", linewidth=1.2,
    linestyle="-", rounding=0.14, zorder=3
):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=facecolor, edgecolor=edgecolor,
        linewidth=linewidth, linestyle=linestyle, zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def draw_card(
    ax, x, y, w, h, title, body_lines, *,
    accent=C_BLUE, bg="white", header_h=0.38,
    badge=None, badge_color=C_ROSE, badge_bg=C_ROSE_BG,
    title_size=9.0, body_size=7.9, zorder=4
):


    draw_box(ax, x, y, w, h, facecolor=bg, edgecolor=accent, linewidth=1.35, rounding=0.12, zorder=zorder)

    draw_box(
        ax, x + 0.02, y + h - header_h, w - 0.04, header_h - 0.02,
        facecolor=accent, edgecolor="none", linewidth=0.0, rounding=0.09, zorder=zorder + 0.5
    )
    ax.text(
        x + w / 2.0, y + h - header_h / 2.0 - 0.005, title,
        ha="center", va="center", fontsize=title_size, fontweight="bold",
        color="white", zorder=zorder + 1
    )


    body_top = y + h - header_h - 0.08
    body_bot = y + (0.40 if badge else 0.10)
    n = len(body_lines)
    if n > 0:
        ys = [body_top - (i + 0.5) * (body_top - body_bot) / n for i in range(n)]
        for ly, line in zip(ys, body_lines):
            weight = "bold" if line.startswith("**") and line.endswith("**") else "normal"
            txt = line.strip("*") if weight == "bold" else line
            color = C_TEXT if weight == "bold" else C_SUBTEXT
            ax.text(
                x + w / 2.0, ly, txt,
                ha="center", va="center", fontsize=body_size,
                fontweight=weight, color=color, zorder=zorder + 1
            )


    if badge:
        bw = w - 0.24
        bh = 0.27
        draw_box(
            ax, x + 0.12, y + 0.09, bw, bh,
            facecolor=badge_bg, edgecolor=badge_color, linewidth=0.9,
            rounding=0.08, zorder=zorder + 0.8
        )
        ax.text(
            x + w / 2.0, y + 0.09 + bh / 2.0, badge,
            ha="center", va="center", fontsize=6.9, fontweight="bold",
            color=badge_color, zorder=zorder + 1.2
        )


def draw_arrow(
    ax, p1, p2, *,
    color=C_TEXT, lw=1.5, ls="-", rad=0.0, mutation_scale=12, zorder=5
):
    arr = FancyArrowPatch(
        p1, p2,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        linewidth=lw,
        linestyle=ls,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=0, shrinkB=0,
        zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def build_fig1():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })

    fig, ax = plt.subplots(figsize=(14.4, 7.0))
    ax.set_xlim(0.0, 14.4)
    ax.set_ylim(0.0, 7.0)
    ax.axis("off")


    draw_box(
        ax, 0.18, 0.22, 2.70, 6.56,
        facecolor=C_SLATE_BG, edgecolor=C_SLATE, linewidth=1.2,
        linestyle="--", rounding=0.18, zorder=1
    )
    ax.text(
        1.53, 6.54, "Offline Phase (Source)",
        ha="center", va="center", fontsize=9.8, fontweight="bold", color=C_TEXT, zorder=2
    )


    draw_box(
        ax, 3.12, 0.22, 11.10, 6.56,
        facecolor="#FCFDFE", edgecolor="#A8B8C4", linewidth=1.3,
        linestyle="-", rounding=0.18, zorder=1
    )
    ax.text(
        8.67, 6.54,
        "Online Edge Deployment (Jetson Orin Nano Super · Pure TensorRT · Zero PyTorch & Zero Backprop)",
        ha="center", va="center", fontsize=9.8, fontweight="bold", color=C_BLUE_DARK, zorder=2
    )


    draw_box(
        ax, 3.32, 4.02, 10.70, 2.24,
        facecolor=C_BLUE_BG, edgecolor=C_BLUE, linewidth=1.1,
        linestyle="-", rounding=0.14, zorder=2
    )
    ax.text(
        3.50, 6.06,
        "HOT PATH  |  Latency-Critical Real-Time Inference (Every Window, Strictly Causal)",
        ha="left", va="center", fontsize=8.4, fontweight="bold", color=C_BLUE_DARK, zorder=3
    )


    draw_box(
        ax, 3.32, 0.42, 10.70, 2.50,
        facecolor=C_SAND_BG, edgecolor=C_SAND, linewidth=1.1,
        linestyle="-", rounding=0.14, zorder=2
    )
    ax.text(
        4.25, 2.73,
        "COLD PATH  |  Periodic Forward-Only Statistical Calibration (Zero Gradient)",
        ha="left", va="center", fontsize=8.4, fontweight="bold", color=C_SAND_DARK, zorder=3
    )


    draw_card(
        ax, 0.36, 5.20, 2.34, 1.04,
        title="Source Domain Data",
        body_lines=[
            r"Labeled Vibration $\mathcal{D}_S = \{(x_i, y_i)\}$",
            "Per-Window Z-Score (L = 2048)",
        ],
        accent=C_SLATE, header_h=0.34, title_size=8.6, body_size=7.8,
    )

    draw_card(
        ax, 0.36, 3.28, 2.34, 1.38,
        title="EdgeResNet1D Training",
        body_lines=[
            "Cross-Entropy Optimization",
            "Export Frozen Backbone to",
            "**FP16 Hot & FP32 Cold TRT**",
        ],
        accent=C_SLATE, header_h=0.34, title_size=8.6, body_size=7.8,
    )

    draw_card(
        ax, 0.36, 0.64, 2.34, 1.90,
        title="Source BN Priors",
        body_lines=[
            "Layerwise Per-Class Stats:",
            r"$\{\mu_{S,c},\, \sigma^2_{S,c}\}_{c=1}^{C}$",
            r"Global $\{\mu_S,\, \sigma^2_S\}$",
        ],
        accent=C_GREEN, bg="white", header_h=0.35,
        badge="Source-Free at Test Time",
        badge_color=C_GREEN_DARK, badge_bg=C_GREEN_BG,
        title_size=8.6, body_size=7.9,
    )


    draw_arrow(ax, (1.53, 5.20), (1.53, 4.66), color=C_SLATE, lw=1.4)
    draw_arrow(ax, (1.53, 3.28), (1.53, 2.54), color=C_SLATE, lw=1.4)
    ax.text(
        1.64, 2.91, "Extract\nOffline", ha="left", va="center",
        fontsize=7.3, color=C_SUBTEXT, zorder=6
    )


    draw_card(
        ax, 3.50, 4.22, 2.30, 1.62,
        title="Non-i.i.d. Stream Input",
        body_lines=[
            r"Correlated Window $x_t$",
            "64 kHz · L = 2048 · Z-Score",
            "Severe Class Missingness",
        ],
        accent=C_BLUE, bg="white", header_h=0.35,
        badge="Hard Deadline: 32 ms / win",
        badge_color=C_ROSE, badge_bg=C_ROSE_BG,
        title_size=8.6, body_size=7.7,
    )

    draw_card(
        ax, 6.48, 4.22, 3.82, 1.62,
        title="TensorRT FP16 Hot Engine (1.5 MB)",
        body_lines=[
            "EdgeResNet1D (Frozen Conv & FC Layers)",
            "**Side-Channel BN Affine Injection (Fused)**",
            r"$\tilde{z}_l = \gamma_{\mathrm{eff},l} \odot z_l + \beta_{\mathrm{eff},l}$",
        ],
        accent=C_BLUE, bg="white", header_h=0.36,
        badge="Zero Backprop · Pure FP16 Inference",
        badge_color=C_BLUE_DARK, badge_bg=C_BLUE_BG,
        title_size=8.9, body_size=8.0,
    )

    draw_card(
        ax, 11.06, 4.22, 2.76, 1.62,
        title="Causal Real-Time Output",
        body_lines=[
            r"**Fault Diagnosis $\hat{y}_t$ (Pre-Update)**",
            "0.79 ms (MAXN)  |  1.47 ms (7W)",
            "Peak RAM: -47.4% vs. RoTTA",
        ],
        accent=C_GREEN, bg="white", header_h=0.35,
        badge="128.7× Speed · 149.6× Energy @7W",
        badge_color=C_GREEN_DARK, badge_bg=C_GREEN_BG,
        title_size=8.6, body_size=7.7,
    )


    draw_arrow(ax, (5.80, 5.03), (6.48, 5.03), color=C_BLUE_DARK, lw=1.6)
    ax.text(6.14, 5.20, r"$x_t$", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_BLUE_DARK, zorder=6)

    draw_arrow(ax, (10.30, 5.03), (11.06, 5.03), color=C_BLUE_DARK, lw=1.6)
    ax.text(10.68, 5.20, "Logits", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_BLUE_DARK, zorder=6)


    draw_card(
        ax, 11.06, 0.64, 2.76, 1.90,
        title="Class-Balanced Reservoir (CBR)",
        body_lines=[
            r"$C$ Class Buckets ($B = M / C$)",
            r"Prob-Floored Replacement:",
            r"$p_{\mathrm{rep}} = \max(B / n_c,\, p_{\min})$",
            "Breaks Temporal Correlation",
        ],
        accent=C_SAND, bg="white", header_h=0.35,
        badge="Fixed Budget: M=192 (1.5 MB)",
        badge_color=C_SAND_DARK, badge_bg=C_SAND_BG,
        title_size=8.0, body_size=7.7,
    )

    draw_card(
        ax, 7.82, 0.64, 2.40, 1.90,
        title="TRT FP32 Cold Engine",
        body_lines=[
            "Forward-Only Feature Pass",
            "Full Precision (3.2 MB)",
            "Extracts Present-Class",
            r"Moments $\{\hat{\mu}_{T,c},\, \hat{\sigma}^2_{T,c}\}$",
        ],
        accent=C_SAND, bg="white", header_h=0.35,
        badge="Periodic K=256 (+Steps 1, 2)",
        badge_color=C_SAND_DARK, badge_bg=C_SAND_BG,
        title_size=8.6, body_size=7.8,
    )

    draw_card(
        ax, 3.50, 0.64, 3.60, 1.90,
        title="SAC & BN Affine Folding",
        body_lines=[
            r"1. Shrinkage: $\lambda_c = n_c / (n_c + n_0)$",
            r"2. Missing-Class Completion via $\{\mu_{S,c}, \sigma^2_{S,c}\}$",
            r"3. Coverage Annealing: $\beta = \rho \cdot (|\mathcal{P}| / C)$",
            r"4. EMA Update $\rightarrow$ Fold $(\gamma_{\mathrm{eff}}, \beta_{\mathrm{eff}})$",
        ],
        accent=C_BLUE, bg="white", header_h=0.35,
        badge="Zero Negative Transfer & Low Variance",
        badge_color=C_BLUE_DARK, badge_bg=C_BLUE_BG,
        title_size=8.8, body_size=7.8,
    )


    draw_arrow(ax, (11.06, 1.59), (10.22, 1.59), color=C_SAND_DARK, lw=1.6)
    ax.text(
        10.64, 1.74, "Balanced\n" + r"$X_{\mathrm{bal}}$",
        ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_SAND_DARK, zorder=6
    )

    draw_arrow(ax, (7.82, 1.59), (7.10, 1.59), color=C_SAND_DARK, lw=1.6)
    ax.text(
        7.46, 1.74, "Class\nStats",
        ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_SAND_DARK, zorder=6
    )


    draw_arrow(ax, (2.70, 1.59), (3.50, 1.59), color=C_GREEN_DARK, lw=1.6, ls="--")
    ax.text(
        3.10, 1.82, "Frozen\nPriors",
        ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_GREEN_DARK,
        bbox=dict(facecolor="white", edgecolor="none", pad=1.2), zorder=7
    )


    x_down = 12.44
    draw_arrow(ax, (x_down, 4.22), (x_down, 2.54), color=C_TEXT, lw=1.6, zorder=5)
    draw_box(
        ax, 11.16, 3.16, 2.56, 0.62,
        facecolor="white", edgecolor=C_SLATE, linewidth=0.95, rounding=0.10, zorder=6
    )
    ax.text(
        x_down, 3.57, r"Push Causal Pair $(x_t,\, \hat{y}_t)$",
        ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_TEXT, zorder=7
    )
    ax.text(
        x_down, 3.33, r"Full-Variance Retention ($\tau = 1.0$)",
        ha="center", va="center", fontsize=7.3, color=C_SUBTEXT, zorder=7
    )


    x_src_up = 3.92
    x_dst_up = 8.65
    y_mid = 3.47

    ax.plot(
        [x_src_up, x_src_up, x_dst_up],
        [2.54, y_mid, y_mid],
        color=C_ROSE, linewidth=1.8, solid_capstyle="round", solid_joinstyle="round", zorder=5
    )
    draw_arrow(ax, (x_dst_up, y_mid), (x_dst_up, 4.22), color=C_ROSE, lw=1.8, zorder=5)


    draw_box(
        ax, 4.46, 3.14, 3.68, 0.66,
        facecolor=C_ROSE_BG, edgecolor=C_ROSE, linewidth=1.15, rounding=0.10, zorder=6
    )
    ax.text(
        6.30, 3.58, r"10.75 KB BN Affine Swap ($\gamma_{\mathrm{eff}},\, \beta_{\mathrm{eff}}$)",
        ha="center", va="center", fontsize=8.1, fontweight="bold", color="#8F3B3B", zorder=7
    )
    ax.text(
        6.30, 3.32, "Async Pointer Sync · 0.74% Duty Cycle @ 7W",
        ha="center", va="center", fontsize=7.3, color="#6B3A3A", zorder=7
    )


    png_path = FIG_DIR / "fig1_cbr_sac_architecture.png"
    pdf_path = FIG_DIR / "fig1_cbr_sac_architecture.pdf"
    svg_path = FIG_DIR / "fig1_cbr_sac_architecture.svg"

    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    print("Fig. 1 已生成:")
    print(f"  PNG (300 DPI): {png_path}")
    print(f"  PDF (Vector) : {pdf_path}")
    print(f"  SVG (Vector) : {svg_path}")


if __name__ == "__main__":
    build_fig1()
