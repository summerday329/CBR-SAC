import json
import subprocess
import sys
from pathlib import Path
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.85,
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#D8DEE3",
    "legend.framealpha": 0.96,
    "legend.fontsize": 8.4,
})

C_IID = "#7E9F8B"
C_NONIID = "#3B6E8C"
C_T3A = "#8E7CA6"
C_ROTTA = "#B86B6B"


def style_axes(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis == "both":
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.45, color="#AAAAAA")
    else:
        ax.grid(axis=grid_axis, linestyle="--", linewidth=0.5, alpha=0.45, color="#AAAAAA")
    ax.set_axisbelow(True)


def polish_exp10():
    jpath = RESULTS_DIR / "exp10_paderborn_5seed_ablation.json"
    if not jpath.exists():
        print(f"[跳过] 未找到 {jpath}")
        return
    data = json.loads(jpath.read_text(encoding="utf-8"))
    ablation_summary = data["part_b_ablation"]
    sens_results = data["part_c_sensitivity"]


    fig1, ax = plt.subplots(figsize=(9.6, 4.5), constrained_layout=True)
    style_axes(ax, "y")

    labels = [r["short"] for r in ablation_summary]
    iid_m = [r["iid_mean"] for r in ablation_summary]
    iid_s = [r["iid_std"] for r in ablation_summary]
    ni_m = [r["non_iid_mean"] for r in ablation_summary]
    ni_s = [r["non_iid_std"] for r in ablation_summary]

    x = np.arange(len(labels))
    w = 0.36
    err_kw = {"elinewidth": 1.0, "ecolor": "#444444"}
    b1 = ax.bar(x - w / 2, iid_m, width=w, yerr=iid_s, capsize=3.2, color=C_IID,
                edgecolor="white", error_kw=err_kw, label="i.i.d. Stream")
    b2 = ax.bar(x + w / 2, ni_m, width=w, yerr=ni_s, capsize=3.2, color=C_NONIID,
                edgecolor="white", error_kw=err_kw, label="Non-i.i.d. Stream")

    for bars, means, stds in ((b1, iid_m, iid_s), (b2, ni_m, ni_s)):
        for bar, m, s in zip(bars, means, stds):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0, m + s + 1.0, f"{m:.1f}",
                ha="center", va="bottom", fontsize=7.9, color="#222222",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.4)
    ax.set_ylabel("12-Task Mean Accuracy (%, 5 Seeds)")
    ax.set_ylim(25, 99)
    ax.set_yticks([30, 40, 50, 60, 70, 80, 90])
    ax.set_title("Component-wise Ablation Study on Paderborn (12 Cross-Condition Tasks, Mean ± Std)")
    ax.legend(loc="upper center", ncol=2, frameon=True)

    fig1.savefig(FIG_DIR / "fig_exp10_ablation.png", dpi=300)
    fig1.savefig(FIG_DIR / "fig_exp10_ablation.pdf")
    plt.close(fig1)
    print("[已精修] fig_exp10_ablation.png/.pdf")


    fig2, axes = plt.subplots(1, 3, figsize=(12.2, 3.85), constrained_layout=True)
    panels = [
        ("capacity", r"Reservoir Capacity $M$ (windows)", r"(a) Buffer Capacity $M$", 192),
        ("interval", r"Calibration Period $K$ (windows)", r"(b) Calibration Period $K$", 256),
        ("prior_n",  r"Bayesian Prior Strength $n_0$",    r"(c) Source Prior Strength $n_0$", 16),
    ]

    for ax, (key, xlabel, title, default_val) in zip(axes, panels):
        style_axes(ax, "both")
        rows = sens_results[key]
        xs = np.arange(len(rows))
        x_labels = [str(r["val"]) for r in rows]
        iid_means = np.array([r["iid_mean"] for r in rows])
        iid_stds = np.array([r["iid_std"] for r in rows])
        ni_means = np.array([r["non_iid_mean"] for r in rows])
        ni_stds = np.array([r["non_iid_std"] for r in rows])

        ax.plot(xs, iid_means, color=C_IID, marker="s", linewidth=1.8, markersize=5.4, label="i.i.d. Stream")
        ax.fill_between(xs, iid_means - iid_stds, iid_means + iid_stds, color=C_IID, alpha=0.18)

        ax.plot(xs, ni_means, color=C_NONIID, marker="o", linewidth=1.8, markersize=5.4, label="Non-i.i.d. Stream")
        ax.fill_between(xs, ni_means - ni_stds, ni_means + ni_stds, color=C_NONIID, alpha=0.18)

        if str(default_val) in x_labels:
            d_idx = x_labels.index(str(default_val))
            ax.axvline(d_idx, color=C_ROTTA, linestyle=":", linewidth=1.3, label="Default")


        for i, (m_val, s_val) in enumerate(zip(ni_means, ni_stds)):
            ax.text(
                i, m_val - s_val - 0.55, f"{m_val:.1f}",
                ha="center", va="top", fontsize=7.8, color="#23485E",
            )

        ax.set_xticks(xs)
        ax.set_xticklabels(x_labels)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("12-Task Mean Acc (%)")
        ax.set_ylim(66, 87.5)
        ax.set_yticks([70, 75, 80, 85])
        ax.set_title(title)
        ax.legend(loc="lower right", fontsize=7.9)

    fig2.savefig(FIG_DIR / "fig_exp10_sensitivity.png", dpi=300)
    fig2.savefig(FIG_DIR / "fig_exp10_sensitivity.pdf")
    plt.close(fig2)
    print("[已精修] fig_exp10_sensitivity.png/.pdf")


def polish_cross_dataset_fig(
    json_name: str,
    out_stem: str,
    domains: list,
    title_a: str,
    title_b: str,
    xlabel_b: str,
    xtick_strip: str = "",
    ylim_a: tuple = (0, 118),
    ylim_b: tuple = (58, 103),
):
    jpath = RESULTS_DIR / json_name
    if not jpath.exists():
        print(f"[跳过] 未找到 {jpath}")
        return
    data = json.loads(jpath.read_text(encoding="utf-8"))
    seeds = data["seeds"]
    raw = data["raw"]
    methods = ["Source-Only", "BN-Adapt", "TENT", "T3A", "RoTTA", "CBR-SAC v2"]
    pair_names = [f"{s}->{t}" for s in domains for t in domains if s != t]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), constrained_layout=True)


    style_axes(ax1, "y")
    x = np.arange(len(methods))
    w = 0.36
    iid_m, iid_s, ni_m, ni_s = [], [], [], []
    for m in methods:
        si = [np.mean([v["acc"] for v in raw["iid"][m][str(s)].values()]) for s in seeds]
        sn = [np.mean([v["acc"] for v in raw["non_iid"][m][str(s)].values()]) for s in seeds]
        iid_m.append(np.mean(si)); iid_s.append(np.std(si, ddof=1))
        ni_m.append(np.mean(sn)); ni_s.append(np.std(sn, ddof=1))

    err_kw = {"elinewidth": 1.0, "ecolor": "#444444"}
    b1 = ax1.bar(x - w / 2, iid_m, width=w, yerr=iid_s, capsize=3.0, color=C_IID,
                 edgecolor="white", error_kw=err_kw, label="i.i.d. Stream")
    b2 = ax1.bar(x + w / 2, ni_m, width=w, yerr=ni_s, capsize=3.0, color=C_NONIID,
                 edgecolor="white", error_kw=err_kw, label="Non-i.i.d. Stream")

    for bars, ms, ss in ((b1, iid_m, iid_s), (b2, ni_m, ni_s)):
        for bar, m_val, s_val in zip(bars, ms, ss):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0, m_val + s_val + 1.3, f"{m_val:.1f}",
                ha="center", va="bottom", fontsize=7.8, color="#222222",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels([m.replace(" ", "\n") for m in methods], fontsize=8.4)
    ax1.set_ylabel("12-Task Mean Accuracy (%, 5 Seeds)")
    ax1.set_ylim(*ylim_a)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_title(title_a)
    ax1.legend(loc="upper center", ncol=2, frameon=True)


    style_axes(ax2, "both")
    xp = np.arange(len(pair_names))
    style_map = [
        ("Source-Only", C_IID,    "s", "--"),
        ("T3A",         C_T3A,    "^", "-."),
        ("RoTTA",       C_ROTTA,  "D", ":"),
        ("CBR-SAC v2",  C_NONIID, "o", "-"),
    ]
    for m, col, mk, ls in style_map:
        pm_vals = [np.mean([raw["non_iid"][m][str(s)][pn]["acc"] for s in seeds]) for pn in pair_names]
        ax2.plot(xp, pm_vals, color=col, marker=mk, linestyle=ls, linewidth=1.75, markersize=5.2, label=m)

    ax2.set_xticks(xp)
    tick_labels = [p.replace(xtick_strip, "") if xtick_strip else p for p in pair_names]
    ax2.set_xticklabels(tick_labels, rotation=35, ha="right", fontsize=8.1)
    ax2.set_xlabel(xlabel_b)
    ax2.set_ylabel("Non-i.i.d. Accuracy (%, 5-Seed Mean)")
    ax2.set_ylim(*ylim_b)
    ax2.set_title(title_b)
    ax2.legend(loc="lower left", ncol=2, frameon=True)

    fig.savefig(FIG_DIR / f"{out_stem}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{out_stem}.pdf")
    plt.close(fig)
    print(f"[已精修] {out_stem}.png/.pdf")


def polish_fig1():
    p = ROOT / "src" / "plot_fig1_architecture.py"
    if not p.exists():
        print(f"[跳过] 未找到 {p}")
        return
    txt = p.read_text(encoding="utf-8")
    old = 'badge="128.7× Speed · 149.6× Energy (7W)"'
    new = 'badge="128.7× Speed · 149.6× Energy @7W"'
    if old in txt:
        p.write_text(txt.replace(old, new, 1), encoding="utf-8")
    subprocess.run([sys.executable, str(p)], check=True)
    print("[已精修] fig1_cbr_sac_architecture.png/.pdf/.svg")


def main():
    print("=== 开始批量精修论文图表（零 GPU 重算，TrueType 矢量嵌入）===")
    polish_exp10()
    polish_cross_dataset_fig(
        json_name="exp11_cwru_10class_5seed.json",
        out_stem="fig_exp11_cwru_10class",
        domains=["0HP", "1HP", "2HP", "3HP"],
        title_a="(a) CWRU 10-Class Overall Comparison (Mean ± Std)",
        title_b="(b) Per-Task Non-i.i.d. Accuracy Across 12 Load Shifts",
        xlabel_b="Cross-Load Transfer Task (HP)",
        xtick_strip="HP",
        ylim_a=(0, 118),
        ylim_b=(58, 103),
    )
    polish_cross_dataset_fig(
        json_name="exp12_ottawa_5class_5seed.json",
        out_stem="fig_exp12_ottawa_5class",
        domains=["A", "B", "C", "D"],
        title_a="(a) Ottawa Time-Varying Speed Overall (5-Class, Mean ± Std)",
        title_b="(b) Per-Task Non-i.i.d. Accuracy Across 12 Speed-Profile Shifts",
        xlabel_b="Cross-Speed-Profile Transfer Task (A:Inc, B:Dec, C:Inc-Dec, D:Dec-Inc)",
        xtick_strip="",
        ylim_a=(0, 120),
        ylim_b=(70, 102.5),
    )
    polish_fig1()
    print(f"\n全部 5 组论文图精修完成！输出目录: {FIG_DIR}")


if __name__ == "__main__":
    main()
