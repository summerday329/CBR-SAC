import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from scipy import stats as sp_stats
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_logger import log_experiment
from models import EdgeResNet1D, standardize_windows

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "PU_processed"
CKPT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"

DOMAINS = ["N15_M07_F10", "N09_M07_F10", "N15_M01_F10", "N15_M07_F04"]
DOMAIN_SHORT = {"N15_M07_F10": "D0", "N09_M07_F10": "D1", "N15_M01_F10": "D2", "N15_M07_F04": "D3"}
SEEDS = [42, 100, 2024, 2025, 2026]
NUM_CLASSES = 3
BATCH_SIZE = 64
FILTER_K = 64


def compute_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 3) -> float:
    f1s = []
    for c in range(num_classes):
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def softmax_entropy(logits: torch.Tensor) -> torch.Tensor:
    probs = logits.softmax(dim=1)
    return -(probs * logits.log_softmax(dim=1)).sum(dim=1)


def build_stream_indices(y: np.ndarray, bearing_ids: np.ndarray, protocol: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if protocol == "iid":
        return rng.permutation(len(y))
    unique_bearings = np.unique(bearing_ids)
    rng.shuffle(unique_bearings)
    return np.concatenate([np.where(bearing_ids == b)[0] for b in unique_bearings], axis=0)


def pair_category(src: str, tgt: str) -> str:
    s, t = DOMAIN_SHORT[src], DOMAIN_SHORT[tgt]
    if s == "D1" or t == "D1":
        return "speed"
    if s == "D3" or t == "D3":
        return "force"
    return "torque"


def format_p_star(p: float) -> str:
    if math.isnan(p):
        return "N/A"
    if p < 1e-4:
        return f"{p:.1e} (***)"
    if p < 1e-3:
        return f"{p:.4f} (***)"
    if p < 1e-2:
        return f"{p:.4f} (**)"
    if p < 5e-2:
        return f"{p:.4f} (*)"
    return f"{p:.4f} (ns)"


@torch.no_grad()
def run_t3a_pu(base_state: dict, X_s: torch.Tensor, device: torch.device, filter_k: int = FILTER_K) -> np.ndarray:
    model = EdgeResNet1D(num_classes=NUM_CLASSES, feat_dim=256).to(device)
    model.load_state_dict(base_state)
    model.eval()

    fc = [m for m in model.modules() if isinstance(m, nn.Linear)][-1]
    w_norm = F.normalize(fc.weight.detach(), p=2, dim=1)
    supports = [w_norm[c : c + 1].clone() for c in range(NUM_CLASSES)]
    ents = [torch.zeros(1, device=device) for _ in range(NUM_CLASSES)]
    protos = w_norm.clone()

    n = X_s.shape[0]
    preds = torch.empty(n, dtype=torch.int64, device=device)
    for s in range(0, n, BATCH_SIZE):
        e = min(s + BATCH_SIZE, n)
        logits_base, feat = model(X_s[s:e], return_features=True)
        z = F.normalize(feat, p=2, dim=1)
        preds[s:e] = (z @ protos.T).argmax(dim=1)

        yhat_base = logits_base.argmax(dim=1)
        ent_base = softmax_entropy(logits_base)
        for c in range(NUM_CLASSES):
            mask = (yhat_base == c)
            if not mask.any():
                continue
            supports[c] = torch.cat([supports[c], z[mask]], dim=0)
            ents[c] = torch.cat([ents[c], ent_base[mask]], dim=0)
            if supports[c].shape[0] > filter_k:
                topk_idx = torch.topk(ents[c], k=filter_k, largest=False).indices
                supports[c] = supports[c][topk_idx]
                ents[c] = ents[c][topk_idx]
            protos[c] = F.normalize(supports[c].mean(dim=0, keepdim=True), p=2, dim=1).squeeze(0)
    return preds.cpu().numpy()


def fix_orin_figure():

    p = ROOT / "src" / "exp09_orin_analysis_and_plot.py"
    if not p.exists():
        print("[跳过] 未找到 exp09_orin_analysis_and_plot.py")
        return
    txt = p.read_text(encoding="utf-8")
    old = '    ax.annotate("MAXN", (c_lat64_m, c_eng64_m), xytext=(-24, -13), textcoords="offset points", fontsize=7.8, color="#3B6E8C")'
    new = (
        '    ax.annotate("MAXN", (c_lat64_m, c_eng64_m), xytext=(6, -12), textcoords="offset points", fontsize=7.8, color="#3B6E8C")\n'
        '    ax.set_ylim(0.75, 2800)'
    )
    if old in txt:
        p.write_text(txt.replace(old, new, 1), encoding="utf-8")
        print("[修复] 已更新 exp09_orin_analysis_and_plot.py 的 MAXN 标注与纵轴下界")
    else:
        print("[提示] exp09_orin_analysis_and_plot.py 可能已修正，直接重新出图")

    import importlib
    import exp09_orin_analysis_and_plot as exp09
    importlib.reload(exp09)
    data, _ = exp09.load_all_benchmarks()
    png_p, pdf_p = exp09.plot_edge_benchmark(data)
    print(f"[重绘完成] {png_p.name} & {pdf_p.name}")


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== EXP-013: 补齐 Paderborn 5 种子 T3A 基线 & 修复 Orin 帕累托图标注 | 设备: {device} ===")


    cache = {}
    for d in DOMAINS:
        data = np.load(DATA_DIR / f"{d}.npz")
        cache[d] = {
            "X": standardize_windows(data["X"]),
            "y": data["y"].astype(np.int64),
            "bearing_ids": data["bearing_ids"].astype(np.int64),
        }
    gpu_X = {d: torch.from_numpy(cache[d]["X"]).to(device) for d in DOMAINS}
    pairs = [(s, t) for s in DOMAINS for t in DOMAINS if s != t]

    exp10_data = json.loads((RESULTS_DIR / "exp10_paderborn_5seed_ablation.json").read_text(encoding="utf-8"))
    t3a_raw = {proto: {str(s): {} for s in SEEDS} for proto in ("iid", "non_iid")}

    for seed in SEEDS:
        ckpts = {
            d: torch.load(CKPT_DIR / f"source_{d}_seed{seed}.pt", map_location="cpu", weights_only=False)
            for d in DOMAINS
        }
        for src, tgt in pairs:
            pname = f"{DOMAIN_SHORT[src]}->{DOMAIN_SHORT[tgt]}"
            base_state = ckpts[src]["model_state_dict"]
            y_tgt = cache[tgt]["y"]
            b_tgt = cache[tgt]["bearing_ids"]

            for proto in ("iid", "non_iid"):
                order = build_stream_indices(y_tgt, b_tgt, proto, seed)
                X_s = gpu_X[tgt][torch.from_numpy(order).to(device)]
                y_s = y_tgt[order]
                preds = run_t3a_pu(base_state, X_s, device, filter_k=FILTER_K)
                t3a_raw[proto][str(seed)][pname] = {
                    "acc": float(np.mean(preds == y_s) * 100.0),
                    "f1": compute_macro_f1(y_s, preds, NUM_CLASSES) * 100.0,
                    "cat": pair_category(src, tgt),
                }
        ni_m = np.mean([v["acc"] for v in t3a_raw["non_iid"][str(seed)].values()])
        iid_m = np.mean([v["acc"] for v in t3a_raw["iid"][str(seed)].values()])
        print(f"  Seed {seed:4d} T3A 完成 | i.i.d.={iid_m:.2f}% | Non-i.i.d.={ni_m:.2f}%")


    summary_rows = []
    for proto in ("iid", "non_iid"):
        p_label = "i.i.d." if proto == "iid" else "Non-i.i.d."
        ours_5 = np.array([
            np.mean([v["acc"] for v in exp10_data["part_a_raw"][proto]["CBR-SAC v2"][str(s)].values()])
            for s in SEEDS
        ])
        ours_60 = np.array([
            exp10_data["part_a_raw"][proto]["CBR-SAC v2"][str(s)][f"{DOMAIN_SHORT[src]}->{DOMAIN_SHORT[tgt]}"]["acc"]
            for s in SEEDS for src, tgt in pairs
        ])

        s_acc, s_f1, s_spd, s_frc, s_trq = [], [], [], [], []
        for s in SEEDS:
            vals = list(t3a_raw[proto][str(s)].values())
            s_acc.append(np.mean([v["acc"] for v in vals]))
            s_f1.append(np.mean([v["f1"] for v in vals]))
            s_spd.append(np.mean([v["acc"] for v in vals if v["cat"] == "speed"]))
            s_frc.append(np.mean([v["acc"] for v in vals if v["cat"] == "force"]))
            s_trq.append(np.mean([v["acc"] for v in vals if v["cat"] == "torque"]))

        t3a_60 = np.array([
            t3a_raw[proto][str(s)][f"{DOMAIN_SHORT[src]}->{DOMAIN_SHORT[tgt]}"]["acc"]
            for s in SEEDS for src, tgt in pairs
        ])

        if HAS_SCIPY:
            _, pt5 = sp_stats.ttest_rel(ours_5, np.array(s_acc))
            _, pw60 = sp_stats.wilcoxon(ours_60 - t3a_60, zero_method="wilcox")
            sig = f"t5:{format_p_star(float(pt5))} | W60:{format_p_star(float(pw60))}"
        else:
            sig = "N/A"

        summary_rows.append({
            "协议": p_label,
            "方法": "T3A (NeurIPS'21)",
            "12组Acc (Mean±Std)": f"{np.mean(s_acc):.2f} ± {np.std(s_acc, ddof=1):.2f}%",
            "12组F1 (Mean±Std)": f"{np.mean(s_f1):.2f} ± {np.std(s_f1, ddof=1):.2f}%",
            "变转速(6组)": f"{np.mean(s_spd):.2f} ± {np.std(s_spd, ddof=1):.2f}%",
            "变径向力(4组)": f"{np.mean(s_frc):.2f} ± {np.std(s_frc, ddof=1):.2f}%",
            "变扭矩(2组)": f"{np.mean(s_trq):.2f} ± {np.std(s_trq, ddof=1):.2f}%",
            "vs Ours 显著性": sig,
        })

    out_json = RESULTS_DIR / "exp13_paderborn_t3a_addon.json"
    out_json.write_text(json.dumps({"summary": summary_rows, "raw": t3a_raw}, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ Paderborn T3A 补齐结果 ================")
    for r in summary_rows:
        print(
            f"[{r['协议']:<9s} | {r['方法']}] Acc={r['12组Acc (Mean±Std)']} | "
            f"F1={r['12组F1 (Mean±Std)']} | 转速={r['变转速(6组)']} | {r['vs Ours 显著性']}"
        )


    print("\n[Step 2] 修复 Orin 帕累托图标注并重绘...")
    fix_orin_figure()

    elapsed = time.perf_counter() - t0
    log_experiment(
        stage="BaselineAlignment",
        title="补齐 Paderborn 5 种子 T3A 基线（三数据集 6 方法严格对齐）与 Orin 图表微调",
        key_result=(
            f"Paderborn T3A: i.i.d.={summary_rows[0]['12组Acc (Mean±Std)']}, "
            f"Non-i.i.d.={summary_rows[1]['12组Acc (Mean±Std)']} ({summary_rows[1]['vs Ours 显著性']}) | 耗时 {elapsed:.1f}s"
        ),
        config={
            "dataset": "Paderborn 12 cross-condition pairs, 5 seeds [42, 100, 2024, 2025, 2026]",
            "t3a": "filter_k=64 per class (total 192, aligned with RoTTA & CBR-SAC v2)",
            "figure_fix": "exp09 subplot (c) ylim=(0.75, 2800) & MAXN label offset=(6, -12)",
        },
        metrics=summary_rows,
        artifacts=[str(out_json.relative_to(ROOT)), "results/figures/fig_orin_4modes_benchmark.png"],
        notes="完成 Paderborn / CWRU / Ottawa 三套公开数据集 6 种方法完全对称的统计主表对齐。",
        script_name="src/exp13_align_t3a_and_fix_fig.py",
    )
    print(f"\n全部完成！总耗时 {elapsed:.1f}s")


if __name__ == "__main__":
    main()
