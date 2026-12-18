import copy
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_logger import log_experiment
from models import EdgeResNet1D, standardize_windows

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "PU_processed"
CKPT_DIR = ROOT / "checkpoints"

DOMAINS = [
    "N15_M07_F10",
    "N09_M07_F10",
    "N15_M01_F10",
    "N15_M07_F04",
]
DOMAIN_SHORT = {
    "N15_M07_F10": "D0",
    "N09_M07_F10": "D1",
    "N15_M01_F10": "D2",
    "N15_M07_F04": "D3",
}

SEED = 42
BATCH_SIZE = 64
NUM_CLASSES = 3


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
    log_probs = logits.log_softmax(dim=1)
    return -(probs * log_probs).sum(dim=1)


def load_all_domains():
    cache = {}
    for d in DOMAINS:
        data = np.load(DATA_DIR / f"{d}.npz")
        cache[d] = {
            "X": standardize_windows(data["X"]),
            "y": data["y"].astype(np.int64),
            "bearing_ids": data["bearing_ids"].astype(np.int64),
        }
    return cache


def build_stream_indices(y: np.ndarray, bearing_ids: np.ndarray, protocol: str, seed: int) -> np.ndarray:

    rng = np.random.default_rng(seed)
    if protocol == "iid":
        return rng.permutation(len(y))
    elif protocol == "non_iid":
        unique_bearings = np.unique(bearing_ids)
        rng.shuffle(unique_bearings)
        idx_blocks = [np.where(bearing_ids == b)[0] for b in unique_bearings]
        return np.concatenate(idx_blocks, axis=0)
    else:
        raise ValueError(f"Unknown protocol: {protocol}")


def configure_bn_params(model: nn.Module):

    model.eval()
    model.requires_grad_(False)
    params = []
    for m in model.modules():
        if isinstance(m, nn.BatchNorm1d):
            m.train()
            m.track_running_stats = False
            m.running_mean = None
            m.running_var = None
            m.requires_grad_(True)
            params.extend([m.weight, m.bias])
    return params


class SAM(torch.optim.Optimizer):


    def __init__(self, params, base_optimizer, rho=0.05, **kwargs):
        defaults = dict(rho=rho, **kwargs)
        super().__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None:
                    continue
                self.state[p]["old_p"] = p.data.clone()
                e_w = p.grad * scale
                p.add_(e_w)
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None or "old_p" not in self.state[p]:
                    continue
                p.data = self.state[p]["old_p"]
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def restore(self, zero_grad=False):
        for group in self.param_groups:
            for p in group["params"]:
                if "old_p" in self.state[p]:
                    p.data = self.state[p]["old_p"]
        if zero_grad:
            self.zero_grad()

    def _grad_norm(self):
        device = self.param_groups[0]["params"][0].device
        norms = [
            p.grad.norm(p=2).to(device)
            for group in self.param_groups
            for p in group["params"]
            if p.grad is not None
        ]
        if not norms:
            return torch.tensor(0.0, device=device)
        return torch.norm(torch.stack(norms), p=2)


@torch.no_grad()
def extract_frozen_features(model: nn.Module, X: np.ndarray, device: torch.device):
    model.eval()
    feats, logits_list = [], []
    for start in range(0, len(X), 256):
        bx = torch.from_numpy(X[start : start + 256]).to(device, non_blocking=True)
        logits, feat = model(bx, return_features=True)
        feats.append(feat.cpu())
        logits_list.append(logits.cpu())
    return torch.cat(feats, dim=0), torch.cat(logits_list, dim=0)


def run_source_only(logits_stream: torch.Tensor) -> np.ndarray:
    return logits_stream.argmax(dim=1).numpy()


@torch.no_grad()
def run_tbn(base_state: dict, X_stream: np.ndarray, device: torch.device) -> np.ndarray:

    model = EdgeResNet1D(num_classes=NUM_CLASSES, feat_dim=256).to(device)
    model.load_state_dict(base_state)
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm1d):
            m.train()
            m.track_running_stats = False
            m.running_mean = None
            m.running_var = None

    preds = []
    for start in range(0, len(X_stream), BATCH_SIZE):
        bx = torch.from_numpy(X_stream[start : start + BATCH_SIZE]).to(device, non_blocking=True)
        if len(bx) == 1:
            model.eval()
        logits = model(bx)
        preds.append(logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(preds)


def run_tent(base_state: dict, X_stream: np.ndarray, device: torch.device, lr: float = 1e-3) -> np.ndarray:

    model = EdgeResNet1D(num_classes=NUM_CLASSES, feat_dim=256).to(device)
    model.load_state_dict(base_state)
    params = configure_bn_params(model)
    optimizer = torch.optim.Adam(params, lr=lr)

    preds = []
    for start in range(0, len(X_stream), BATCH_SIZE):
        bx = torch.from_numpy(X_stream[start : start + BATCH_SIZE]).to(device, non_blocking=True)
        if len(bx) < 2:
            with torch.no_grad():
                preds.append(model(bx).argmax(dim=1).cpu().numpy())
            continue
        optimizer.zero_grad()
        logits = model(bx)
        preds.append(logits.detach().argmax(dim=1).cpu().numpy())
        loss = softmax_entropy(logits).mean()
        loss.backward()
        optimizer.step()
    return np.concatenate(preds)


def run_sar(base_state: dict, X_stream: np.ndarray, device: torch.device, lr: float = 1e-3) -> np.ndarray:

    model = EdgeResNet1D(num_classes=NUM_CLASSES, feat_dim=256).to(device)
    model.load_state_dict(base_state)
    params = configure_bn_params(model)
    optimizer = SAM(params, torch.optim.SGD, lr=lr, momentum=0.9, rho=0.05)

    e0 = 0.4 * math.log(NUM_CLASSES)
    reset_ema_thresh = 0.2
    ema = None
    preds = []

    for start in range(0, len(X_stream), BATCH_SIZE):
        bx = torch.from_numpy(X_stream[start : start + BATCH_SIZE]).to(device, non_blocking=True)
        if len(bx) < 2:
            with torch.no_grad():
                preds.append(model(bx).argmax(dim=1).cpu().numpy())
            continue

        optimizer.zero_grad()
        logits = model(bx)
        preds.append(logits.detach().argmax(dim=1).cpu().numpy())

        ent = softmax_entropy(logits)
        keep1 = torch.where(ent < e0)[0]
        if len(keep1) == 0:
            continue

        loss1 = ent[keep1].mean()
        loss1.backward()
        optimizer.first_step(zero_grad=True)

        logits2 = model(bx)
        ent2 = softmax_entropy(logits2)
        keep2 = torch.where(ent2 < e0)[0]
        if len(keep2) == 0:
            optimizer.restore(zero_grad=True)
            continue

        loss2 = ent2[keep2].mean()
        loss2.backward()
        optimizer.second_step(zero_grad=True)

        val = float(loss2.detach().item())
        ema = val if ema is None else (0.9 * ema + 0.1 * val)
        if ema < reset_ema_thresh:
            model = EdgeResNet1D(num_classes=NUM_CLASSES, feat_dim=256).to(device)
            model.load_state_dict(base_state)
            params = configure_bn_params(model)
            optimizer = SAM(params, torch.optim.SGD, lr=lr, momentum=0.9, rho=0.05)
            ema = None

    return np.concatenate(preds)


@torch.no_grad()
def run_t3a(
    feats_stream: torch.Tensor,
    logits_stream: torch.Tensor,
    fc_weight: torch.Tensor,
    filter_k: int = 50,
) -> np.ndarray:


    w_norm = F.normalize(fc_weight.detach().cpu(), dim=1)
    supports = [w_norm[c : c + 1].clone() for c in range(NUM_CLASSES)]
    ents_bank = [torch.tensor([-1e9], dtype=torch.float32) for _ in range(NUM_CLASSES)]

    preds = []
    for start in range(0, len(feats_stream), BATCH_SIZE):
        z = feats_stream[start : start + BATCH_SIZE]
        z_norm = F.normalize(z, dim=1)
        src_logits = logits_stream[start : start + BATCH_SIZE]
        ent = softmax_entropy(src_logits)
        yhat = src_logits.argmax(dim=1)


        for c in range(NUM_CLASSES):
            mask = yhat == c
            if mask.any():
                supports[c] = torch.cat([supports[c], z_norm[mask]], dim=0)
                ents_bank[c] = torch.cat([ents_bank[c], ent[mask]], dim=0)
                if len(ents_bank[c]) > filter_k + 1:
                    _, top_idx = torch.topk(ents_bank[c], k=filter_k + 1, largest=False)
                    supports[c] = supports[c][top_idx]
                    ents_bank[c] = ents_bank[c][top_idx]

        protos = torch.stack([s.mean(dim=0) for s in supports], dim=0)
        protos = F.normalize(protos, dim=1)
        sim = z_norm @ protos.T
        preds.append(sim.argmax(dim=1).numpy())

    return np.concatenate(preds)


@torch.no_grad()
def run_edgebf_v0(
    feats_stream: torch.Tensor,
    fc_weight: torch.Tensor,
    fc_bias: torch.Tensor,
    source_stats: dict,
    mem_per_class: int = 64,
    tau_ratio: float = 0.5,
) -> np.ndarray:

    src_protos = torch.from_numpy(source_stats["prototypes"]).float()
    src_mean = torch.from_numpy(source_stats["feat_mean"]).float()
    w = fc_weight.detach().cpu().float()
    b = fc_bias.detach().cpu().float()


    mem_feats = [src_protos[c : c + 1].clone() for c in range(NUM_CLASSES)]
    mem_ents = [torch.tensor([-1e9], dtype=torch.float32) for _ in range(NUM_CLASSES)]
    ent_thresh = tau_ratio * math.log(NUM_CLASSES)

    preds = []
    for start in range(0, len(feats_stream), BATCH_SIZE):
        z = feats_stream[start : start + BATCH_SIZE]


        cur_protos = torch.stack([m.mean(dim=0) for m in mem_feats], dim=0)
        est_tgt_mean = cur_protos.mean(dim=0)
        domain_shift = est_tgt_mean - src_mean


        z_aligned = z - domain_shift.unsqueeze(0)
        logits_fc = z_aligned @ w.T + b

        p_norm = F.normalize(cur_protos - est_tgt_mean.unsqueeze(0), dim=1)
        z_centered_norm = F.normalize(z - est_tgt_mean.unsqueeze(0), dim=1)
        logits_proto = (z_centered_norm @ p_norm.T) * 10.0

        logits_fused = 0.5 * logits_fc + 0.5 * logits_proto
        ent = softmax_entropy(logits_fused)
        yhat = logits_fused.argmax(dim=1)


        reliable = ent < ent_thresh
        for c in range(NUM_CLASSES):
            mask = reliable & (yhat == c)
            if mask.any():
                mem_feats[c] = torch.cat([mem_feats[c], z[mask]], dim=0)
                mem_ents[c] = torch.cat([mem_ents[c], ent[mask]], dim=0)
                if len(mem_ents[c]) > mem_per_class + 1:
                    _, top_idx = torch.topk(mem_ents[c], k=mem_per_class + 1, largest=False)
                    mem_feats[c] = mem_feats[c][top_idx]
                    mem_ents[c] = mem_ents[c][top_idx]


        cur_protos = torch.stack([m.mean(dim=0) for m in mem_feats], dim=0)
        est_tgt_mean = cur_protos.mean(dim=0)
        z_aligned = z - (est_tgt_mean - src_mean).unsqueeze(0)
        logits_fc = z_aligned @ w.T + b
        p_norm = F.normalize(cur_protos - est_tgt_mean.unsqueeze(0), dim=1)
        z_centered_norm = F.normalize(z - est_tgt_mean.unsqueeze(0), dim=1)
        logits_final = 0.5 * logits_fc + 0.5 * (z_centered_norm @ p_norm.T) * 10.0
        preds.append(logits_final.argmax(dim=1).numpy())

    return np.concatenate(preds)


def pair_category(src: str, tgt: str) -> str:

    s, t = DOMAIN_SHORT[src], DOMAIN_SHORT[tgt]
    if s == "D1" or t == "D1":
        return "speed"
    if s == "D3" or t == "D3":
        return "force"
    return "torque"


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"运行设备: {device}")

    domain_cache = load_all_domains()
    ckpts = {}
    for d in DOMAINS:
        ckpts[d] = torch.load(CKPT_DIR / f"source_{d}_seed{SEED}.pt", map_location="cpu", weights_only=False)

    methods = ["Source-Only", "TBN (AdaBN)", "TENT", "SAR", "T3A", "EdgeBF-v0"]
    protocols = ["iid", "non_iid"]


    scores = {p: {m: {} for m in methods} for p in protocols}

    for src in DOMAINS:
        base_state = ckpts[src]["model_state_dict"]
        source_stats = ckpts[src]["source_stats"]
        fc_weight = base_state["fc.weight"]
        fc_bias = base_state["fc.bias"]

        frozen_model = EdgeResNet1D(num_classes=NUM_CLASSES, feat_dim=256).to(device)
        frozen_model.load_state_dict(base_state)

        for tgt in DOMAINS:
            if tgt == src:
                continue
            pair_name = f"{DOMAIN_SHORT[src]}->{DOMAIN_SHORT[tgt]}"
            cat = pair_category(src, tgt)

            X_tgt = domain_cache[tgt]["X"]
            y_tgt = domain_cache[tgt]["y"]
            b_tgt = domain_cache[tgt]["bearing_ids"]


            all_feats, all_logits = extract_frozen_features(frozen_model, X_tgt, device)

            for proto in protocols:
                order = build_stream_indices(y_tgt, b_tgt, protocol=proto, seed=SEED)
                X_s = X_tgt[order]
                y_s = y_tgt[order]
                f_s = all_feats[order]
                l_s = all_logits[order]

                pred_map = {
                    "Source-Only": run_source_only(l_s),
                    "TBN (AdaBN)": run_tbn(base_state, X_s, device),
                    "TENT": run_tent(base_state, X_s, device, lr=1e-3),
                    "SAR": run_sar(base_state, X_s, device, lr=1e-3),
                    "T3A": run_t3a(f_s, l_s, fc_weight, filter_k=50),
                    "EdgeBF-v0": run_edgebf_v0(f_s, fc_weight, fc_bias, source_stats),
                }

                for m, preds in pred_map.items():
                    acc = float(np.mean(preds == y_s) * 100.0)
                    f1 = compute_macro_f1(y_s, preds, NUM_CLASSES) * 100.0
                    scores[proto][m][pair_name] = (acc, f1, cat)

            print(
                f"[{pair_name} | {cat:6s}] "
                f"Src={scores['iid']['Source-Only'][pair_name][0]:5.1f} | "
                f"i.i.d.(TBN={scores['iid']['TBN (AdaBN)'][pair_name][0]:5.1f}, "
                f"TENT={scores['iid']['TENT'][pair_name][0]:5.1f}, "
                f"SAR={scores['iid']['SAR'][pair_name][0]:5.1f}, "
                f"T3A={scores['iid']['T3A'][pair_name][0]:5.1f}, "
                f"BF0={scores['iid']['EdgeBF-v0'][pair_name][0]:5.1f}) || "
                f"Non-i.i.d.(TBN={scores['non_iid']['TBN (AdaBN)'][pair_name][0]:5.1f}, "
                f"TENT={scores['non_iid']['TENT'][pair_name][0]:5.1f}, "
                f"SAR={scores['non_iid']['SAR'][pair_name][0]:5.1f}, "
                f"T3A={scores['non_iid']['T3A'][pair_name][0]:5.1f}, "
                f"BF0={scores['non_iid']['EdgeBF-v0'][pair_name][0]:5.1f})"
            )


    summary_rows = []
    for proto in protocols:
        proto_label = "i.i.d. 随机流" if proto == "iid" else "Non-i.i.d. 连续轴承块流"
        for m in methods:
            vals = list(scores[proto][m].values())
            all_acc = np.mean([v[0] for v in vals])
            all_f1 = np.mean([v[1] for v in vals])
            spd_acc = np.mean([v[0] for v in vals if v[2] == "speed"])
            frc_acc = np.mean([v[0] for v in vals if v[2] == "force"])
            trq_acc = np.mean([v[0] for v in vals if v[2] == "torque"])
            trt_ok = "是" if m in ("Source-Only", "T3A", "EdgeBF-v0") else "否"
            summary_rows.append({
                "测试流协议": proto_label,
                "方法": m,
                "兼容静态TRT": trt_ok,
                "12组总均Acc": f"{all_acc:.2f}%",
                "12组均F1": f"{all_f1:.2f}%",
                "变转速(6组)": f"{spd_acc:.2f}%",
                "变径向力(4组)": f"{frc_acc:.2f}%",
                "变扭矩(2组)": f"{trq_acc:.2f}%",
            })

    elapsed = time.perf_counter() - t0
    print(f"\n全部评测完成！总耗时 {elapsed:.1f}s")


    iid_src = np.mean([v[0] for v in scores["iid"]["Source-Only"].values()])
    iid_tent = np.mean([v[0] for v in scores["iid"]["TENT"].values()])
    noniid_tent = np.mean([v[0] for v in scores["non_iid"]["TENT"].values()])
    noniid_bf0 = np.mean([v[0] for v in scores["non_iid"]["EdgeBF-v0"].values()])

    log_experiment(
        stage="TTABenchmark",
        title="Paderborn 12跨工况 TTA 基线摸底 (i.i.d. vs. Non-i.i.d. 连续块流)",
        key_result=(
            f"Src {iid_src:.2f}% | i.i.d. TENT {iid_tent:.2f}% -> Non-i.i.d. TENT {noniid_tent:.2f}% | "
            f"Non-i.i.d. EdgeBF-v0 {noniid_bf0:.2f}%"
        ),
        config={
            "backbone": "EdgeResNet1D (seed=42 checkpoints from EXP-002)",
            "batch_size": BATCH_SIZE,
            "protocols": "iid (shuffled) & non_iid (15 continuous bearing blocks, 1200 windows/block)",
            "methods": ", ".join(methods),
            "tent_lr": 1e-3,
            "sar_lr": "1e-3 (SGD+SAM rho=0.05, E0=0.4*ln3)",
            "t3a_filter_k": 50,
            "edgebf_v0": "mem_per_class=64, tau_ratio=0.5, class-balanced shift alignment",
        },
        metrics=summary_rows,
        notes="首次全面摸底：重点观察 TBN/TENT/SAR 在 Non-i.i.d. 流上的坍塌幅度，以及纯冻结骨干方法在变转速任务上的涨点能力。",
        script_name="src/eval_tta_baselines.py",
    )


if __name__ == "__main__":
    main()
