import copy
import csv
import json
import math
import random
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
FIG_DIR = RESULTS_DIR / "figures"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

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

SEEDS = [42, 100, 2024, 2025, 2026]
NUM_CLASSES = 3
BATCH_SIZE = 64


TRAIN_EPOCHS = 30
TRAIN_BS = 128
TRAIN_LR = 1e-3
TRAIN_WD = 1e-4
TRAIN_MAX_FILE_ID = 16


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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
            "file_ids": data["file_ids"].astype(np.int64),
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
    raise ValueError(f"Unknown protocol: {protocol}")


def pair_category(src: str, tgt: str) -> str:
    s, t = DOMAIN_SHORT[src], DOMAIN_SHORT[tgt]
    if s == "D1" or t == "D1":
        return "speed"
    if s == "D3" or t == "D3":
        return "force"
    return "torque"


def paired_significance(a: np.ndarray, b: np.ndarray):

    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if HAS_SCIPY:
        _, p_t = sp_stats.ttest_rel(a, b)
        try:
            _, p_w = sp_stats.wilcoxon(diff, zero_method="wilcox")
        except Exception:
            p_w = float("nan")
        return float(p_t), float(p_w)
    return float("nan"), float("nan")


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
def evaluate_simple(model: nn.Module, X: np.ndarray, y: np.ndarray, device: torch.device) -> float:
    model.eval()
    loader = DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y)), batch_size=256, shuffle=False)
    correct, total = 0, 0
    for bx, by in loader:
        preds = model(bx.to(device, non_blocking=True)).argmax(dim=1).cpu()
        correct += int((preds == by).sum().item())
        total += int(by.shape[0])
    return 100.0 * correct / max(total, 1)


@torch.no_grad()
def extract_source_feat_stats(model: nn.Module, X: np.ndarray, y: np.ndarray, device: torch.device):
    model.eval()
    loader = DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y)), batch_size=256, shuffle=False)
    feats_list, y_list = [], []
    for bx, by in loader:
        _, feat = model(bx.to(device, non_blocking=True), return_features=True)
        feats_list.append(feat.cpu().numpy())
        y_list.append(by.numpy())
    feats = np.concatenate(feats_list, axis=0)
    labels = np.concatenate(y_list, axis=0)
    feat_mean = feats.mean(axis=0).astype(np.float32)
    centered = feats - feat_mean
    feat_cov = ((centered.T @ centered) / max(len(feats) - 1, 1)).astype(np.float32)
    prototypes = np.zeros((NUM_CLASSES, feats.shape[1]), dtype=np.float32)
    norm_prototypes = np.zeros((NUM_CLASSES, feats.shape[1]), dtype=np.float32)
    for c in range(NUM_CLASSES):
        proto = feats[labels == c].mean(axis=0)
        prototypes[c] = proto
        norm_prototypes[c] = proto / (np.linalg.norm(proto) + 1e-8)
    return {
        "feat_mean": feat_mean,
        "feat_cov": feat_cov,
        "prototypes": prototypes,
        "norm_prototypes": norm_prototypes,
    }


@torch.no_grad()
def extract_per_class_bn_stats_one(model: nn.Module, X_train: np.ndarray, y_train: np.ndarray, device: torch.device):

    model.eval()
    bn_names = [name for name, m in model.named_modules() if isinstance(m, nn.BatchNorm1d)]
    acc = {}
    cur_y = [None]
    hooks = []

    def make_pre_hook(layer_name: str):
        def _hook(module, inputs):
            x = inputs[0]
            y = cur_y[0]
            c_dim = x.shape[1]
            if layer_name not in acc:
                acc[layer_name] = {
                    "sum": torch.zeros((NUM_CLASSES, c_dim), dtype=torch.float64, device=device),
                    "sq": torch.zeros((NUM_CLASSES, c_dim), dtype=torch.float64, device=device),
                    "cnt": torch.zeros(NUM_CLASSES, dtype=torch.float64, device=device),
                }
            for c in range(NUM_CLASSES):
                mask = (y == c)
                if mask.any():
                    xc = x[mask].double()
                    acc[layer_name]["sum"][c] += xc.sum(dim=(0, 2))
                    acc[layer_name]["sq"][c] += (xc * xc).sum(dim=(0, 2))
                    acc[layer_name]["cnt"][c] += float(xc.shape[0] * xc.shape[2])
        return _hook

    for name, m in model.named_modules():
        if isinstance(m, nn.BatchNorm1d):
            hooks.append(m.register_forward_pre_hook(make_pre_hook(name)))

    loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)), batch_size=256, shuffle=False)
    for bx, by in loader:
        cur_y[0] = by.to(device, non_blocking=True)
        _ = model(bx.to(device, non_blocking=True))

    for h in hooks:
        h.remove()

    out = {}
    for name in bn_names:
        cnt = acc[name]["cnt"].unsqueeze(1).clamp(min=1.0)
        mean = acc[name]["sum"] / cnt
        var = (acc[name]["sq"] / cnt - mean * mean).clamp(min=1e-6)
        out[name] = {
            "cls_mean": mean.float().cpu(),
            "cls_var": var.float().cpu(),
        }
    return out


def ensure_seed_checkpoints_and_stats(seed: int, domain_cache: dict, device: torch.device):
    ckpts = {}
    for d in DOMAINS:
        ckpt_path = CKPT_DIR / f"source_{d}_seed{seed}.pt"
        if ckpt_path.exists():
            ckpts[d] = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            continue

        t0 = time.perf_counter()
        set_seed(seed)
        X_all = domain_cache[d]["X"]
        y_all = domain_cache[d]["y"]
        fids = domain_cache[d]["file_ids"]
        tr_m = fids <= TRAIN_MAX_FILE_ID
        va_m = fids > TRAIN_MAX_FILE_ID
        X_tr, y_tr = X_all[tr_m], y_all[tr_m]
        X_va, y_va = X_all[va_m], y_all[va_m]

        loader = DataLoader(
            TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
            batch_size=TRAIN_BS,
            shuffle=True,
            pin_memory=True,
        )
        model = EdgeResNet1D(num_classes=NUM_CLASSES, feat_dim=256).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=TRAIN_LR, weight_decay=TRAIN_WD)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=TRAIN_EPOCHS)
        crit = nn.CrossEntropyLoss()

        best_acc = -1.0
        best_state = None
        for _ in range(TRAIN_EPOCHS):
            model.train()
            for bx, by in loader:
                bx = bx.to(device, non_blocking=True)
                by = by.to(device, non_blocking=True)
                opt.zero_grad()
                loss = crit(model(bx), by)
                loss.backward()
                opt.step()
            sched.step()
            va_acc = evaluate_simple(model, X_va, y_va, device)
            if va_acc >= best_acc:
                best_acc = va_acc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        src_stats = extract_source_feat_stats(model, X_tr, y_tr, device)
        payload = {
            "source_domain": d,
            "seed": seed,
            "model_state_dict": best_state,
            "source_stats": src_stats,
            "best_val_acc": best_acc,
        }
        torch.save(payload, ckpt_path)
        ckpts[d] = payload
        print(f"  [补训完成] seed={seed} | {DOMAIN_SHORT[d]} ({d}) | ValAcc={best_acc:.2f}% | {time.perf_counter()-t0:.1f}s")

    bn_stat_path = CKPT_DIR / f"source_per_class_bn_stats_seed{seed}.pt"
    if bn_stat_path.exists():
        per_class_bn_stats = torch.load(bn_stat_path, map_location="cpu", weights_only=False)
    else:
        per_class_bn_stats = {}
        for d in DOMAINS:
            model = EdgeResNet1D(num_classes=NUM_CLASSES, feat_dim=256).to(device)
            model.load_state_dict(ckpts[d]["model_state_dict"])
            tr_m = domain_cache[d]["file_ids"] <= TRAIN_MAX_FILE_ID
            per_class_bn_stats[d] = extract_per_class_bn_stats_one(
                model, domain_cache[d]["X"][tr_m], domain_cache[d]["y"][tr_m], device
            )
        torch.save(per_class_bn_stats, bn_stat_path)
        print(f"  [统计提取] 已保存 {bn_stat_path.name}")

    return ckpts, per_class_bn_stats


@torch.no_grad()
def run_source_only(base_state: dict, X_stream_gpu: torch.Tensor, device: torch.device) -> np.ndarray:
    model = EdgeResNet1D(num_classes=NUM_CLASSES, feat_dim=256).to(device)
    model.load_state_dict(base_state)
    model.eval()
    n_total = X_stream_gpu.shape[0]
    preds = torch.empty(n_total, dtype=torch.int64, device=device)
    for start in range(0, n_total, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n_total)
        preds[start:end] = model(X_stream_gpu[start:end]).argmax(dim=1)
    return preds.cpu().numpy()


@torch.no_grad()
def run_bn_adapt(base_state: dict, X_stream_gpu: torch.Tensor, device: torch.device) -> np.ndarray:
    model = EdgeResNet1D(num_classes=NUM_CLASSES, feat_dim=256).to(device)
    model.load_state_dict(base_state)
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm1d):
            m.train()
            m.track_running_stats = False
            m.running_mean = None
            m.running_var = None
    n_total = X_stream_gpu.shape[0]
    preds = torch.empty(n_total, dtype=torch.int64, device=device)
    for start in range(0, n_total, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n_total)
        preds[start:end] = model(X_stream_gpu[start:end]).argmax(dim=1)
    return preds.cpu().numpy()


def run_tent(base_state: dict, X_stream_gpu: torch.Tensor, device: torch.device, lr: float = 1e-3) -> np.ndarray:
    model = EdgeResNet1D(num_classes=NUM_CLASSES, feat_dim=256).to(device)
    model.load_state_dict(base_state)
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
    optimizer = torch.optim.Adam(params, lr=lr)
    n_total = X_stream_gpu.shape[0]
    preds = torch.empty(n_total, dtype=torch.int64, device=device)
    for start in range(0, n_total, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n_total)
        bx = X_stream_gpu[start:end]
        optimizer.zero_grad()
        logits = model(bx)
        preds[start:end] = logits.detach().argmax(dim=1)
        loss = softmax_entropy(logits).mean()
        loss.backward()
        optimizer.step()
    return preds.cpu().numpy()


class RobustBN1d(nn.Module):
    def __init__(self, bn: nn.BatchNorm1d, alpha: float = 0.05):
        super().__init__()
        self.alpha = alpha
        self.eps = bn.eps
        self.register_buffer("running_mean", bn.running_mean.detach().clone())
        self.register_buffer("running_var", bn.running_var.detach().clone())
        self.weight = nn.Parameter(bn.weight.detach().clone())
        self.bias = nn.Parameter(bn.bias.detach().clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and x.shape[0] > 1:
            b_mean = x.mean(dim=(0, 2)).detach()
            b_var = x.var(dim=(0, 2), unbiased=False).detach()
            self.running_mean.mul_(1.0 - self.alpha).add_(b_mean, alpha=self.alpha)
            self.running_var.mul_(1.0 - self.alpha).add_(b_var, alpha=self.alpha)
        return F.batch_norm(
            x, self.running_mean, self.running_var, self.weight, self.bias,
            training=False, momentum=0.0, eps=self.eps
        )


def replace_with_robust_bn(module: nn.Module, alpha: float = 0.05):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm1d):
            setattr(module, name, RobustBN1d(child, alpha=alpha))
        else:
            replace_with_robust_bn(child, alpha=alpha)


def strong_aug_1d(x: torch.Tensor) -> torch.Tensor:
    scale = 1.0 + 0.1 * torch.randn((x.shape[0], 1, 1), device=x.device)
    noise = 0.05 * torch.randn_like(x)
    shift = int(torch.randint(-16, 17, (1,)).item())
    return torch.roll(x * scale + noise, shifts=shift, dims=2)


class CSTUMemoryBank:
    def __init__(self, capacity: int, num_classes: int, device: torch.device,
                 lambda_t: float = 1.0, lambda_u: float = 1.0):
        self.capacity = capacity
        self.num_classes = num_classes
        self.lambda_t = lambda_t
        self.lambda_u = lambda_u
        self.max_ent = math.log(num_classes)
        self.bank_x = torch.empty((capacity, 1, 2048), dtype=torch.float32, device=device)
        self.cls_slots = [[] for _ in range(num_classes)]
        self.free_slots = list(range(capacity))

    def _heuristic(self, ent: float, age: int) -> float:
        return self.lambda_t / (1.0 + math.exp(-age / self.capacity)) + self.lambda_u * (ent / self.max_ent)

    def add_batch(self, bx_gpu: torch.Tensor, preds_np: np.ndarray, ents_np: np.ndarray):
        for c in range(self.num_classes):
            for item in self.cls_slots[c]:
                item[2] += 1
        for i in range(len(preds_np)):
            c = int(preds_np[i])
            ent = float(ents_np[i])
            if self.free_slots:
                slot = self.free_slots.pop()
                self.bank_x[slot] = bx_gpu[i]
                self.cls_slots[c].append([slot, ent, 0])
            else:
                max_len = max(len(s) for s in self.cls_slots)
                cand_classes = [k for k in range(self.num_classes) if len(self.cls_slots[k]) == max_len]
                worst_c, worst_pos, worst_score = -1, -1, -1e9
                for k in cand_classes:
                    for pos, item in enumerate(self.cls_slots[k]):
                        sc = self._heuristic(item[1], item[2])
                        if sc > worst_score:
                            worst_score, worst_c, worst_pos = sc, k, pos
                if (worst_c != c) or (self._heuristic(ent, 0) < worst_score):
                    slot = self.cls_slots[worst_c][worst_pos][0]
                    self.cls_slots[worst_c].pop(worst_pos)
                    self.bank_x[slot] = bx_gpu[i]
                    self.cls_slots[c].append([slot, ent, 0])

    def get_batch(self, device: torch.device):
        slots, ages = [], []
        for c in range(self.num_classes):
            for item in self.cls_slots[c]:
                slots.append(item[0])
                ages.append(item[2])
        if not slots:
            return None, None
        idx_t = torch.tensor(slots, dtype=torch.long, device=device)
        ages_t = torch.tensor(ages, dtype=torch.float32, device=device)
        weights = 1.0 / (1.0 + torch.exp(ages_t / self.capacity))
        return self.bank_x[idx_t], weights


def run_rotta(base_state: dict, X_stream_gpu: torch.Tensor, device: torch.device, seed: int,
              capacity: int = 192, lr: float = 1e-3, alpha: float = 0.05, nu: float = 0.001) -> np.ndarray:
    torch.manual_seed(seed)
    student = EdgeResNet1D(num_classes=NUM_CLASSES, feat_dim=256)
    student.load_state_dict(base_state)
    replace_with_robust_bn(student, alpha=alpha)
    student.to(device)
    student.requires_grad_(False)
    t_params = []
    for m in student.modules():
        if isinstance(m, RobustBN1d):
            m.weight.requires_grad_(True)
            m.bias.requires_grad_(True)
            t_params.extend([m.weight, m.bias])
    teacher = copy.deepcopy(student).eval()
    teacher.requires_grad_(False)
    optimizer = torch.optim.Adam(t_params, lr=lr)
    bank = CSTUMemoryBank(capacity=capacity, num_classes=NUM_CLASSES, device=device)

    n_total = X_stream_gpu.shape[0]
    preds_all = []
    for start in range(0, n_total, BATCH_SIZE):
        bx = X_stream_gpu[start : min(start + BATCH_SIZE, n_total)]
        with torch.no_grad():
            t_logits = teacher(bx)
            t_preds = t_logits.argmax(dim=1)
            t_ent = softmax_entropy(t_logits)
        preds_np = t_preds.cpu().numpy()
        preds_all.append(preds_np)
        bank.add_batch(bx, preds_np, t_ent.cpu().numpy())
        x_mem, w_age = bank.get_batch(device)
        if x_mem is None or len(x_mem) < 4:
            continue
        student.train()
        optimizer.zero_grad()
        logits_s = student(strong_aug_1d(x_mem))
        with torch.no_grad():
            probs_t = teacher(x_mem).softmax(dim=1)
        loss_vec = -(probs_t * logits_s.log_softmax(dim=1)).sum(dim=1)
        loss = (w_age * loss_vec).sum() / (w_age.sum() + 1e-6)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            for p_t, p_s in zip(teacher.parameters(), student.parameters()):
                p_t.data.mul_(1.0 - nu).add_(p_s.data, alpha=nu)
            for b_t, b_s in zip(teacher.buffers(), student.buffers()):
                b_t.data.copy_(b_s.data)
    return np.concatenate(preds_all)


class AblationCBRSACBN1d(nn.Module):


    def __init__(
        self,
        bn: nn.BatchNorm1d,
        cls_mean: torch.Tensor,
        cls_var: torch.Tensor,
        is_shallow: bool = False,
        mode: str = "full",
        rho: float = 1.0,
        prior_n: float = 16.0,
        ema_m: float = 0.5,
        depth_aware: bool = False,
    ):
        super().__init__()
        self.eps = bn.eps
        self.num_classes = cls_mean.shape[0]
        self.is_shallow = is_shallow
        self.mode = mode
        self.rho = rho
        self.prior_n = prior_n
        self.ema_m = ema_m
        self.depth_aware = depth_aware

        self.collect_mode = False
        self.cal_labels = None
        self.cal_seen = None

        self.register_buffer("weight", bn.weight.detach().clone())
        self.register_buffer("bias", bn.bias.detach().clone())
        self.register_buffer("src_mean", bn.running_mean.detach().clone())
        self.register_buffer("src_var", bn.running_var.detach().clone())
        self.register_buffer("src_cls_mean", cls_mean.detach().clone())
        self.register_buffer("src_cls_var", cls_var.detach().clone())
        self.register_buffer("cur_mean", bn.running_mean.detach().clone())
        self.register_buffer("cur_var", bn.running_var.detach().clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.collect_mode:
            if self.mode == "fifo":
                target_mean = x.mean(dim=(0, 2))
                target_var = torch.clamp(x.var(dim=(0, 2), unbiased=False), min=1e-5)
                self.cur_mean.mul_(1.0 - self.ema_m).add_(target_mean, alpha=self.ema_m)
                self.cur_var.mul_(1.0 - self.ema_m).add_(target_var, alpha=self.ema_m)

            elif self.mode == "cbr_only" and self.cal_labels is not None:
                present = [c for c in range(self.num_classes) if self.cal_seen[c] >= 2]
                if present:
                    ms, vs = [], []
                    for c in present:
                        xc = x[self.cal_labels == c]
                        ms.append(xc.mean(dim=(0, 2)))
                        vs.append(xc.var(dim=(0, 2), unbiased=False))
                    ms_t = torch.stack(ms, dim=0)
                    vs_t = torch.stack(vs, dim=0)
                    agg_mean = ms_t.mean(dim=0)
                    agg_var = torch.clamp((vs_t + (ms_t - agg_mean.unsqueeze(0)) ** 2).mean(dim=0), min=1e-5)
                    self.cur_mean.mul_(1.0 - self.ema_m).add_(agg_mean, alpha=self.ema_m)
                    self.cur_var.mul_(1.0 - self.ema_m).add_(agg_var, alpha=self.ema_m)

            elif self.mode == "full" and self.cal_labels is not None:
                present = [c for c in range(self.num_classes) if self.cal_seen[c] >= 2]
                k_cov = len(present)
                if k_cov > 0:
                    comp_m = self.src_cls_mean.clone()
                    comp_v = self.src_cls_var.clone()
                    for c in present:
                        xc = x[self.cal_labels == c]
                        mc = xc.mean(dim=(0, 2))
                        vc = xc.var(dim=(0, 2), unbiased=False)
                        if self.prior_n > 0.0:
                            lam = float(self.cal_seen[c]) / (float(self.cal_seen[c]) + self.prior_n)
                        else:
                            lam = 1.0
                        comp_m[c] = lam * mc + (1.0 - lam) * self.src_cls_mean[c]
                        comp_v[c] = lam * vc + (1.0 - lam) * self.src_cls_var[c]

                    agg_mean = comp_m.mean(dim=0)
                    agg_var = torch.clamp((comp_v + (comp_m - agg_mean.unsqueeze(0)) ** 2).mean(dim=0), min=1e-5)

                    cov_ratio = k_cov / float(self.num_classes)
                    beta = self.rho * (math.sqrt(cov_ratio) if (self.depth_aware and self.is_shallow) else cov_ratio)
                    target_mean = (1.0 - beta) * self.src_mean + beta * agg_mean
                    target_var = (1.0 - beta) * self.src_var + beta * agg_var

                    self.cur_mean.mul_(1.0 - self.ema_m).add_(target_mean, alpha=self.ema_m)
                    self.cur_var.mul_(1.0 - self.ema_m).add_(target_var, alpha=self.ema_m)

        return F.batch_norm(
            x, self.cur_mean, self.cur_var, self.weight, self.bias,
            training=False, momentum=0.0, eps=self.eps
        )


def build_ablation_cbr_model(base_state: dict, src_bn_stats: dict, device: torch.device, **bn_kwargs):
    model = EdgeResNet1D(num_classes=NUM_CLASSES, feat_dim=256)
    model.load_state_dict(base_state)
    bn_layers = []

    def _replace(module: nn.Module, prefix: str = ""):
        for name, child in list(module.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.BatchNorm1d):
                st = src_bn_stats[full_name]
                is_shallow = full_name.startswith("stem") or full_name.startswith("layer1")
                layer = AblationCBRSACBN1d(child, st["cls_mean"], st["cls_var"], is_shallow=is_shallow, **bn_kwargs)
                setattr(module, name, layer)
                bn_layers.append(layer)
            else:
                _replace(child, full_name)

    _replace(model)
    model.to(device).eval()
    return model, bn_layers


@torch.no_grad()
def run_cbr_sac_variant(
    base_state: dict,
    src_bn_stats: dict,
    X_stream_gpu: torch.Tensor,
    device: torch.device,
    seed: int,
    mode: str = "full",
    buf_per_class: int = 64,
    cal_every_steps: int = 4,
    fast_warmup: bool = True,
    tau_ratio: float = 1.0,
    min_replace_prob: float = 0.05,
    rho: float = 1.0,
    prior_n: float = 16.0,
    ema_m: float = 0.5,
    depth_aware: bool = False,
) -> np.ndarray:
    torch.manual_seed(seed)
    model, bn_layers = build_ablation_cbr_model(
        base_state, src_bn_stats, device,
        mode=mode, rho=rho, prior_n=prior_n, ema_m=ema_m, depth_aware=depth_aware
    )

    n_total = X_stream_gpu.shape[0]
    preds_gpu = torch.empty(n_total, dtype=torch.int64, device=device)

    if mode == "fifo":
        cap = buf_per_class * NUM_CLASSES
        ring_x = torch.empty((cap, 1, 2048), dtype=torch.float32, device=device)
        ring_cnt = 0
        ring_ptr = 0
        step = 0
        for start in range(0, n_total, BATCH_SIZE):
            step += 1
            end = min(start + BATCH_SIZE, n_total)
            bx = X_stream_gpu[start:end]
            preds_gpu[start:end] = model(bx).argmax(dim=1)

            m = bx.shape[0]
            first = min(m, cap - ring_ptr)
            ring_x[ring_ptr : ring_ptr + first] = bx[:first]
            if m > first:
                rem = m - first
                ring_x[:rem] = bx[first:]
            ring_ptr = (ring_ptr + m) % cap
            ring_cnt = min(cap, ring_cnt + m)

            do_cal = (step % cal_every_steps == 0) or (fast_warmup and step in (1, 2))
            if do_cal and ring_cnt >= 4:
                for layer in bn_layers:
                    layer.collect_mode = True
                _ = model(ring_x[:ring_cnt])
                for layer in bn_layers:
                    layer.collect_mode = False
        return preds_gpu.cpu().numpy()


    buf_x = torch.empty((NUM_CLASSES, buf_per_class, 1, 2048), dtype=torch.float32, device=device)
    buf_count = [0] * NUM_CLASSES
    buf_seen = [0] * NUM_CLASSES

    max_ent = math.log(NUM_CLASSES)
    ent_thresh = tau_ratio * max_ent + 1e-6
    step = 0

    for start in range(0, n_total, BATCH_SIZE):
        step += 1
        end = min(start + BATCH_SIZE, n_total)
        bx = X_stream_gpu[start:end]

        logits = model(bx)
        yhat = logits.argmax(dim=1)
        preds_gpu[start:end] = yhat

        if tau_ratio < 1.0:
            reliable = softmax_entropy(logits) < ent_thresh
        else:
            reliable = torch.ones_like(yhat, dtype=torch.bool)

        for c in range(NUM_CLASSES):
            idx = torch.nonzero(reliable & (yhat == c), as_tuple=False).squeeze(1)
            m = int(idx.shape[0])
            if m == 0:
                continue
            new_x = bx[idx]

            space = buf_per_class - buf_count[c]
            offset = 0
            if space > 0:
                take = min(m, space)
                buf_x[c, buf_count[c] : buf_count[c] + take] = new_x[:take]
                buf_count[c] += take
                buf_seen[c] += take
                offset = take

            rem = m - offset
            if rem > 0:
                buf_seen[c] += rem
                p_rep = max(buf_per_class / float(buf_seen[c]), min_replace_prob)
                keep_mask = torch.rand(rem, device=device) < p_rep
                k_rep = int(keep_mask.sum().item())
                if k_rep > 0:
                    slots = torch.randint(0, buf_per_class, (k_rep,), device=device)
                    buf_x[c, slots] = new_x[offset:][keep_mask]

        do_cal = (step % cal_every_steps == 0) or (fast_warmup and step in (1, 2))
        if do_cal:
            present = [c for c in range(NUM_CLASSES) if buf_count[c] >= 2]
            if not present:
                continue
            bal_xs, bal_ys = [], []
            for c in present:
                cnt = buf_count[c]
                if cnt == buf_per_class:
                    xc = buf_x[c]
                else:
                    rep = (buf_per_class + cnt - 1) // cnt
                    xc = buf_x[c, :cnt].repeat(rep, 1, 1)[:buf_per_class]
                bal_xs.append(xc)
                bal_ys.append(torch.full((buf_per_class,), c, dtype=torch.int64, device=device))
            x_bal = torch.cat(bal_xs, dim=0)
            y_bal = torch.cat(bal_ys, dim=0)

            for layer in bn_layers:
                layer.collect_mode = True
                layer.cal_labels = y_bal
                layer.cal_seen = buf_seen
            _ = model(x_bal)
            for layer in bn_layers:
                layer.collect_mode = False
                layer.cal_labels = None

    return preds_gpu.cpu().numpy()


def plot_ablation_and_sensitivity(ablation_summary: list, sens_results: dict):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#DDDDDD",
        "legend.fontsize": 8.5,
    })


    fig1, ax = plt.subplots(figsize=(9.6, 4.4), constrained_layout=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.45, color="#AAAAAA")
    ax.set_axisbelow(True)

    labels = [r["short"] for r in ablation_summary]
    iid_m = [r["iid_mean"] for r in ablation_summary]
    iid_s = [r["iid_std"] for r in ablation_summary]
    ni_m = [r["non_iid_mean"] for r in ablation_summary]
    ni_s = [r["non_iid_std"] for r in ablation_summary]

    x = np.arange(len(labels))
    w = 0.35
    b1 = ax.bar(x - w / 2, iid_m, width=w, yerr=iid_s, capsize=3.5, color="#7E9F8B",
                edgecolor="white", error_kw={"elinewidth": 1.0, "ecolor": "#444444"}, label="i.i.d. Stream")
    b2 = ax.bar(x + w / 2, ni_m, width=w, yerr=ni_s, capsize=3.5, color="#3B6E8C",
                edgecolor="white", error_kw={"elinewidth": 1.0, "ecolor": "#444444"}, label="Non-i.i.d. Stream")

    for bars, means, stds in ((b1, iid_m, iid_s), (b2, ni_m, ni_s)):
        for bar, m, s in zip(bars, means, stds):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0, m + s + 1.0, f"{m:.1f}",
                ha="center", va="bottom", fontsize=7.8, color="#222222",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("12-Task Mean Accuracy (%, 5 Seeds)")
    ax.set_ylim(25, 92)
    ax.set_title("Component-wise Ablation Study on Paderborn (12 Cross-Condition Tasks, Mean ± Std)")
    ax.legend(loc="lower right")

    ab_png = FIG_DIR / "fig_exp10_ablation.png"
    ab_pdf = FIG_DIR / "fig_exp10_ablation.pdf"
    fig1.savefig(ab_png, dpi=300)
    fig1.savefig(ab_pdf)
    plt.close(fig1)


    fig2, axes = plt.subplots(1, 3, figsize=(12.2, 3.8), constrained_layout=True)
    panels = [
        ("capacity", "Reservoir Capacity M (windows)", "(a) Buffer Capacity M", 192),
        ("interval", "Calibration Period K (windows)", "(b) Calibration Period K", 256),
        ("prior_n", "Bayesian Prior Strength n0", "(c) Source Prior Strength n0", 16),
    ]

    for ax, (key, xlabel, title, default_val) in zip(axes, panels):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.45, color="#AAAAAA")
        ax.set_axisbelow(True)

        rows = sens_results[key]
        xs = np.arange(len(rows))
        x_labels = [str(r["val"]) for r in rows]
        iid_means = np.array([r["iid_mean"] for r in rows])
        iid_stds = np.array([r["iid_std"] for r in rows])
        ni_means = np.array([r["non_iid_mean"] for r in rows])
        ni_stds = np.array([r["non_iid_std"] for r in rows])

        ax.plot(xs, iid_means, color="#7E9F8B", marker="s", linewidth=1.8, markersize=5.5, label="i.i.d. Stream")
        ax.fill_between(xs, iid_means - iid_stds, iid_means + iid_stds, color="#7E9F8B", alpha=0.18)

        ax.plot(xs, ni_means, color="#3B6E8C", marker="o", linewidth=1.8, markersize=5.5, label="Non-i.i.d. Stream")
        ax.fill_between(xs, ni_means - ni_stds, ni_means + ni_stds, color="#3B6E8C", alpha=0.18)

        if str(default_val) in x_labels:
            d_idx = x_labels.index(str(default_val))
            ax.axvline(d_idx, color="#B86B6B", linestyle=":", linewidth=1.2, label="Default")

        for i, v in enumerate(ni_means):
            ax.text(i, v - 2.3, f"{v:.1f}", ha="center", va="top", fontsize=7.6, color="#2A5168")

        ax.set_xticks(xs)
        ax.set_xticklabels(x_labels)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("12-Task Mean Acc (%)")
        ax.set_ylim(58, 86)
        ax.set_title(title)
        ax.legend(loc="lower right", fontsize=7.8)

    sn_png = FIG_DIR / "fig_exp10_sensitivity.png"
    sn_pdf = FIG_DIR / "fig_exp10_sensitivity.pdf"
    fig2.savefig(sn_png, dpi=300)
    fig2.savefig(sn_pdf)
    plt.close(fig2)
    return ab_png, ab_pdf, sn_png, sn_pdf


def main():
    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== EXP-010: Paderborn 5 种子显著性检验 + 消融 + 超参敏感性 | 设备: {device} ===")

    domain_cache = load_all_domains()
    gpu_X = {d: torch.from_numpy(domain_cache[d]["X"]).to(device) for d in DOMAINS}
    pairs = [(s, t) for s in DOMAINS for t in DOMAINS if s != t]


    print(f"\n[Step 0] 检查/补齐 {len(SEEDS)} 个独立种子权重与逐类 BN 统计...")
    all_ckpts, all_bn_stats = {}, {}
    for seed in SEEDS:
        all_ckpts[seed], all_bn_stats[seed] = ensure_seed_checkpoints_and_stats(seed, domain_cache, device)


    stream_orders = {}
    for seed in SEEDS:
        stream_orders[seed] = {}
        for tgt in DOMAINS:
            stream_orders[seed][tgt] = {
                "iid": build_stream_indices(domain_cache[tgt]["y"], domain_cache[tgt]["bearing_ids"], "iid", seed),
                "non_iid": build_stream_indices(domain_cache[tgt]["y"], domain_cache[tgt]["bearing_ids"], "non_iid", seed),
            }


    print("\n[Part A] 5 种子 × 12 跨工况 SOTA 对比与显著性检验...")
    t_a = time.perf_counter()
    sota_methods = ["Source-Only", "BN-Adapt", "TENT", "RoTTA", "CBR-SAC v2"]
    part_a_raw = {
        proto: {m: {str(seed): {} for seed in SEEDS} for m in sota_methods}
        for proto in ("iid", "non_iid")
    }

    for seed in SEEDS:
        ts = time.perf_counter()
        for src, tgt in pairs:
            pair_name = f"{DOMAIN_SHORT[src]}->{DOMAIN_SHORT[tgt]}"
            base_state = all_ckpts[seed][src]["model_state_dict"]
            src_bn = all_bn_stats[seed][src]
            y_tgt = domain_cache[tgt]["y"]

            for proto in ("iid", "non_iid"):
                order = stream_orders[seed][tgt][proto]
                X_s = gpu_X[tgt][torch.from_numpy(order).to(device)]
                y_s = y_tgt[order]

                preds_map = {
                    "Source-Only": run_source_only(base_state, X_s, device),
                    "BN-Adapt": run_bn_adapt(base_state, X_s, device),
                    "TENT": run_tent(base_state, X_s, device),
                    "RoTTA": run_rotta(base_state, X_s, device, seed=seed, capacity=192),
                    "CBR-SAC v2": run_cbr_sac_variant(
                        base_state, src_bn, X_s, device, seed=seed,
                        mode="full", buf_per_class=64, cal_every_steps=4,
                        fast_warmup=True, tau_ratio=1.0, rho=1.0, prior_n=16.0, ema_m=0.5, depth_aware=False
                    ),
                }
                for m, preds in preds_map.items():
                    acc = float(np.mean(preds == y_s) * 100.0)
                    f1 = compute_macro_f1(y_s, preds, NUM_CLASSES) * 100.0
                    part_a_raw[proto][m][str(seed)][pair_name] = {"acc": acc, "f1": f1, "cat": pair_category(src, tgt)}

        ni_rotta = np.mean([v["acc"] for v in part_a_raw["non_iid"]["RoTTA"][str(seed)].values()])
        ni_ours = np.mean([v["acc"] for v in part_a_raw["non_iid"]["CBR-SAC v2"][str(seed)].values()])
        iid_ours = np.mean([v["acc"] for v in part_a_raw["iid"]["CBR-SAC v2"][str(seed)].values()])
        print(
            f"  Seed {seed:4d} 完成 ({time.perf_counter()-ts:5.1f}s) | "
            f"Non-i.i.d.: RoTTA={ni_rotta:.2f}% vs CBR-SAC v2={ni_ours:.2f}% | i.i.d. Ours={iid_ours:.2f}%"
        )

    print(f"Part A 完成，耗时 {time.perf_counter()-t_a:.1f}s")


    part_a_rows = []
    for proto in ("iid", "non_iid"):
        proto_label = "i.i.d." if proto == "iid" else "Non-i.i.d."
        ours_seed_means = np.array([
            np.mean([v["acc"] for v in part_a_raw[proto]["CBR-SAC v2"][str(s)].values()]) for s in SEEDS
        ])
        ours_all60 = np.array([
            part_a_raw[proto]["CBR-SAC v2"][str(s)][f"{DOMAIN_SHORT[src]}->{DOMAIN_SHORT[tgt]}"]["acc"]
            for s in SEEDS for src, tgt in pairs
        ])

        for m in sota_methods:
            seed_accs, seed_f1s, seed_spd, seed_frc, seed_trq = [], [], [], [], []
            for s in SEEDS:
                vals = list(part_a_raw[proto][m][str(s)].values())
                seed_accs.append(np.mean([v["acc"] for v in vals]))
                seed_f1s.append(np.mean([v["f1"] for v in vals]))
                seed_spd.append(np.mean([v["acc"] for v in vals if v["cat"] == "speed"]))
                seed_frc.append(np.mean([v["acc"] for v in vals if v["cat"] == "force"]))
                seed_trq.append(np.mean([v["acc"] for v in vals if v["cat"] == "torque"]))

            m_all60 = np.array([
                part_a_raw[proto][m][str(s)][f"{DOMAIN_SHORT[src]}->{DOMAIN_SHORT[tgt]}"]["acc"]
                for s in SEEDS for src, tgt in pairs
            ])

            if m == "CBR-SAC v2":
                sig_str = "Reference (Ours)"
            else:
                pt_5, _ = paired_significance(ours_seed_means, np.array(seed_accs))
                pt_60, pw_60 = paired_significance(ours_all60, m_all60)
                sig_str = f"t5:{format_p_star(pt_5)} | W60:{format_p_star(pw_60)}"

            part_a_rows.append({
                "协议": proto_label,
                "方法": m,
                "12组Acc (Mean±Std)": f"{np.mean(seed_accs):.2f} ± {np.std(seed_accs, ddof=1):.2f}%",
                "12组F1 (Mean±Std)": f"{np.mean(seed_f1s):.2f} ± {np.std(seed_f1s, ddof=1):.2f}%",
                "变转速(6组)": f"{np.mean(seed_spd):.2f} ± {np.std(seed_spd, ddof=1):.2f}%",
                "变径向力(4组)": f"{np.mean(seed_frc):.2f} ± {np.std(seed_frc, ddof=1):.2f}%",
                "变扭矩(2组)": f"{np.mean(seed_trq):.2f} ± {np.std(seed_trq, ddof=1):.2f}%",
                "vs Ours 显著性": sig_str,
            })


    print("\n[Part B] 5 种子 × 12 组逐项组件消融...")
    t_b = time.perf_counter()
    ablation_specs = [
        ("A0: Source-Only", "A0\nSource", "reuse", "Source-Only", {}),
        ("A1: + Online BN-Adapt", "A1\n+BN-Adapt", "reuse", "BN-Adapt", {}),
        ("A2: + FIFO Reservoir (No CBR)", "A2\n+FIFO", "cbr", None, {"mode": "fifo", "buf_per_class": 64, "cal_every_steps": 4, "fast_warmup": True}),
        ("A3: + Class-Balanced Reservoir (No SAC)", "A3\n+CBR", "cbr", None, {"mode": "cbr_only", "buf_per_class": 64, "cal_every_steps": 4, "fast_warmup": True}),
        ("A4: + Source-Anchored Completion (v1)", "A4\n+SAC(v1)", "cbr", None, {"mode": "full", "buf_per_class": 64, "cal_every_steps": 4, "fast_warmup": False, "tau_ratio": 0.80, "rho": 0.95, "prior_n": 16.0}),
        ("A5: + FullVar & Warmup (CBR-SAC v2)", "A5\nCBR-SAC v2", "reuse", "CBR-SAC v2", {}),
        ("A6: + Depth-Aware Scaling (v2-DA)", "A6\n+DepthAware", "cbr", None, {"mode": "full", "buf_per_class": 64, "cal_every_steps": 4, "fast_warmup": True, "tau_ratio": 1.0, "rho": 1.0, "prior_n": 16.0, "depth_aware": True}),
    ]

    ablation_summary = []
    ablation_log_rows = []
    base_ni_mean = None

    for name, short, kind, reuse_key, kwargs in ablation_specs:
        seed_iid, seed_ni = [], []
        for seed in SEEDS:
            if kind == "reuse":
                seed_iid.append(np.mean([v["acc"] for v in part_a_raw["iid"][reuse_key][str(seed)].values()]))
                seed_ni.append(np.mean([v["acc"] for v in part_a_raw["non_iid"][reuse_key][str(seed)].values()]))
            else:
                accs_i, accs_n = [], []
                for src, tgt in pairs:
                    base_state = all_ckpts[seed][src]["model_state_dict"]
                    src_bn = all_bn_stats[seed][src]
                    y_tgt = domain_cache[tgt]["y"]
                    for proto, bucket in (("iid", accs_i), ("non_iid", accs_n)):
                        order = stream_orders[seed][tgt][proto]
                        X_s = gpu_X[tgt][torch.from_numpy(order).to(device)]
                        y_s = y_tgt[order]
                        preds = run_cbr_sac_variant(base_state, src_bn, X_s, device, seed=seed, **kwargs)
                        bucket.append(float(np.mean(preds == y_s) * 100.0))
                seed_iid.append(float(np.mean(accs_i)))
                seed_ni.append(float(np.mean(accs_n)))

        im, isd = float(np.mean(seed_iid)), float(np.std(seed_iid, ddof=1))
        nm, nsd = float(np.mean(seed_ni)), float(np.std(seed_ni, ddof=1))
        if base_ni_mean is None:
            base_ni_mean = nm
        delta = nm - base_ni_mean
        ablation_summary.append({
            "name": name, "short": short,
            "iid_mean": im, "iid_std": isd,
            "non_iid_mean": nm, "non_iid_std": nsd,
            "delta_non_iid": delta,
        })
        ablation_log_rows.append({
            "消融变体": name,
            "i.i.d. 12组Acc": f"{im:.2f} ± {isd:.2f}%",
            "Non-i.i.d. 12组Acc": f"{nm:.2f} ± {nsd:.2f}%",
            "相对 Source-Only (Non-i.i.d.)": f"{delta:+.2f}%",
        })
        print(f"  {name:<42s} | i.i.d.={im:5.2f}±{isd:.2f}% | Non-i.i.d.={nm:5.2f}±{nsd:.2f}% ({delta:+.2f}%)")

    print(f"Part B 完成，耗时 {time.perf_counter()-t_b:.1f}s")


    print("\n[Part C] 5 种子 × 12 组三大超参敏感性扫描...")
    t_c = time.perf_counter()

    def eval_setting(buf_per_class: int, cal_every_steps: int, prior_n: float):

        if buf_per_class == 64 and cal_every_steps == 4 and prior_n == 16.0:
            si = [np.mean([v["acc"] for v in part_a_raw["iid"]["CBR-SAC v2"][str(s)].values()]) for s in SEEDS]
            sn = [np.mean([v["acc"] for v in part_a_raw["non_iid"]["CBR-SAC v2"][str(s)].values()]) for s in SEEDS]
            return float(np.mean(si)), float(np.std(si, ddof=1)), float(np.mean(sn)), float(np.std(sn, ddof=1))

        si, sn = [], []
        for seed in SEEDS:
            ai, an = [], []
            for src, tgt in pairs:
                base_state = all_ckpts[seed][src]["model_state_dict"]
                src_bn = all_bn_stats[seed][src]
                y_tgt = domain_cache[tgt]["y"]
                for proto, bucket in (("iid", ai), ("non_iid", an)):
                    order = stream_orders[seed][tgt][proto]
                    X_s = gpu_X[tgt][torch.from_numpy(order).to(device)]
                    y_s = y_tgt[order]
                    preds = run_cbr_sac_variant(
                        base_state, src_bn, X_s, device, seed=seed,
                        mode="full", buf_per_class=buf_per_class, cal_every_steps=cal_every_steps,
                        fast_warmup=True, tau_ratio=1.0, rho=1.0, prior_n=prior_n, ema_m=0.5, depth_aware=False
                    )
                    bucket.append(float(np.mean(preds == y_s) * 100.0))
            si.append(float(np.mean(ai)))
            sn.append(float(np.mean(an)))
        return float(np.mean(si)), float(np.std(si, ddof=1)), float(np.mean(sn)), float(np.std(sn, ddof=1))

    sens_results = {"capacity": [], "interval": [], "prior_n": []}

    for bpc in (16, 32, 64, 128):
        im, isd, nm, nsd = eval_setting(bpc, 4, 16.0)
        cap = bpc * NUM_CLASSES
        sens_results["capacity"].append({
            "val": cap, "mem_mb": round(cap * 2048 * 4 / (1024 * 1024), 2),
            "iid_mean": im, "iid_std": isd, "non_iid_mean": nm, "non_iid_std": nsd,
        })
        print(f"  [容量 M={cap:3d}] i.i.d.={im:.2f}±{isd:.2f}% | Non-i.i.d.={nm:.2f}±{nsd:.2f}%")

    for ces in (1, 2, 4, 8, 16):
        im, isd, nm, nsd = eval_setting(64, ces, 16.0)
        period = ces * BATCH_SIZE
        sens_results["interval"].append({
            "val": period,
            "iid_mean": im, "iid_std": isd, "non_iid_mean": nm, "non_iid_std": nsd,
        })
        print(f"  [周期 K={period:4d}] i.i.d.={im:.2f}±{isd:.2f}% | Non-i.i.d.={nm:.2f}±{nsd:.2f}%")

    for pn in (0, 4, 16, 32, 64):
        im, isd, nm, nsd = eval_setting(64, 4, float(pn))
        sens_results["prior_n"].append({
            "val": pn,
            "iid_mean": im, "iid_std": isd, "non_iid_mean": nm, "non_iid_std": nsd,
        })
        print(f"  [先验 n0={pn:2d}] i.i.d.={im:.2f}±{isd:.2f}% | Non-i.i.d.={nm:.2f}±{nsd:.2f}%")

    print(f"Part C 完成，耗时 {time.perf_counter()-t_c:.1f}s")


    raw_json = RESULTS_DIR / "exp10_paderborn_5seed_ablation.json"
    raw_json.write_text(
        json.dumps({
            "seeds": SEEDS,
            "part_a_raw": part_a_raw,
            "part_a_summary": part_a_rows,
            "part_b_ablation": ablation_summary,
            "part_c_sensitivity": sens_results,
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    csv_path = RESULTS_DIR / "exp10_paderborn_5seed_main_table.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(part_a_rows[0].keys()))
        writer.writeheader()
        writer.writerows(part_a_rows)

    ab_png, ab_pdf, sn_png, sn_pdf = plot_ablation_and_sensitivity(ablation_summary, sens_results)


    print("\n================ Part A: 5 种子 × 12 跨工况主表 ================")
    for r in part_a_rows:
        print(
            f"[{r['协议']:<9s} | {r['方法']:<11s}] Acc={r['12组Acc (Mean±Std)']:<15s} | "
            f"F1={r['12组F1 (Mean±Std)']:<15s} | 转速={r['变转速(6组)']:<14s} | {r['vs Ours 显著性']}"
        )

    ours_ni_row = [r for r in part_a_rows if r["协议"] == "Non-i.i.d." and r["方法"] == "CBR-SAC v2"][0]
    rotta_ni_row = [r for r in part_a_rows if r["协议"] == "Non-i.i.d." and r["方法"] == "RoTTA"][0]
    ours_iid_row = [r for r in part_a_rows if r["协议"] == "i.i.d." and r["方法"] == "CBR-SAC v2"][0]
    elapsed = time.perf_counter() - t_all

    key_res = (
        f"5种子×12组 Non-i.i.d.: CBR-SAC v2={ours_ni_row['12组Acc (Mean±Std)']} vs "
        f"RoTTA={rotta_ni_row['12组Acc (Mean±Std)']} ({rotta_ni_row['vs Ours 显著性']}); "
        f"i.i.d. Ours={ours_iid_row['12组Acc (Mean±Std)']} (总耗时 {elapsed:.1f}s)"
    )


    log_experiment(
        stage="StatisticalValidation",
        title="Paderborn 5 独立随机种子 × 12 跨工况显著性检验、逐项组件消融与超参敏感性分析",
        key_result=key_res,
        config={
            "seeds": str(SEEDS),
            "tasks": "All 12 cross-condition pairs (6 speed, 4 force, 2 torque)",
            "methods": ", ".join(sota_methods),
            "ablation": "A0 Source -> A1 BN-Adapt -> A2 FIFO -> A3 CBR -> A4 +SAC(v1) -> A5 CBR-SAC v2 -> A6 +DepthAware",
            "sensitivity": "M in {48,96,192,384}, K in {64,128,256,512,1024}, n0 in {0,4,16,32,64}",
        },
        metrics=part_a_rows,
        artifacts=[
            str(raw_json.relative_to(ROOT)),
            str(csv_path.relative_to(ROOT)),
            str(ab_png.relative_to(ROOT)),
            str(sn_png.relative_to(ROOT)),
        ],
        notes=(
            "5个独立种子分别重新训练源域模型并随机打乱 Non-i.i.d. 轴承块到达顺序；"
            "同时报告 5 种子均值的配对 t 检验 (t5) 与全部 60 组配对流的 Wilcoxon 符号秩检验 (W60)。\n"
            "消融结果简表: " + " | ".join(
                f"{r['short'].replace(chr(10), ' ')}={r['non_iid_mean']:.2f}%" for r in ablation_summary
            )
        ),
        script_name="src/exp10_paderborn_5seed_ablation.py",
    )

    print(f"\nEXP-010 全部完成！总耗时 {elapsed:.1f}s")
    print(f"生成图表: {ab_png.name}, {sn_png.name}")


if __name__ == "__main__":
    main()
