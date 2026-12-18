import copy
import csv
import json
import math
import random
import sys
import time
from pathlib import Path
import numpy as np
import scipy.io as sio
from scipy.signal import resample_poly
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
from models import EdgeResNet1D

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "Ottawa_raw"
PROC_DIR = ROOT / "data" / "Ottawa_processed"
CKPT_DIR = ROOT / "checkpoints" / "ottawa"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
for _d in (PROC_DIR, CKPT_DIR, RESULTS_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)


DOMAINS = ["A", "B", "C", "D"]
DOMAIN_DESC = {
    "A": "Inc",
    "B": "Dec",
    "C": "Inc-Dec",
    "D": "Dec-Inc",
}
CLS_MAP = {"H": 0, "I": 1, "O": 2, "B": 3, "C": 4}
NUM_CLASSES = 5

DECIMATE_FACTOR = 4
WIN_LEN = 2048
TRAIN_STRIDE = 512
EVAL_STRIDE = 2048

SEEDS = [42, 100, 2024, 2025, 2026]
BATCH_SIZE = 64
MEM_CAPACITY = 200
BUF_PER_CLASS = MEM_CAPACITY // NUM_CLASSES


TRAIN_EPOCHS = 30
TRAIN_BS = 128
TRAIN_LR = 1e-3
TRAIN_WD = 1e-4


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def zscore_windows(X: np.ndarray) -> np.ndarray:
    mean = X.mean(axis=-1, keepdims=True)
    std = X.std(axis=-1, keepdims=True) + 1e-8
    return ((X - mean) / std).astype(np.float32)


def slice_1d(sig: np.ndarray, win_len: int, stride: int) -> np.ndarray:
    n = (len(sig) - win_len) // stride + 1
    idx = np.arange(win_len)[None, :] + (np.arange(n) * stride)[:, None]
    return sig[idx][:, None, :].astype(np.float32)


def prepare_ottawa_datasets() -> dict:

    all_exist = all((PROC_DIR / f"ottawa_{dom}.npz").exists() for dom in DOMAINS)
    if all_exist:
        cache = {}
        for dom in DOMAINS:
            d = np.load(PROC_DIR / f"ottawa_{dom}.npz")
            cache[dom] = {k: d[k] for k in d.files}
        return cache

    mat_files = sorted(RAW_DIR.rglob("*.mat"))
    if len(mat_files) != 60:
        raise RuntimeError(f"在 {RAW_DIR} 找到 {len(mat_files)} 个 .mat 文件，预期为 60 个")


    index = {}
    for p in mat_files:
        parts = p.stem.split("-")
        if len(parts) != 3:
            raise ValueError(f"无法解析文件名格式: {p.name}")
        c_code, dom, tr_str = parts[0].upper(), parts[1].upper(), parts[2]
        if c_code not in CLS_MAP or dom not in DOMAINS:
            raise ValueError(f"未知类别或工况标识: {p.name}")
        index[(dom, CLS_MAP[c_code], int(tr_str))] = p

    if len(index) != 60:
        raise RuntimeError(f"解析到的有效文件组合数 {len(index)} != 60，请检查重复或缺失")

    cache = {}
    for dom in DOMAINS:
        tr_xs, tr_ys = [], []
        va_xs, va_ys = [], []
        ev_xs, ev_ys = [], []

        for cls_id in range(NUM_CLASSES):
            for trial_id in (1, 2, 3):
                p = index[(dom, cls_id, trial_id)]
                m = sio.loadmat(p)
                raw_sig = np.asarray(m["Channel_1"], dtype=np.float64).reshape(-1)
                sig_50k = resample_poly(raw_sig, up=1, down=DECIMATE_FACTOR).astype(np.float32)


                x_ev = zscore_windows(slice_1d(sig_50k, WIN_LEN, EVAL_STRIDE))
                ev_xs.append(x_ev)
                ev_ys.append(np.full(len(x_ev), cls_id, dtype=np.int64))


                if trial_id in (1, 2):
                    x_tr = zscore_windows(slice_1d(sig_50k, WIN_LEN, TRAIN_STRIDE))
                    tr_xs.append(x_tr)
                    tr_ys.append(np.full(len(x_tr), cls_id, dtype=np.int64))
                else:
                    va_xs.append(x_ev)
                    va_ys.append(np.full(len(x_ev), cls_id, dtype=np.int64))

        payload = {
            "X_train": np.concatenate(tr_xs, axis=0),
            "y_train": np.concatenate(tr_ys, axis=0),
            "X_val": np.concatenate(va_xs, axis=0),
            "y_val": np.concatenate(va_ys, axis=0),
            "X_eval": np.concatenate(ev_xs, axis=0),
            "y_eval": np.concatenate(ev_ys, axis=0),
        }
        np.savez(PROC_DIR / f"ottawa_{dom}.npz", **payload)
        cache[dom] = payload
        print(
            f"  [预处理完成] 曲线 {dom} ({DOMAIN_DESC[dom]}): "
            f"train={len(payload['y_train'])}, val={len(payload['y_val'])}, eval={len(payload['y_eval'])}"
        )
    return cache


def compute_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = NUM_CLASSES) -> float:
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


def build_stream_indices(y: np.ndarray, protocol: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if protocol == "iid":
        return rng.permutation(len(y))
    elif protocol == "non_iid":

        cls_order = np.arange(NUM_CLASSES)
        rng.shuffle(cls_order)
        idx_blocks = [np.where(y == c)[0] for c in cls_order]
        return np.concatenate(idx_blocks, axis=0)
    raise ValueError(f"Unknown protocol: {protocol}")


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
        out[name] = {"cls_mean": mean.float().cpu(), "cls_var": var.float().cpu()}
    return out


def ensure_ottawa_seed(seed: int, cache: dict, device: torch.device):
    ckpts = {}
    for dom in DOMAINS:
        ckpt_path = CKPT_DIR / f"source_ottawa_{dom}_seed{seed}.pt"
        if ckpt_path.exists():
            ckpts[dom] = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            continue

        t0 = time.perf_counter()
        set_seed(seed)
        X_tr, y_tr = cache[dom]["X_train"], cache[dom]["y_train"]
        X_va, y_va = cache[dom]["X_val"], cache[dom]["y_val"]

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

        payload = {
            "source_domain": dom,
            "seed": seed,
            "model_state_dict": best_state,
            "best_val_acc": best_acc,
        }
        torch.save(payload, ckpt_path)
        ckpts[dom] = payload
        print(f"  [源域训练] seed={seed:4d} | {dom} ({DOMAIN_DESC[dom]:<7s}) | ValAcc={best_acc:.2f}% | {time.perf_counter()-t0:.1f}s")

    bn_path = CKPT_DIR / f"ottawa_per_class_bn_stats_seed{seed}.pt"
    if bn_path.exists():
        bn_stats = torch.load(bn_path, map_location="cpu", weights_only=False)
    else:
        bn_stats = {}
        for dom in DOMAINS:
            model = EdgeResNet1D(num_classes=NUM_CLASSES, feat_dim=256).to(device)
            model.load_state_dict(ckpts[dom]["model_state_dict"])
            bn_stats[dom] = extract_per_class_bn_stats_one(
                model, cache[dom]["X_train"], cache[dom]["y_train"], device
            )
        torch.save(bn_stats, bn_path)
    return ckpts, bn_stats


@torch.no_grad()
def run_source_only(base_state: dict, X_s: torch.Tensor, device: torch.device) -> np.ndarray:
    model = EdgeResNet1D(num_classes=NUM_CLASSES, feat_dim=256).to(device)
    model.load_state_dict(base_state)
    model.eval()
    n = X_s.shape[0]
    preds = torch.empty(n, dtype=torch.int64, device=device)
    for s in range(0, n, BATCH_SIZE):
        e = min(s + BATCH_SIZE, n)
        preds[s:e] = model(X_s[s:e]).argmax(dim=1)
    return preds.cpu().numpy()


@torch.no_grad()
def run_bn_adapt(base_state: dict, X_s: torch.Tensor, device: torch.device) -> np.ndarray:
    model = EdgeResNet1D(num_classes=NUM_CLASSES, feat_dim=256).to(device)
    model.load_state_dict(base_state)
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm1d):
            m.train()
            m.track_running_stats = False
            m.running_mean = None
            m.running_var = None
    n = X_s.shape[0]
    preds = torch.empty(n, dtype=torch.int64, device=device)
    for s in range(0, n, BATCH_SIZE):
        e = min(s + BATCH_SIZE, n)
        preds[s:e] = model(X_s[s:e]).argmax(dim=1)
    return preds.cpu().numpy()


def run_tent(base_state: dict, X_s: torch.Tensor, device: torch.device, lr: float = 1e-3) -> np.ndarray:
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
    opt = torch.optim.Adam(params, lr=lr)
    n = X_s.shape[0]
    preds = torch.empty(n, dtype=torch.int64, device=device)
    for s in range(0, n, BATCH_SIZE):
        e = min(s + BATCH_SIZE, n)
        opt.zero_grad()
        logits = model(X_s[s:e])
        preds[s:e] = logits.detach().argmax(dim=1)
        softmax_entropy(logits).mean().backward()
        opt.step()
    return preds.cpu().numpy()


@torch.no_grad()
def run_t3a(base_state: dict, X_s: torch.Tensor, device: torch.device, filter_k: int = BUF_PER_CLASS) -> np.ndarray:
    model = EdgeResNet1D(num_classes=NUM_CLASSES, feat_dim=256).to(device)
    model.load_state_dict(base_state)
    model.eval()

    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    fc = linears[-1]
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
        self.bank_x = torch.empty((capacity, 1, WIN_LEN), dtype=torch.float32, device=device)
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


def run_rotta(base_state: dict, X_s: torch.Tensor, device: torch.device, seed: int,
              capacity: int = MEM_CAPACITY, lr: float = 1e-3, alpha: float = 0.05, nu: float = 0.001) -> np.ndarray:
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
    opt = torch.optim.Adam(t_params, lr=lr)
    bank = CSTUMemoryBank(capacity=capacity, num_classes=NUM_CLASSES, device=device)

    n = X_s.shape[0]
    preds_all = []
    for s in range(0, n, BATCH_SIZE):
        bx = X_s[s : min(s + BATCH_SIZE, n)]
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
        opt.zero_grad()
        logits_s = student(strong_aug_1d(x_mem))
        with torch.no_grad():
            probs_t = teacher(x_mem).softmax(dim=1)
        loss_vec = -(probs_t * logits_s.log_softmax(dim=1)).sum(dim=1)
        loss = (w_age * loss_vec).sum() / (w_age.sum() + 1e-6)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for p_t, p_s in zip(teacher.parameters(), student.parameters()):
                p_t.data.mul_(1.0 - nu).add_(p_s.data, alpha=nu)
            for b_t, b_s in zip(teacher.buffers(), student.buffers()):
                b_t.data.copy_(b_s.data)
    return np.concatenate(preds_all)


class FastCBRSACBN1d(nn.Module):
    def __init__(self, bn: nn.BatchNorm1d, cls_mean: torch.Tensor, cls_var: torch.Tensor,
                 rho: float = 1.0, prior_n: float = 16.0, ema_m: float = 0.5):
        super().__init__()
        self.eps = bn.eps
        self.num_classes = cls_mean.shape[0]
        self.rho = rho
        self.prior_n = prior_n
        self.ema_m = ema_m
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
        if self.collect_mode and self.cal_labels is not None:
            present = [c for c in range(self.num_classes) if self.cal_seen[c] >= 2]
            k_cov = len(present)
            if k_cov > 0:
                comp_m = self.src_cls_mean.clone()
                comp_v = self.src_cls_var.clone()
                for c in present:
                    xc = x[self.cal_labels == c]
                    mc = xc.mean(dim=(0, 2))
                    vc = xc.var(dim=(0, 2), unbiased=False)
                    lam = float(self.cal_seen[c]) / (float(self.cal_seen[c]) + self.prior_n)
                    comp_m[c] = lam * mc + (1.0 - lam) * self.src_cls_mean[c]
                    comp_v[c] = lam * vc + (1.0 - lam) * self.src_cls_var[c]

                agg_mean = comp_m.mean(dim=0)
                agg_var = torch.clamp((comp_v + (comp_m - agg_mean.unsqueeze(0)) ** 2).mean(dim=0), min=1e-5)
                beta = self.rho * (k_cov / float(self.num_classes))
                target_mean = (1.0 - beta) * self.src_mean + beta * agg_mean
                target_var = (1.0 - beta) * self.src_var + beta * agg_var
                self.cur_mean.mul_(1.0 - self.ema_m).add_(target_mean, alpha=self.ema_m)
                self.cur_var.mul_(1.0 - self.ema_m).add_(target_var, alpha=self.ema_m)

        return F.batch_norm(
            x, self.cur_mean, self.cur_var, self.weight, self.bias,
            training=False, momentum=0.0, eps=self.eps
        )


@torch.no_grad()
def run_cbr_sac_v2(
    base_state: dict, src_bn_stats: dict, X_s: torch.Tensor, device: torch.device, seed: int,
    buf_per_class: int = BUF_PER_CLASS, cal_every_steps: int = 4, fast_warmup: bool = True,
    min_replace_prob: float = 0.05, rho: float = 1.0, prior_n: float = 16.0, ema_m: float = 0.5,
) -> np.ndarray:
    torch.manual_seed(seed)
    model = EdgeResNet1D(num_classes=NUM_CLASSES, feat_dim=256)
    model.load_state_dict(base_state)
    bn_layers = []

    def _replace(module: nn.Module, prefix: str = ""):
        for name, child in list(module.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.BatchNorm1d):
                st = src_bn_stats[full_name]
                layer = FastCBRSACBN1d(child, st["cls_mean"], st["cls_var"], rho=rho, prior_n=prior_n, ema_m=ema_m)
                setattr(module, name, layer)
                bn_layers.append(layer)
            else:
                _replace(child, full_name)

    _replace(model)
    model.to(device).eval()

    buf_x = torch.empty((NUM_CLASSES, buf_per_class, 1, WIN_LEN), dtype=torch.float32, device=device)
    buf_count = [0] * NUM_CLASSES
    buf_seen = [0] * NUM_CLASSES

    n = X_s.shape[0]
    preds = torch.empty(n, dtype=torch.int64, device=device)
    step = 0

    for s in range(0, n, BATCH_SIZE):
        step += 1
        e = min(s + BATCH_SIZE, n)
        bx = X_s[s:e]
        yhat = model(bx).argmax(dim=1)
        preds[s:e] = yhat

        for c in range(NUM_CLASSES):
            idx = torch.nonzero(yhat == c, as_tuple=False).squeeze(1)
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
                keep = torch.rand(rem, device=device) < p_rep
                k_rep = int(keep.sum().item())
                if k_rep > 0:
                    slots = torch.randint(0, buf_per_class, (k_rep,), device=device)
                    buf_x[c, slots] = new_x[offset:][keep]

        if (step % cal_every_steps == 0) or (fast_warmup and step in (1, 2)):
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

    return preds.cpu().numpy()


def plot_ottawa_results(raw: dict, methods: list, pair_names: list):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#DDDDDD",
        "legend.fontsize": 8.2,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), constrained_layout=True)


    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.45, color="#AAAAAA")
    ax1.set_axisbelow(True)

    x = np.arange(len(methods))
    w = 0.36
    iid_m, iid_s, ni_m, ni_s = [], [], [], []
    for m in methods:
        si = [np.mean([v["acc"] for v in raw["iid"][m][str(s)].values()]) for s in SEEDS]
        sn = [np.mean([v["acc"] for v in raw["non_iid"][m][str(s)].values()]) for s in SEEDS]
        iid_m.append(np.mean(si)); iid_s.append(np.std(si, ddof=1))
        ni_m.append(np.mean(sn)); ni_s.append(np.std(sn, ddof=1))

    b1 = ax1.bar(x - w / 2, iid_m, width=w, yerr=iid_s, capsize=3, color="#7E9F8B", edgecolor="white", label="i.i.d. Stream")
    b2 = ax1.bar(x + w / 2, ni_m, width=w, yerr=ni_s, capsize=3, color="#3B6E8C", edgecolor="white", label="Non-i.i.d. Stream")
    for bars, ms, ss in ((b1, iid_m, iid_s), (b2, ni_m, ni_s)):
        for bar, m_val, s_val in zip(bars, ms, ss):
            ax1.text(bar.get_x() + bar.get_width() / 2.0, m_val + s_val + 1.2, f"{m_val:.1f}", ha="center", va="bottom", fontsize=7.6)

    ax1.set_xticks(x)
    ax1.set_xticklabels([m.replace(" ", "\n") for m in methods], fontsize=8.4)
    ax1.set_ylabel("12-Task Mean Accuracy (%, 5 Seeds)")
    ax1.set_ylim(0, 108)
    ax1.set_title("(a) Ottawa Time-Varying Speed Overall (5-Class, Mean ± Std)")
    ax1.legend(loc="lower right")


    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(True, linestyle="--", linewidth=0.5, alpha=0.45, color="#AAAAAA")
    ax2.set_axisbelow(True)

    xp = np.arange(len(pair_names))
    style_map = [
        ("Source-Only", "#7E9F8B", "s", "--"),
        ("T3A",         "#8E7CA6", "^", "-."),
        ("RoTTA",       "#B86B6B", "D", ":"),
        ("CBR-SAC v2",  "#3B6E8C", "o", "-"),
    ]
    min_y = 100.0
    for m, col, mk, ls in style_map:
        pm_vals = [np.mean([raw["non_iid"][m][str(s)][pn]["acc"] for s in SEEDS]) for pn in pair_names]
        min_y = min(min_y, min(pm_vals))
        ax2.plot(xp, pm_vals, color=col, marker=mk, linestyle=ls, linewidth=1.7, markersize=5.2, label=m)

    ax2.set_xticks(xp)
    ax2.set_xticklabels(pair_names, rotation=35, ha="right", fontsize=8.0)
    ax2.set_xlabel("Cross-Speed-Profile Transfer Task (A:Inc, B:Dec, C:Inc-Dec, D:Dec-Inc)")
    ax2.set_ylabel("Non-i.i.d. Accuracy (%, 5-Seed Mean)")
    ax2.set_ylim(max(0, min_y - 8), 103)
    ax2.set_title("(b) Per-Task Non-i.i.d. Accuracy Across 12 Speed-Profile Shifts")
    ax2.legend(loc="lower left", ncol=2)

    png_path = FIG_DIR / "fig_exp12_ottawa_5class.png"
    pdf_path = FIG_DIR / "fig_exp12_ottawa_5class.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    return png_path, pdf_path


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== EXP-012: Ottawa 连续变转速 5 分类 × 12 跨转速曲线 × 5 种子验证 | 设备: {device} ===")

    print("\n[Step 0] 预处理 Ottawa 60 个 .mat (200 kHz -> 50 kHz 抗混叠降采样)...")
    cache = prepare_ottawa_datasets()
    gpu_X = {dom: torch.from_numpy(cache[dom]["X_eval"]).to(device) for dom in DOMAINS}
    pairs = [(s, t) for s in DOMAINS for t in DOMAINS if s != t]
    pair_names = [f"{s}->{t}" for s, t in pairs]

    print(f"\n[Step 1] 训练/加载 {len(SEEDS)} 个独立种子源域模型与逐类 BN 统计...")
    all_ckpts, all_bn = {}, {}
    for seed in SEEDS:
        all_ckpts[seed], all_bn[seed] = ensure_ottawa_seed(seed, cache, device)

    methods = ["Source-Only", "BN-Adapt", "TENT", "T3A", "RoTTA", "CBR-SAC v2"]
    raw = {proto: {m: {str(s): {} for s in SEEDS} for m in methods} for proto in ("iid", "non_iid")}

    print("\n[Step 2] 开始 5 种子 × 12 跨变转速曲线 × 6 方法评测...")
    for seed in SEEDS:
        ts = time.perf_counter()
        orders = {
            dom: {
                "iid": build_stream_indices(cache[dom]["y_eval"], "iid", seed),
                "non_iid": build_stream_indices(cache[dom]["y_eval"], "non_iid", seed),
            }
            for dom in DOMAINS
        }
        for src, tgt in pairs:
            pname = f"{src}->{tgt}"
            base_state = all_ckpts[seed][src]["model_state_dict"]
            src_bn = all_bn[seed][src]
            y_eval = cache[tgt]["y_eval"]

            for proto in ("iid", "non_iid"):
                order = orders[tgt][proto]
                X_s = gpu_X[tgt][torch.from_numpy(order).to(device)]
                y_s = y_eval[order]

                pred_map = {
                    "Source-Only": run_source_only(base_state, X_s, device),
                    "BN-Adapt": run_bn_adapt(base_state, X_s, device),
                    "TENT": run_tent(base_state, X_s, device),
                    "T3A": run_t3a(base_state, X_s, device, filter_k=BUF_PER_CLASS),
                    "RoTTA": run_rotta(base_state, X_s, device, seed=seed, capacity=MEM_CAPACITY),
                    "CBR-SAC v2": run_cbr_sac_v2(base_state, src_bn, X_s, device, seed=seed),
                }
                for m, preds in pred_map.items():
                    raw[proto][m][str(seed)][pname] = {
                        "acc": float(np.mean(preds == y_s) * 100.0),
                        "f1": compute_macro_f1(y_s, preds, NUM_CLASSES) * 100.0,
                    }

        ni_src = np.mean([v["acc"] for v in raw["non_iid"]["Source-Only"][str(seed)].values()])
        ni_t3a = np.mean([v["acc"] for v in raw["non_iid"]["T3A"][str(seed)].values()])
        ni_rot = np.mean([v["acc"] for v in raw["non_iid"]["RoTTA"][str(seed)].values()])
        ni_our = np.mean([v["acc"] for v in raw["non_iid"]["CBR-SAC v2"][str(seed)].values()])
        print(
            f"  Seed {seed:4d} 完成 ({time.perf_counter()-ts:5.1f}s) | Non-i.i.d.: "
            f"Src={ni_src:.2f}%, T3A={ni_t3a:.2f}%, RoTTA={ni_rot:.2f}%, CBR-SAC v2={ni_our:.2f}%"
        )


    summary_rows = []
    for proto in ("iid", "non_iid"):
        p_label = "i.i.d." if proto == "iid" else "Non-i.i.d."
        ours_5 = np.array([np.mean([v["acc"] for v in raw[proto]["CBR-SAC v2"][str(s)].values()]) for s in SEEDS])
        ours_60 = np.array([raw[proto]["CBR-SAC v2"][str(s)][pn]["acc"] for s in SEEDS for pn in pair_names])

        for m in methods:
            s_acc = [np.mean([v["acc"] for v in raw[proto][m][str(s)].values()]) for s in SEEDS]
            s_f1 = [np.mean([v["f1"] for v in raw[proto][m][str(s)].values()]) for s in SEEDS]
            m_60 = np.array([raw[proto][m][str(s)][pn]["acc"] for s in SEEDS for pn in pair_names])

            if m == "CBR-SAC v2":
                sig = "Reference (Ours)"
            else:
                pt5, _ = paired_significance(ours_5, np.array(s_acc))
                _, pw60 = paired_significance(ours_60, m_60)
                sig = f"t5:{format_p_star(pt5)} | W60:{format_p_star(pw60)}"

            summary_rows.append({
                "协议": p_label,
                "方法": m,
                "反向传播": "是" if m in ("TENT", "RoTTA") else "否 (纯前向)",
                "12组Acc (Mean±Std)": f"{np.mean(s_acc):.2f} ± {np.std(s_acc, ddof=1):.2f}%",
                "12组F1 (Mean±Std)": f"{np.mean(s_f1):.2f} ± {np.std(s_f1, ddof=1):.2f}%",
                "vs Ours 显著性": sig,
            })

    json_path = RESULTS_DIR / "exp12_ottawa_5class_5seed.json"
    json_path.write_text(json.dumps({"seeds": SEEDS, "summary": summary_rows, "raw": raw}, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_path = RESULTS_DIR / "exp12_ottawa_5class_5seed.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    png_path, pdf_path = plot_ottawa_results(raw, methods, pair_names)

    print("\n================ EXP-012: Ottawa 连续变转速 5 分类主表 ================")
    for r in summary_rows:
        print(
            f"[{r['协议']:<9s} | {r['方法']:<11s}] Acc={r['12组Acc (Mean±Std)']:<15s} | "
            f"F1={r['12组F1 (Mean±Std)']:<15s} | {r['vs Ours 显著性']}"
        )

    elapsed = time.perf_counter() - t0
    ni_ours = [r for r in summary_rows if r["协议"] == "Non-i.i.d." and r["方法"] == "CBR-SAC v2"][0]
    ni_rotta = [r for r in summary_rows if r["协议"] == "Non-i.i.d." and r["方法"] == "RoTTA"][0]
    ni_src = [r for r in summary_rows if r["协议"] == "Non-i.i.d." and r["方法"] == "Source-Only"][0]
    iid_ours = [r for r in summary_rows if r["协议"] == "i.i.d." and r["方法"] == "CBR-SAC v2"][0]

    log_experiment(
        stage="CrossDatasetGeneralization",
        title="Ottawa 连续变转速 5 分类 × 12 跨转速曲线 × 5 种子泛化验证（零调参迁移）",
        key_result=(
            f"Non-i.i.d. (连续变转速 5类): CBR-SAC v2={ni_ours['12组Acc (Mean±Std)']} vs "
            f"Source={ni_src['12组Acc (Mean±Std)']} / RoTTA={ni_rotta['12组Acc (Mean±Std)']} | "
            f"i.i.d. Ours={iid_ours['12组Acc (Mean±Std)']} (耗时 {elapsed:.1f}s)"
        ),
        config={
            "dataset": "Ottawa v2 (60 .mat, 5 classes: H/I/O/B/C, 4 time-varying speed profiles: A/B/C/D)",
            "preprocessing": "Channel_1 anti-aliased decimation 200kHz->50kHz, L=2048 (40.96 ms/win), per-window Z-score",
            "split": "Source: trials 1-2 train (stride=512), trial 3 val (stride=2048); Target: trials 1-3 non-overlapping (3660 wins)",
            "memory_budget": "M=200 windows (40/class, ~1.56 MB), RoTTA & CBR-SAC v2 & T3A aligned",
            "hyperparams": "Zero retuning from Paderborn (cal_every=4, prior_n=16, ema_m=0.5, rho=1.0, fast_warmup=True)",
            "seeds": str(SEEDS),
        },
        metrics=summary_rows,
        artifacts=[
            str(json_path.relative_to(ROOT)),
            str(csv_path.relative_to(ROOT)),
            str(png_path.relative_to(ROOT)),
        ],
        notes="验证连续时变转速与类别相关性叠加的非平稳流下，纯前向双路径自适应的跨转速曲线泛化能力。",
        script_name="src/exp12_ottawa_5class_5seed.py",
    )
    print(f"\nEXP-012 完成！总耗时 {elapsed:.1f}s | 图表: {png_path.name}")


if __name__ == "__main__":
    main()
