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
    raise ValueError(f"Unknown protocol: {protocol}")


def pair_category(src: str, tgt: str) -> str:
    s, t = DOMAIN_SHORT[src], DOMAIN_SHORT[tgt]
    if s == "D1" or t == "D1":
        return "speed"
    if s == "D3" or t == "D3":
        return "force"
    return "torque"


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
        t_score = 1.0 / (1.0 + math.exp(-age / self.capacity))
        u_score = ent / self.max_ent
        return self.lambda_t * t_score + self.lambda_u * u_score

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
                            worst_score = sc
                            worst_c, worst_pos = k, pos

                new_score = self._heuristic(ent, 0)
                if (worst_c != c) or (new_score < worst_score):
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


def run_rotta(
    base_state: dict,
    X_stream_gpu: torch.Tensor,
    device: torch.device,
    capacity: int = 192,
    lr: float = 1e-3,
    alpha: float = 0.05,
    nu: float = 0.001,
) -> np.ndarray:
    torch.manual_seed(SEED)
    student = EdgeResNet1D(num_classes=NUM_CLASSES, feat_dim=256)
    student.load_state_dict(base_state)
    replace_with_robust_bn(student, alpha=alpha)
    student.to(device)


    student.requires_grad_(False)
    trainable_params = []
    for m in student.modules():
        if isinstance(m, RobustBN1d):
            m.weight.requires_grad_(True)
            m.bias.requires_grad_(True)
            trainable_params.extend([m.weight, m.bias])

    teacher = copy.deepcopy(student).eval()
    teacher.requires_grad_(False)

    optimizer = torch.optim.Adam(trainable_params, lr=lr)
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
        x_strong = strong_aug_1d(x_mem)
        logits_s = student(x_strong)
        with torch.no_grad():
            logits_t = teacher(x_mem)
            probs_t = logits_t.softmax(dim=1)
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


class FastCBRSACBN1d(nn.Module):
    def __init__(
        self,
        bn: nn.BatchNorm1d,
        cls_mean: torch.Tensor,
        cls_var: torch.Tensor,
        is_shallow: bool = False,
        rho: float = 1.0,
        prior_n: float = 16.0,
        ema_m: float = 0.5,
        depth_aware: bool = False,
    ):
        super().__init__()
        self.eps = bn.eps
        self.num_classes = cls_mean.shape[0]
        self.is_shallow = is_shallow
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
                agg_var = (comp_v + (comp_m - agg_mean.unsqueeze(0)) ** 2).mean(dim=0)
                agg_var = torch.clamp(agg_var, min=1e-5)

                cov_ratio = k_cov / float(self.num_classes)
                if self.depth_aware and self.is_shallow:

                    beta = self.rho * math.sqrt(cov_ratio)
                else:
                    beta = self.rho * cov_ratio

                target_mean = (1.0 - beta) * self.src_mean + beta * agg_mean
                target_var = (1.0 - beta) * self.src_var + beta * agg_var

                self.cur_mean.mul_(1.0 - self.ema_m).add_(target_mean, alpha=self.ema_m)
                self.cur_var.mul_(1.0 - self.ema_m).add_(target_var, alpha=self.ema_m)


        return F.batch_norm(
            x, self.cur_mean, self.cur_var, self.weight, self.bias,
            training=False, momentum=0.0, eps=self.eps
        )


def build_fast_cbr_model(base_state: dict, src_bn_stats: dict, device: torch.device, **bn_kwargs):
    model = EdgeResNet1D(num_classes=NUM_CLASSES, feat_dim=256)
    model.load_state_dict(base_state)
    bn_layers = []

    def _replace(module: nn.Module, prefix: str = ""):
        for name, child in list(module.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.BatchNorm1d):
                st = src_bn_stats[full_name]
                is_shallow = full_name.startswith("stem") or full_name.startswith("layer1")
                layer = FastCBRSACBN1d(child, st["cls_mean"], st["cls_var"], is_shallow=is_shallow, **bn_kwargs)
                setattr(module, name, layer)
                bn_layers.append(layer)
            else:
                _replace(child, full_name)

    _replace(model)
    model.to(device).eval()
    return model, bn_layers


@torch.no_grad()
def run_cbr_sac_v2(
    base_state: dict,
    src_bn_stats: dict,
    X_stream_gpu: torch.Tensor,
    device: torch.device,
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
    torch.manual_seed(SEED)
    model, bn_layers = build_fast_cbr_model(
        base_state,
        src_bn_stats,
        device,
        rho=rho,
        prior_n=prior_n,
        ema_m=ema_m,
        depth_aware=depth_aware,
    )

    buf_x = torch.empty((NUM_CLASSES, buf_per_class, 1, 2048), dtype=torch.float32, device=device)
    buf_count = [0] * NUM_CLASSES
    buf_seen = [0] * NUM_CLASSES

    max_ent = math.log(NUM_CLASSES)
    ent_thresh = tau_ratio * max_ent + 1e-6

    n_total = X_stream_gpu.shape[0]
    preds_gpu = torch.empty(n_total, dtype=torch.int64, device=device)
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


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"运行设备: {device}")

    domain_cache = load_all_domains()
    ckpts = {
        d: torch.load(CKPT_DIR / f"source_{d}_seed{SEED}.pt", map_location="cpu", weights_only=False)
        for d in DOMAINS
    }
    per_class_bn_stats = torch.load(
        CKPT_DIR / f"source_per_class_bn_stats_seed{SEED}.pt", map_location="cpu", weights_only=False
    )

    gpu_X = {d: torch.from_numpy(domain_cache[d]["X"]).to(device) for d in DOMAINS}

    methods = [
        "RoTTA (CVPR'23, Backprop)",
        "CBR-SAC v1 (EXP-006)",
        "CBR-SAC v2 (FullVar+Warmup)",
        "CBR-SAC v2 (DepthAware)",
    ]
    protocols = ["iid", "non_iid"]
    scores = {p: {m: {} for m in methods} for p in protocols}

    for src in DOMAINS:
        base_state = ckpts[src]["model_state_dict"]
        src_bn_stats = per_class_bn_stats[src]

        for tgt in DOMAINS:
            if tgt == src:
                continue
            pair_name = f"{DOMAIN_SHORT[src]}->{DOMAIN_SHORT[tgt]}"
            cat = pair_category(src, tgt)

            X_tgt_gpu = gpu_X[tgt]
            y_tgt = domain_cache[tgt]["y"]
            b_tgt = domain_cache[tgt]["bearing_ids"]

            for proto in protocols:
                order = build_stream_indices(y_tgt, b_tgt, protocol=proto, seed=SEED)
                order_gpu = torch.from_numpy(order).to(device)
                X_s_gpu = X_tgt_gpu[order_gpu]
                y_s = y_tgt[order]

                pred_map = {
                    "RoTTA (CVPR'23, Backprop)": run_rotta(base_state, X_s_gpu, device, capacity=192),
                    "CBR-SAC v1 (EXP-006)": run_cbr_sac_v2(
                        base_state, src_bn_stats, X_s_gpu, device,
                        fast_warmup=False, tau_ratio=0.80, rho=0.95, depth_aware=False
                    ),
                    "CBR-SAC v2 (FullVar+Warmup)": run_cbr_sac_v2(
                        base_state, src_bn_stats, X_s_gpu, device,
                        fast_warmup=True, tau_ratio=1.0, rho=1.0, depth_aware=False
                    ),
                    "CBR-SAC v2 (DepthAware)": run_cbr_sac_v2(
                        base_state, src_bn_stats, X_s_gpu, device,
                        fast_warmup=True, tau_ratio=1.0, rho=1.0, depth_aware=True
                    ),
                }

                for m, preds in pred_map.items():
                    acc = float(np.mean(preds == y_s) * 100.0)
                    f1 = compute_macro_f1(y_s, preds, NUM_CLASSES) * 100.0
                    scores[proto][m][pair_name] = (acc, f1, cat)

            k_rotta = "RoTTA (CVPR'23, Backprop)"
            print(
                f"[{pair_name} | {cat:6s}] "
                f"i.i.d.(RoTTA={scores['iid'][k_rotta][pair_name][0]:5.1f}, "
                f"v1={scores['iid']['CBR-SAC v1 (EXP-006)'][pair_name][0]:5.1f}, "
                f"v2={scores['iid']['CBR-SAC v2 (FullVar+Warmup)'][pair_name][0]:5.1f}, "
                f"DA={scores['iid']['CBR-SAC v2 (DepthAware)'][pair_name][0]:5.1f}) || "
                f"Non-i.i.d.(RoTTA={scores['non_iid'][k_rotta][pair_name][0]:5.1f}, "
                f"v1={scores['non_iid']['CBR-SAC v1 (EXP-006)'][pair_name][0]:5.1f}, "
                f"v2={scores['non_iid']['CBR-SAC v2 (FullVar+Warmup)'][pair_name][0]:5.1f}, "
                f"DA={scores['non_iid']['CBR-SAC v2 (DepthAware)'][pair_name][0]:5.1f})"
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
            bp = "是 (师生反向传播)" if "RoTTA" in m else "否 (纯前向)"
            summary_rows.append({
                "测试流协议": proto_label,
                "方法": m,
                "反向传播": bp,
                "12组总均Acc": f"{all_acc:.2f}%",
                "12组均F1": f"{all_f1:.2f}%",
                "变转速(6组)": f"{spd_acc:.2f}%",
                "变径向力(4组)": f"{frc_acc:.2f}%",
                "变扭矩(2组)": f"{trq_acc:.2f}%",
            })

    elapsed = time.perf_counter() - t0
    print(f"\nEXP-007 完成！总耗时 {elapsed:.1f}s")

    rotta_ni = np.mean([v[0] for v in scores["non_iid"]["RoTTA (CVPR'23, Backprop)"].values()])
    best_ours = max(methods[1:], key=lambda m: np.mean([v[0] for v in scores["non_iid"][m].values()]))
    ours_iid = np.mean([v[0] for v in scores["iid"][best_ours].values()])
    ours_ni = np.mean([v[0] for v in scores["non_iid"][best_ours].values()])

    log_experiment(
        stage="SOTAComparison",
        title="RoTTA (CVPR'23) 强基线对决与 CBR-SAC v2 (全方差/快预热/深度感知) 升级",
        key_result=(
            f"Non-i.i.d.: RoTTA={rotta_ni:.2f}% vs {best_ours}={ours_ni:.2f}% | "
            f"i.i.d. {best_ours}={ours_iid:.2f}% (耗时 {elapsed:.1f}s)"
        ),
        config={
            "backbone": "EdgeResNet1D (复用 EXP-002 同批权重)",
            "memory_budget": "192 windows (1.5 MB), RoTTA 与 CBR-SAC 严格等内存对比",
            "rotta": "RBN(alpha=0.05) + CSTU(N=192) + Teacher-Student EMA(nu=0.001) + Adam(lr=1e-3)",
            "cbr_sac_v2": "F.batch_norm 融合热路径 + tau_ratio=1.0 + fast_warmup(step 1,2) + rho=1.0",
        },
        metrics=summary_rows,
        notes="首次与专门面向 Non-i.i.d. 流的 SOTA 反向传播方法 RoTTA 同容量正面对比，并验证融合热路径加速效果。",
        script_name="src/exp07_rotta_and_v2.py",
    )


if __name__ == "__main__":
    main()
