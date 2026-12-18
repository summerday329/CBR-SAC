import random
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_logger import log_experiment
from models import EdgeResNet1D, standardize_windows

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "PU_processed"
CKPT_DIR = ROOT / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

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
EPOCHS = 30
BATCH_SIZE = 128
LR = 1e-3
WEIGHT_DECAY = 1e-4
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


def load_all_domains():

    cache = {}
    for d in DOMAINS:
        data = np.load(DATA_DIR / f"{d}.npz")
        X = standardize_windows(data["X"])
        y = data["y"].astype(np.int64)
        file_ids = data["file_ids"].astype(np.int64)
        cache[d] = {"X": X, "y": y, "file_ids": file_ids}
    return cache


@torch.no_grad()
def evaluate(model: nn.Module, X: np.ndarray, y: np.ndarray, device: torch.device, batch_size: int = 256):
    model.eval()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X), torch.from_numpy(y)),
        batch_size=batch_size,
        shuffle=False,
    )
    preds, targets = [], []
    for bx, by in loader:
        bx = bx.to(device, non_blocking=True)
        logits = model(bx)
        preds.append(logits.argmax(dim=1).cpu().numpy())
        targets.append(by.numpy())
    preds = np.concatenate(preds)
    targets = np.concatenate(targets)
    acc = float(np.mean(preds == targets) * 100.0)
    f1 = compute_macro_f1(targets, preds, num_classes=3) * 100.0
    return acc, f1


@torch.no_grad()
def extract_source_stats(model: nn.Module, X: np.ndarray, y: np.ndarray, device: torch.device):

    model.eval()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X), torch.from_numpy(y)),
        batch_size=256,
        shuffle=False,
    )
    feats_list, y_list = [], []
    for bx, by in loader:
        bx = bx.to(device, non_blocking=True)
        _, feat = model(bx, return_features=True)
        feats_list.append(feat.cpu().numpy())
        y_list.append(by.numpy())
    feats = np.concatenate(feats_list, axis=0)
    labels = np.concatenate(y_list, axis=0)

    feat_mean = feats.mean(axis=0).astype(np.float32)
    centered = feats - feat_mean
    feat_cov = ((centered.T @ centered) / max(len(feats) - 1, 1)).astype(np.float32)

    prototypes = np.zeros((3, feats.shape[1]), dtype=np.float32)
    norm_prototypes = np.zeros((3, feats.shape[1]), dtype=np.float32)
    for c in range(3):
        c_feats = feats[labels == c]
        proto = c_feats.mean(axis=0)
        prototypes[c] = proto
        norm_prototypes[c] = proto / (np.linalg.norm(proto) + 1e-8)

    return {
        "feat_mean": feat_mean,
        "feat_cov": feat_cov,
        "prototypes": prototypes,
        "norm_prototypes": norm_prototypes,
    }


def train_one_source(src_domain: str, domain_cache: dict, device: torch.device):
    set_seed(SEED)
    X_all = domain_cache[src_domain]["X"]
    y_all = domain_cache[src_domain]["y"]
    fids = domain_cache[src_domain]["file_ids"]

    train_mask = fids <= TRAIN_MAX_FILE_ID
    val_mask = fids > TRAIN_MAX_FILE_ID

    X_train, y_train = X_all[train_mask], y_all[train_mask]
    X_val, y_val = X_all[val_mask], y_all[val_mask]

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=BATCH_SIZE,
        shuffle=True,
        pin_memory=True,
    )

    model = EdgeResNet1D(num_classes=3, feat_dim=256).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val_acc = -1.0
    best_state = None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for bx, by in train_loader:
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)

            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
        scheduler.step()

        val_acc, _ = evaluate(model, X_val, y_val, device)
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    source_stats = extract_source_stats(model, X_train, y_train, device)

    ckpt_path = CKPT_DIR / f"source_{src_domain}_seed{SEED}.pt"
    torch.save(
        {
            "source_domain": src_domain,
            "seed": SEED,
            "model_state_dict": best_state,
            "source_stats": source_stats,
            "best_val_acc": best_val_acc,
        },
        ckpt_path,
    )
    return model, ckpt_path


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"运行设备: {device}")

    tmp_model = EdgeResNet1D(num_classes=3, feat_dim=256)
    n_params = sum(p.numel() for p in tmp_model.parameters())
    print(f"EdgeResNet1D 参数量: {n_params:,} ({n_params / 1e6:.3f} M)")

    print("正在加载 4 个工况域数据...")
    domain_cache = load_all_domains()

    matrix_rows = []
    in_domain_accs = []
    cross_domain_accs = []
    cross_domain_f1s = []
    saved_ckpts = []

    for src in DOMAINS:
        t_src = time.perf_counter()
        print(f"\n=== 训练源域: {DOMAIN_SHORT[src]} ({src}) ===")
        model, ckpt_path = train_one_source(src, domain_cache, device)
        saved_ckpts.append(str(ckpt_path.relative_to(ROOT)))

        row = {"源域 \\ 目标域": f"{DOMAIN_SHORT[src]} ({src})"}
        src_cross_accs = []

        for tgt in DOMAINS:
            if tgt == src:

                mask = domain_cache[tgt]["file_ids"] > TRAIN_MAX_FILE_ID
                acc, f1 = evaluate(
                    model,
                    domain_cache[tgt]["X"][mask],
                    domain_cache[tgt]["y"][mask],
                    device,
                )
                in_domain_accs.append(acc)
                row[DOMAIN_SHORT[tgt]] = f"**{acc:.2f}%** (域内)"
            else:

                acc, f1 = evaluate(
                    model,
                    domain_cache[tgt]["X"],
                    domain_cache[tgt]["y"],
                    device,
                )
                cross_domain_accs.append(acc)
                cross_domain_f1s.append(f1)
                src_cross_accs.append(acc)
                row[DOMAIN_SHORT[tgt]] = f"{acc:.2f}% / F1:{f1:.2f}"

        row["跨工况均值(Acc)"] = f"{np.mean(src_cross_accs):.2f}%"
        matrix_rows.append(row)
        print(
            f"完成 {DOMAIN_SHORT[src]} (耗时 {time.perf_counter() - t_src:.1f}s) | "
            f"域内Val: {in_domain_accs[-1]:.2f}% | 跨工况均Acc: {np.mean(src_cross_accs):.2f}%"
        )

    avg_in = float(np.mean(in_domain_accs))
    avg_cross_acc = float(np.mean(cross_domain_accs))
    avg_cross_f1 = float(np.mean(cross_domain_f1s))
    elapsed = time.perf_counter() - t0

    print("\n================ Source-Only 跨工况基线汇总 ================")
    print(f"4 域内验证均值 (Acc):      {avg_in:.2f}%")
    print(f"12 组跨工况均值 (Acc):     {avg_cross_acc:.2f}%")
    print(f"12 组跨工况均值 (Macro-F1): {avg_cross_f1:.2f}%")
    print(f"总耗时: {elapsed:.1f}s")

    log_experiment(
        stage="SourceBaseline",
        title="EdgeResNet1D 4工况源域预训练与 12 组跨工况 Source-Only 基线",
        key_result=(
            f"域内Acc {avg_in:.2f}% -> 跨工况均Acc {avg_cross_acc:.2f}% "
            f"(F1 {avg_cross_f1:.2f}%), 耗时 {elapsed:.1f}s"
        ),
        config={
            "model": f"EdgeResNet1D (params={n_params:,}, feat_dim=256)",
            "preprocessing": "per-window Z-score (raw 1D vibration, L=2048)",
            "split": f"source train: file_ids 1~{TRAIN_MAX_FILE_ID}, val: 17~20; target: all 18,000",
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "optimizer": f"AdamW(lr={LR}, wd={WEIGHT_DECAY}) + CosineAnnealingLR",
            "seed": SEED,
        },
        metrics=matrix_rows,
        artifacts=saved_ckpts,
        notes="每个源域 checkpoint 已同步保存离线特征均值、协方差与类原型，供后续严格无源 TTA 使用。",
        script_name="src/train_source.py",
    )


if __name__ == "__main__":
    main()
