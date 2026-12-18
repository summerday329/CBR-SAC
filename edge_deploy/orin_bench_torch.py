import argparse
import copy
import json
import math
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PACK_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PACK_DIR))
from models import EdgeResNet1D

SEED = 42
NUM_CLASSES = 3
CKPT_NAME = "source_N15_M07_F10_seed42.pt"
STREAM_NAME = "test_stream_D1.npz"


def safe_torch_load(path: Path):

    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def get_power_mode() -> str:
    try:
        out = subprocess.check_output(["nvpmodel", "-q"], text=True, stderr=subprocess.STDOUT)
        for line in out.splitlines():
            if "NV Power Mode" in line:
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return "Unknown"


def get_process_peak_rss_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return -1.0


class TegrastatsMonitor:


    def __init__(self, interval_ms: int = 100):
        self.interval_ms = interval_ms
        self.proc = None
        self.thread = None
        self.power_mw = []
        self.ram_mb = []
        self.running = False

    def start(self):
        self.power_mw = []
        self.ram_mb = []
        self.running = True
        try:
            self.proc = subprocess.Popen(
                ["tegrastats", "--interval", str(self.interval_ms)],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
            self.thread = threading.Thread(target=self._reader, daemon=True)
            self.thread.start()
        except FileNotFoundError:
            self.proc = None

    def _reader(self):
        pat_pwr = re.compile(r"(?:VDD_IN|POM_5V_IN)\s+(\d+)(?:mW)?")
        pat_ram = re.compile(r"RAM\s+(\d+)/\d+MB")
        while self.running and self.proc and self.proc.stdout:
            line = self.proc.stdout.readline()
            if not line:
                break
            mp = pat_pwr.search(line)
            if mp:
                self.power_mw.append(float(mp.group(1)))
            mr = pat_ram.search(line)
            if mr:
                self.ram_mb.append(float(mr.group(1)))

    def stop(self):
        self.running = False
        if self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except Exception:
                self.proc.kill()
        if self.thread:
            self.thread.join(timeout=2)
        avg_w = float(np.mean(self.power_mw) / 1000.0) if self.power_mw else None
        peak_ram = float(np.max(self.ram_mb)) if self.ram_mb else None
        return avg_w, peak_ram


def build_non_iid_indices(bearing_ids: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ub = np.unique(bearing_ids)
    rng.shuffle(ub)
    return np.concatenate([np.where(bearing_ids == b)[0] for b in ub])


def softmax_entropy(logits: torch.Tensor) -> torch.Tensor:
    probs = logits.softmax(dim=1)
    log_probs = logits.log_softmax(dim=1)
    return -(probs * log_probs).sum(dim=1)


def configure_bn_tent(model: nn.Module):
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


    def __init__(self, capacity: int, num_classes: int, device: torch.device):
        self.capacity = capacity
        self.num_classes = num_classes
        self.max_ent = math.log(num_classes)
        self.bank_x = torch.empty((capacity, 1, 2048), dtype=torch.float32, device=device)
        self.cls_slots = [[] for _ in range(num_classes)]
        self.free_slots = list(range(capacity))

    def _heuristic(self, ent: float, age: int) -> float:
        return (1.0 / (1.0 + math.exp(-age / self.capacity))) + (ent / self.max_ent)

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


def bench_source_only(base_state: dict, X_s: np.ndarray, y_s: np.ndarray, bs: int, device: torch.device):
    model = EdgeResNet1D(num_classes=NUM_CLASSES, feat_dim=256).to(device)
    model.load_state_dict(base_state)
    model.eval()


    with torch.no_grad():
        dummy = torch.zeros((bs, 1, 2048), device=device)
        for _ in range(10):
            _ = model(dummy)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)

    n_total = len(X_s)
    preds = np.empty(n_total, dtype=np.int64)
    step_ms = []

    t0 = time.perf_counter()
    with torch.no_grad():
        for start in range(0, n_total, bs):
            ts = time.perf_counter()
            end = min(start + bs, n_total)
            bx = torch.from_numpy(X_s[start:end]).to(device, non_blocking=True)
            logits = model(bx)
            preds[start:end] = logits.argmax(dim=1).cpu().numpy()
            torch.cuda.synchronize()
            step_ms.append((time.perf_counter() - ts) * 1000.0)
    total_ms = (time.perf_counter() - t0) * 1000.0
    acc = float(np.mean(preds == y_s) * 100.0)
    return acc, total_ms, step_ms


def bench_tent(base_state: dict, X_s: np.ndarray, y_s: np.ndarray, bs: int, device: torch.device):
    model = EdgeResNet1D(num_classes=NUM_CLASSES, feat_dim=256).to(device)
    model.load_state_dict(base_state)
    params = configure_bn_tent(model)
    optimizer = torch.optim.Adam(params, lr=1e-3)


    dummy = torch.randn((bs, 1, 2048), device=device)
    for _ in range(5):
        optimizer.zero_grad()
        softmax_entropy(model(dummy)).mean().backward()
        optimizer.step()
    torch.cuda.synchronize()


    model = EdgeResNet1D(num_classes=NUM_CLASSES, feat_dim=256).to(device)
    model.load_state_dict(base_state)
    params = configure_bn_tent(model)
    optimizer = torch.optim.Adam(params, lr=1e-3)
    torch.cuda.reset_peak_memory_stats(device)

    n_total = len(X_s)
    preds = np.empty(n_total, dtype=np.int64)
    step_ms = []

    t0 = time.perf_counter()
    for start in range(0, n_total, bs):
        ts = time.perf_counter()
        end = min(start + bs, n_total)
        bx = torch.from_numpy(X_s[start:end]).to(device, non_blocking=True)
        optimizer.zero_grad()
        logits = model(bx)
        preds[start:end] = logits.detach().argmax(dim=1).cpu().numpy()
        loss = softmax_entropy(logits).mean()
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize()
        step_ms.append((time.perf_counter() - ts) * 1000.0)
    total_ms = (time.perf_counter() - t0) * 1000.0
    acc = float(np.mean(preds == y_s) * 100.0)
    return acc, total_ms, step_ms


def bench_rotta(base_state: dict, X_s: np.ndarray, y_s: np.ndarray, bs: int, device: torch.device):
    def _init_pair():
        torch.manual_seed(SEED)
        stu = EdgeResNet1D(num_classes=NUM_CLASSES, feat_dim=256)
        stu.load_state_dict(base_state)
        replace_with_robust_bn(stu, alpha=0.05)
        stu.to(device)
        stu.requires_grad_(False)
        t_params = []
        for m in stu.modules():
            if isinstance(m, RobustBN1d):
                m.weight.requires_grad_(True)
                m.bias.requires_grad_(True)
                t_params.extend([m.weight, m.bias])
        tea = copy.deepcopy(stu).eval()
        tea.requires_grad_(False)
        opt = torch.optim.Adam(t_params, lr=1e-3)
        return stu, tea, opt


    student, teacher, optimizer = _init_pair()
    dummy_mem = torch.randn((192, 1, 2048), device=device)
    for _ in range(3):
        optimizer.zero_grad()
        ls = student(strong_aug_1d(dummy_mem))
        with torch.no_grad():
            pt = teacher(dummy_mem).softmax(dim=1)
        (-(pt * ls.log_softmax(dim=1)).sum(dim=1)).mean().backward()
        optimizer.step()
    torch.cuda.synchronize()


    student, teacher, optimizer = _init_pair()
    bank = CSTUMemoryBank(capacity=192, num_classes=NUM_CLASSES, device=device)
    torch.cuda.reset_peak_memory_stats(device)

    n_total = len(X_s)
    preds = np.empty(n_total, dtype=np.int64)
    step_ms = []
    nu = 0.001

    t0 = time.perf_counter()
    for start in range(0, n_total, bs):
        ts = time.perf_counter()
        end = min(start + bs, n_total)
        bx = torch.from_numpy(X_s[start:end]).to(device, non_blocking=True)

        with torch.no_grad():
            t_logits = teacher(bx)
            t_preds = t_logits.argmax(dim=1)
            t_ent = softmax_entropy(t_logits)
        preds_np = t_preds.cpu().numpy()
        preds[start:end] = preds_np

        bank.add_batch(bx, preds_np, t_ent.cpu().numpy())
        x_mem, w_age = bank.get_batch(device)
        if x_mem is not None and len(x_mem) >= 4:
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

        torch.cuda.synchronize()
        step_ms.append((time.perf_counter() - ts) * 1000.0)

    total_ms = (time.perf_counter() - t0) * 1000.0
    acc = float(np.mean(preds == y_s) * 100.0)
    return acc, total_ms, step_ms


def run_worker(method: str, bs: int, max_windows: int):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("未检测到 CUDA GPU，请确认在支持 CUDA 的 Jetson PyTorch 环境中运行。")

    power_mode = get_power_mode()
    ckpt = safe_torch_load(PACK_DIR / CKPT_NAME)
    base_state = ckpt["model_state_dict"]

    stream = np.load(PACK_DIR / STREAM_NAME)
    order = build_non_iid_indices(stream["bearing_ids"], seed=SEED)
    X_s = np.ascontiguousarray(stream["X"][order][:max_windows], dtype=np.float32)
    y_s = stream["y"][order][:max_windows]

    fn_map = {
        "source_pt": bench_source_only,
        "tent": bench_tent,
        "rotta": bench_rotta,
    }
    bench_fn = fn_map[method]

    mon = TegrastatsMonitor(interval_ms=100)
    mon.start()
    acc, total_ms, step_ms = bench_fn(base_state, X_s, y_s, bs, device)

    if total_ms < 1500.0:
        acc, total_ms, step_ms = bench_fn(base_state, X_s, y_s, bs, device)
    avg_w, peak_sys_ram_mb = mon.stop()

    ms_per_win = total_ms / len(X_s)
    wps = len(X_s) / (total_ms / 1000.0)
    peak_rss = get_process_peak_rss_mb()
    cuda_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    cuda_resv_mb = torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0)
    mj_per_win = (avg_w * ms_per_win) if avg_w is not None else None

    result = {
        "power_mode": power_mode,
        "method": method,
        "protocol": "non_iid",
        "batch_size": bs,
        "eval_windows": int(len(X_s)),
        "acc_pct": round(acc, 2) if len(X_s) == len(stream["y"]) else None,
        "ms_per_window": round(ms_per_win, 4),
        "throughput_wps": round(wps, 1),
        "step_p50_ms": round(float(np.percentile(step_ms, 50)), 3),
        "step_p95_ms": round(float(np.percentile(step_ms, 95)), 3),
        "step_p99_ms": round(float(np.percentile(step_ms, 99)), 3),
        "deadline_ms": bs * 32.0,
        "avg_power_w": round(avg_w, 2) if avg_w is not None else None,
        "mj_per_window": round(mj_per_win, 3) if mj_per_win is not None else None,
        "peak_rss_mb": round(peak_rss, 1),
        "cuda_alloc_mb": round(cuda_alloc_mb, 1),
        "cuda_reserved_mb": round(cuda_resv_mb, 1),
        "sys_ram_peak_mb": round(peak_sys_ram_mb, 1) if peak_sys_ram_mb is not None else None,
    }
    print("RESULT_JSON:" + json.dumps(result, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=str, default=None, choices=["source_pt", "tent", "rotta"])
    parser.add_argument("--bs", type=int, default=64)
    parser.add_argument("--max_windows", type=int, default=18000)
    args = parser.parse_args()

    if args.worker is not None:
        run_worker(args.worker, args.bs, args.max_windows)
        return

    power_mode = get_power_mode()
    print(f"=== Jetson Orin Nano Super PyTorch 反向传播基线实测 | 功耗模式: {power_mode} | PyTorch {torch.__version__} ===")


    plan = [
        ("source_pt", 64, 18000),
        ("source_pt", 8,  4000),
        ("source_pt", 1,  1000),
        ("tent",      64, 18000),
        ("tent",      8,  4000),
        ("tent",      1,  1000),
        ("rotta",     64, 18000),
        ("rotta",     8,  1024),
        ("rotta",     1,  256),
    ]

    all_results = []
    for method, bs, max_w in plan:
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker", method,
            "--bs", str(bs),
            "--max_windows", str(max_w),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"[错误] {method} (BS={bs}) 执行失败:\n{proc.stderr}")
            continue

        row = None
        for line in proc.stdout.splitlines():
            if line.startswith("RESULT_JSON:"):
                row = json.loads(line[len("RESULT_JSON:"):])
                break
        if row is None:
            print(f"[警告] 未解析到 {method} (BS={bs}) 输出:\n{proc.stdout}")
            continue

        all_results.append(row)
        acc_str = f"{row['acc_pct']:5.2f}%" if row["acc_pct"] is not None else "  N/A "
        pwr_str = f"{row['avg_power_w']:.2f}W ({row['mj_per_window']:.3f} mJ/win)" if row["avg_power_w"] is not None else "N/A"
        print(
            f"[{method:9s} | BS={bs:2d} | N={max_w:5d}] Acc={acc_str} | "
            f"摊销={row['ms_per_window']:.3f} ms/win ({row['throughput_wps']:6.1f} win/s) | "
            f"P50/P95/P99={row['step_p50_ms']:.2f}/{row['step_p95_ms']:.2f}/{row['step_p99_ms']:.2f} ms "
            f"(截止期 {row['deadline_ms']:.0f} ms) | 功耗={pwr_str} | "
            f"RSS={row['peak_rss_mb']:.0f} MB, CUDA={row['cuda_reserved_mb']:.0f} MB"
        )

    out_file = PACK_DIR / f"orin_torch_bench_{power_mode.replace(' ', '_')}.json"
    out_file.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nPyTorch 实测结果已保存至: {out_file}")


if __name__ == "__main__":
    main()
