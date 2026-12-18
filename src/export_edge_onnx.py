import math
import shutil
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_logger import log_experiment
from models import EdgeResNet1D, standardize_windows

try:
    import onnxruntime as ort
except ImportError:
    ort = None

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "PU_processed"
CKPT_DIR = ROOT / "checkpoints"
PACK_DIR = ROOT / "orin_deploy_pack"
PACK_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
NUM_CLASSES = 3
BUF_PER_CLASS = 64
SRC_DOMAIN = "N15_M07_F10"
TGT_DOMAIN = "N09_M07_F10"


class SidebandAffine1d(nn.Module):


    def __init__(self, start_ch: int, end_ch: int):
        super().__init__()
        self.start_ch = start_ch
        self.end_ch = end_ch

    def forward(self, x: torch.Tensor, bn_affine: torch.Tensor) -> torch.Tensor:
        scale = bn_affine[0, self.start_ch : self.end_ch].view(1, -1, 1)
        shift = bn_affine[1, self.start_ch : self.end_ch].view(1, -1, 1)
        return x * scale + shift


class EdgeHotONNX(nn.Module):


    def __init__(self, base_model: EdgeResNet1D):
        super().__init__()

        self.stem_conv = base_model.stem[0]
        self.stem_relu = nn.ReLU(inplace=False)
        self.stem_pool = base_model.stem[3]

        self.l1_c1, self.l1_c2, self.l1_sc = base_model.layer1.conv1, base_model.layer1.conv2, base_model.layer1.shortcut[0]
        self.l2_c1, self.l2_c2, self.l2_sc = base_model.layer2.conv1, base_model.layer2.conv2, base_model.layer2.shortcut[0]
        self.l3_c1, self.l3_c2, self.l3_sc = base_model.layer3.conv1, base_model.layer3.conv2, base_model.layer3.shortcut[0]

        self.gap = base_model.gap
        self.fc = base_model.fc


        dims = [32, 64, 64, 64, 128, 128, 128, 256, 256, 256]
        self.affines = nn.ModuleList()
        cur = 0
        for d in dims:
            self.affines.append(SidebandAffine1d(cur, cur + d))
            cur += d
        self.total_channels = cur

    def _res_block(self, x, bn_affine, c1, c2, sc, a1, a2, asc):
        out = torch.relu(a1(c1(x), bn_affine))
        out = a2(c2(out), bn_affine)
        res = asc(sc(x), bn_affine)
        return torch.relu(out + res)

    def forward(self, x: torch.Tensor, bn_affine: torch.Tensor) -> torch.Tensor:
        x = self.stem_pool(self.stem_relu(self.affines[0](self.stem_conv(x), bn_affine)))
        x = self._res_block(x, bn_affine, self.l1_c1, self.l1_c2, self.l1_sc, self.affines[1], self.affines[2], self.affines[3])
        x = self._res_block(x, bn_affine, self.l2_c1, self.l2_c2, self.l2_sc, self.affines[4], self.affines[5], self.affines[6])
        x = self._res_block(x, bn_affine, self.l3_c1, self.l3_c2, self.l3_sc, self.affines[7], self.affines[8], self.affines[9])
        feat = self.gap(x).flatten(1)
        return self.fc(feat)


class ColdCalBN1d(nn.Module):


    def __init__(self, bn: nn.BatchNorm1d, cls_mean: torch.Tensor, cls_var: torch.Tensor, ema_m: float = 0.5):
        super().__init__()
        self.eps = bn.eps
        self.ema_m = ema_m
        self.num_features = bn.num_features

        self.register_buffer("weight", bn.weight.detach().clone())
        self.register_buffer("bias", bn.bias.detach().clone())
        self.register_buffer("src_mean", bn.running_mean.detach().clone())
        self.register_buffer("src_var", bn.running_var.detach().clone())
        self.register_buffer("src_cls_mean", cls_mean.detach().clone())
        self.register_buffer("src_cls_var", cls_var.detach().clone())

    def forward(self, x: torch.Tensor, lam: torch.Tensor, beta: torch.Tensor,
                cur_m: torch.Tensor, cur_v: torch.Tensor):

        x_cls = x.view(NUM_CLASSES, BUF_PER_CLASS, self.num_features, -1)
        mc = x_cls.mean(dim=(1, 3))
        diff = x_cls - mc.unsqueeze(1).unsqueeze(3)
        vc = (diff * diff).mean(dim=(1, 3))


        comp_m = lam * mc + (1.0 - lam) * self.src_cls_mean
        comp_v = lam * vc + (1.0 - lam) * self.src_cls_var


        agg_mean = comp_m.mean(dim=0)
        d_m = comp_m - agg_mean.unsqueeze(0)
        agg_var = torch.clamp((comp_v + d_m * d_m).mean(dim=0), min=1e-5)

        target_mean = (1.0 - beta) * self.src_mean + beta * agg_mean
        target_var = (1.0 - beta) * self.src_var + beta * agg_var

        new_m = (1.0 - self.ema_m) * cur_m + self.ema_m * target_mean
        new_v = (1.0 - self.ema_m) * cur_v + self.ema_m * target_var

        scale = self.weight / torch.sqrt(new_v + self.eps)
        shift = self.bias - scale * new_m
        out = x * scale.view(1, -1, 1) + shift.view(1, -1, 1)
        return out, new_m, new_v, scale, shift


class EdgeColdCalONNX(nn.Module):


    def __init__(self, base_model: EdgeResNet1D, src_bn_stats: dict, ema_m: float = 0.5):
        super().__init__()
        self.stem_conv = base_model.stem[0]
        self.stem_pool = base_model.stem[3]
        self.l1_c1, self.l1_c2, self.l1_sc = base_model.layer1.conv1, base_model.layer1.conv2, base_model.layer1.shortcut[0]
        self.l2_c1, self.l2_c2, self.l2_sc = base_model.layer2.conv1, base_model.layer2.conv2, base_model.layer2.shortcut[0]
        self.l3_c1, self.l3_c2, self.l3_sc = base_model.layer3.conv1, base_model.layer3.conv2, base_model.layer3.shortcut[0]

        bn_pairs = [
            ("stem.1", base_model.stem[1]),
            ("layer1.bn1", base_model.layer1.bn1),
            ("layer1.bn2", base_model.layer1.bn2),
            ("layer1.shortcut.1", base_model.layer1.shortcut[1]),
            ("layer2.bn1", base_model.layer2.bn1),
            ("layer2.bn2", base_model.layer2.bn2),
            ("layer2.shortcut.1", base_model.layer2.shortcut[1]),
            ("layer3.bn1", base_model.layer3.bn1),
            ("layer3.bn2", base_model.layer3.bn2),
            ("layer3.shortcut.1", base_model.layer3.shortcut[1]),
        ]
        self.cal_bns = nn.ModuleList()
        self.slices = []
        cur = 0
        for name, bn in bn_pairs:
            st = src_bn_stats[name]
            self.cal_bns.append(ColdCalBN1d(bn, st["cls_mean"], st["cls_var"], ema_m=ema_m))
            self.slices.append((cur, cur + bn.num_features))
            cur += bn.num_features

    def _run_bn(self, idx: int, x, lam, beta, cur_mean_in, cur_var_in, nm_list, nv_list, sc_list, sh_list):
        s, e = self.slices[idx]
        out, nm, nv, sc, sh = self.cal_bns[idx](x, lam, beta, cur_mean_in[s:e], cur_var_in[s:e])
        nm_list.append(nm)
        nv_list.append(nv)
        sc_list.append(sc)
        sh_list.append(sh)
        return out

    def forward(self, x_bal: torch.Tensor, lam: torch.Tensor, beta: torch.Tensor,
                cur_mean_in: torch.Tensor, cur_var_in: torch.Tensor):
        nm_l, nv_l, sc_l, sh_l = [], [], [], []

        x = self._run_bn(0, self.stem_conv(x_bal), lam, beta, cur_mean_in, cur_var_in, nm_l, nv_l, sc_l, sh_l)
        x = self.stem_pool(torch.relu(x))


        h = torch.relu(self._run_bn(1, self.l1_c1(x), lam, beta, cur_mean_in, cur_var_in, nm_l, nv_l, sc_l, sh_l))
        h = self._run_bn(2, self.l1_c2(h), lam, beta, cur_mean_in, cur_var_in, nm_l, nv_l, sc_l, sh_l)
        r = self._run_bn(3, self.l1_sc(x), lam, beta, cur_mean_in, cur_var_in, nm_l, nv_l, sc_l, sh_l)
        x = torch.relu(h + r)


        h = torch.relu(self._run_bn(4, self.l2_c1(x), lam, beta, cur_mean_in, cur_var_in, nm_l, nv_l, sc_l, sh_l))
        h = self._run_bn(5, self.l2_c2(h), lam, beta, cur_mean_in, cur_var_in, nm_l, nv_l, sc_l, sh_l)
        r = self._run_bn(6, self.l2_sc(x), lam, beta, cur_mean_in, cur_var_in, nm_l, nv_l, sc_l, sh_l)
        x = torch.relu(h + r)


        h = torch.relu(self._run_bn(7, self.l3_c1(x), lam, beta, cur_mean_in, cur_var_in, nm_l, nv_l, sc_l, sh_l))
        h = self._run_bn(8, self.l3_c2(h), lam, beta, cur_mean_in, cur_var_in, nm_l, nv_l, sc_l, sh_l)
        r = self._run_bn(9, self.l3_sc(x), lam, beta, cur_mean_in, cur_var_in, nm_l, nv_l, sc_l, sh_l)
        _ = torch.relu(h + r)

        new_mean_out = torch.cat(nm_l, dim=0)
        new_var_out = torch.cat(nv_l, dim=0)
        bn_affine_out = torch.stack([torch.cat(sc_l, dim=0), torch.cat(sh_l, dim=0)], dim=0)
        return new_mean_out, new_var_out, bn_affine_out


def extract_initial_bn_vectors(base_model: EdgeResNet1D):

    bns = [
        base_model.stem[1],
        base_model.layer1.bn1, base_model.layer1.bn2, base_model.layer1.shortcut[1],
        base_model.layer2.bn1, base_model.layer2.bn2, base_model.layer2.shortcut[1],
        base_model.layer3.bn1, base_model.layer3.bn2, base_model.layer3.shortcut[1],
    ]
    means, vars_, scales, shifts = [], [], [], []
    for bn in bns:
        m = bn.running_mean.detach().cpu().numpy().astype(np.float32)
        v = bn.running_var.detach().cpu().numpy().astype(np.float32)
        w = bn.weight.detach().cpu().numpy().astype(np.float32)
        b = bn.bias.detach().cpu().numpy().astype(np.float32)
        sc = w / np.sqrt(v + bn.eps)
        sh = b - sc * m
        means.append(m)
        vars_.append(v)
        scales.append(sc)
        shifts.append(sh)
    init_mean = np.concatenate(means)
    init_var = np.concatenate(vars_)
    init_affine = np.stack([np.concatenate(scales), np.concatenate(shifts)], axis=0)
    return init_mean, init_var, init_affine


def safe_onnx_export(model, args, save_path, **kwargs):

    import inspect
    sig = inspect.signature(torch.onnx.export)
    if "dynamo" in sig.parameters:
        kwargs["dynamo"] = False
    torch.onnx.export(model, args, str(save_path), opset_version=17, **kwargs)


def run_ort_cbr_sac_v2(
    hot_sess, cold_sess, init_mean, init_var, init_affine,
    X_stream: np.ndarray, batch_size: int = 64, prior_n: float = 16.0,
    cal_every_steps: int = 4, min_replace_prob: float = 0.05
) -> np.ndarray:

    rng = np.random.default_rng(SEED)
    cur_mean = init_mean.copy()
    cur_var = init_var.copy()
    cur_affine = init_affine.copy()

    buf_x = np.zeros((NUM_CLASSES, BUF_PER_CLASS, 1, 2048), dtype=np.float32)
    buf_count = [0] * NUM_CLASSES
    buf_seen = [0] * NUM_CLASSES

    n_total = len(X_stream)
    preds = np.empty(n_total, dtype=np.int64)
    step = 0

    for start in range(0, n_total, batch_size):
        step += 1
        end = min(start + batch_size, n_total)
        bx = X_stream[start:end]

        logits = hot_sess.run(None, {"x": bx, "bn_affine": cur_affine})[0]
        yhat = logits.argmax(axis=1)
        preds[start:end] = yhat


        for c in range(NUM_CLASSES):
            idx = np.where(yhat == c)[0]
            m = len(idx)
            if m == 0:
                continue
            new_x = bx[idx]

            space = BUF_PER_CLASS - buf_count[c]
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
                p_rep = max(BUF_PER_CLASS / float(buf_seen[c]), min_replace_prob)
                keep = rng.random(rem) < p_rep
                k_rep = int(keep.sum())
                if k_rep > 0:
                    slots = rng.integers(0, BUF_PER_CLASS, size=k_rep)
                    buf_x[c, slots] = new_x[offset:][keep]


        if (step % cal_every_steps == 0) or (step in (1, 2)):
            present = [c for c in range(NUM_CLASSES) if buf_count[c] >= 2]
            if not present:
                continue

            x_bal = np.zeros((NUM_CLASSES, BUF_PER_CLASS, 1, 2048), dtype=np.float32)
            lam = np.zeros((NUM_CLASSES, 1), dtype=np.float32)
            for c in present:
                cnt = buf_count[c]
                if cnt == BUF_PER_CLASS:
                    x_bal[c] = buf_x[c]
                else:
                    rep = (BUF_PER_CLASS + cnt - 1) // cnt
                    x_bal[c] = np.tile(buf_x[c, :cnt], (rep, 1, 1, 1))[:BUF_PER_CLASS]
                lam[c, 0] = float(buf_seen[c]) / (float(buf_seen[c]) + prior_n)

            x_bal_flat = x_bal.reshape(NUM_CLASSES * BUF_PER_CLASS, 1, 2048)
            beta = np.array([len(present) / float(NUM_CLASSES)], dtype=np.float32)

            cur_mean, cur_var, cur_affine = cold_sess.run(
                None,
                {
                    "x_bal": x_bal_flat,
                    "lam": lam,
                    "beta": beta,
                    "cur_mean_in": cur_mean,
                    "cur_var_in": cur_var,
                },
            )

    return preds


def main():
    t0 = time.perf_counter()
    ckpt_path = CKPT_DIR / f"source_{SRC_DOMAIN}_seed{SEED}.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    bn_stats = torch.load(CKPT_DIR / f"source_per_class_bn_stats_seed{SEED}.pt", map_location="cpu", weights_only=False)

    base_model = EdgeResNet1D(num_classes=NUM_CLASSES, feat_dim=256)
    base_model.load_state_dict(ckpt["model_state_dict"])
    base_model.eval()

    init_mean, init_var, init_affine = extract_initial_bn_vectors(base_model)
    hot_model = EdgeHotONNX(base_model).eval()
    cold_model = EdgeColdCalONNX(base_model, bn_stats[SRC_DOMAIN], ema_m=0.5).eval()


    hot_onnx_path = PACK_DIR / "edge_hot.onnx"
    cold_onnx_path = PACK_DIR / "edge_cold_cal.onnx"

    dummy_x = torch.randn(1, 1, 2048)
    dummy_affine = torch.from_numpy(init_affine)
    safe_onnx_export(
        hot_model,
        (dummy_x, dummy_affine),
        hot_onnx_path,
        input_names=["x", "bn_affine"],
        output_names=["logits"],
        dynamic_axes={"x": {0: "batch"}, "logits": {0: "batch"}},
    )

    dummy_xbal = torch.randn(NUM_CLASSES * BUF_PER_CLASS, 1, 2048)
    dummy_lam = torch.ones(NUM_CLASSES, 1, dtype=torch.float32)
    dummy_beta = torch.tensor([1.0], dtype=torch.float32)
    dummy_m = torch.from_numpy(init_mean)
    dummy_v = torch.from_numpy(init_var)
    safe_onnx_export(
        cold_model,
        (dummy_xbal, dummy_lam, dummy_beta, dummy_m, dummy_v),
        cold_onnx_path,
        input_names=["x_bal", "lam", "beta", "cur_mean_in", "cur_var_in"],
        output_names=["new_mean_out", "new_var_out", "bn_affine_out"],
    )

    hot_mb = hot_onnx_path.stat().st_size / (1024 * 1024)
    cold_mb = cold_onnx_path.stat().st_size / (1024 * 1024)
    print(f"已导出热路径 ONNX: {hot_onnx_path.name} ({hot_mb:.2f} MB)")
    print(f"已导出冷路径 ONNX: {cold_onnx_path.name} ({cold_mb:.2f} MB)")


    np.savez(
        PACK_DIR / "init_bn_state.npz",
        init_mean=init_mean,
        init_var=init_var,
        init_affine=init_affine,
    )
    shutil.copy2(ckpt_path, PACK_DIR / ckpt_path.name)
    shutil.copy2(ROOT / "src" / "models.py", PACK_DIR / "models.py")


    tgt_raw = np.load(DATA_DIR / f"{TGT_DOMAIN}.npz")
    X_tgt = standardize_windows(tgt_raw["X"])
    y_tgt = tgt_raw["y"].astype(np.int64)
    b_tgt = tgt_raw["bearing_ids"].astype(np.int64)
    np.savez(PACK_DIR / "test_stream_D1.npz", X=X_tgt, y=y_tgt, bearing_ids=b_tgt)


    metrics_rows = []
    max_logit_diff = -1.0
    ort_iid_acc, ort_noniid_acc = -1.0, -1.0

    with torch.no_grad():
        pt_out = base_model(dummy_x).numpy()
        hot_pt_out = hot_model(dummy_x, dummy_affine).numpy()
        max_logit_diff = float(np.max(np.abs(pt_out - hot_pt_out)))
    print(f"PyTorch 原模型 vs 侧路仿射模型最大输出误差: {max_logit_diff:.2e}")

    if ort is not None:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        hot_sess = ort.InferenceSession(str(hot_onnx_path), providers=providers)
        cold_sess = ort.InferenceSession(str(cold_onnx_path), providers=providers)

        ort_out = hot_sess.run(None, {"x": dummy_x.numpy(), "bn_affine": init_affine})[0]
        ort_diff = float(np.max(np.abs(pt_out - ort_out)))
        print(f"PyTorch 原模型 vs ONNX Runtime 热路径最大输出误差: {ort_diff:.2e}")


        rng_i = np.random.default_rng(SEED)
        order_iid = rng_i.permutation(len(y_tgt))
        preds_iid = run_ort_cbr_sac_v2(hot_sess, cold_sess, init_mean, init_var, init_affine, X_tgt[order_iid])
        ort_iid_acc = float(np.mean(preds_iid == y_tgt[order_iid]) * 100.0)

        rng_n = np.random.default_rng(SEED)
        ub = np.unique(b_tgt)
        rng_n.shuffle(ub)
        order_ni = np.concatenate([np.where(b_tgt == b)[0] for b in ub])
        preds_ni = run_ort_cbr_sac_v2(hot_sess, cold_sess, init_mean, init_var, init_affine, X_tgt[order_ni])
        ort_noniid_acc = float(np.mean(preds_ni == y_tgt[order_ni]) * 100.0)

        print(f"[ONNX双引擎验证 D0->D1] i.i.d. Acc = {ort_iid_acc:.2f}% (EXP-007 PyTorch=76.9%)")
        print(f"[ONNX双引擎验证 D0->D1] Non-i.i.d. Acc = {ort_noniid_acc:.2f}% (EXP-007 PyTorch=70.0%)")

        metrics_rows = [
            {"校验项": "热路径 ONNX 体积", "实测值": f"{hot_mb:.2f} MB", "参考基准": "EdgeResNet1D (0.51M)"},
            {"校验项": "冷路径 ONNX 体积", "实测值": f"{cold_mb:.2f} MB", "参考基准": "含 38.5 KB 源域类统计"},
            {"校验项": "单次侧路同步参数量", "实测值": "10.75 KB (2x1376 FP32)", "参考基准": "零引擎重编"},
            {"校验项": "PyTorch vs ORT 最大误差", "实测值": f"{ort_diff:.2e}", "参考基准": "< 1e-5 视为等价"},
            {"校验项": "D0->D1 i.i.d. 准确率", "实测值": f"{ort_iid_acc:.2f}%", "参考基准": "EXP-007 PyTorch: 76.9%"},
            {"校验项": "D0->D1 Non-i.i.d. 准确率", "实测值": f"{ort_noniid_acc:.2f}%", "参考基准": "EXP-007 PyTorch: 70.0%"},
        ]
    else:
        print("[提示] 未安装 onnxruntime，已跳过 ORT 校验（可执行 pip install onnxruntime 后重跑）。")
        metrics_rows = [
            {"校验项": "热路径 ONNX 体积", "实测值": f"{hot_mb:.2f} MB", "参考基准": "-"},
            {"校验项": "冷路径 ONNX 体积", "实测值": f"{cold_mb:.2f} MB", "参考基准": "-"},
            {"校验项": "PyTorch 侧路等价误差", "实测值": f"{max_logit_diff:.2e}", "参考基准": "< 1e-5"},
        ]

    elapsed = time.perf_counter() - t0
    print(f"\n打包完成！Orin 部署包已就绪: {PACK_DIR} (耗时 {elapsed:.1f}s)")

    log_experiment(
        stage="EdgeExport",
        title="CBR-SAC v2 混合精度双引擎 ONNX 导出与零 PyTorch 数值等价校验",
        key_result=(
            f"Hot={hot_mb:.2f}MB, Cold={cold_mb:.2f}MB, 侧路10.75KB | "
            f"D0->D1 ORT i.i.d.={ort_iid_acc:.2f}%, Non-i.i.d.={ort_noniid_acc:.2f}%"
        ),
        config={
            "source_ckpt": ckpt_path.name,
            "hot_engine": "edge_hot.onnx (dynamic batch, sideband bn_affine 2x1376 -> TRT FP16)",
            "cold_engine": "edge_cold_cal.onnx (fixed 192x1x2048 -> TRT FP32)",
            "deploy_pack": "orin_deploy_pack/",
        },
        metrics=metrics_rows,
        artifacts=[
            "orin_deploy_pack\\edge_hot.onnx",
            "orin_deploy_pack\\edge_cold_cal.onnx",
            "orin_deploy_pack\\init_bn_state.npz",
            "orin_deploy_pack\\test_stream_D1.npz",
        ],
        notes="已生成独立 Orin 部署包，可直接拷贝至 Jetson Orin Nano 8GB Super 编译 TensorRT 引擎并开展延迟/内存/多档功耗实测。",
        script_name="src/export_edge_onnx.py",
    )


if __name__ == "__main__":
    main()
