import ctypes
import json
import re
import subprocess
import threading
import time
from pathlib import Path
import numpy as np
import tensorrt as trt

PACK_DIR = Path(__file__).resolve().parent
SEED = 42
NUM_CLASSES = 3
BUF_PER_CLASS = 64


class CudaRT:
    H2D = 1
    D2H = 2

    def __init__(self):
        lib = None
        for cand in (
            "libcudart.so",
            "/usr/local/cuda/lib64/libcudart.so",
            "libcudart.so.12",
            "libcudart.so.11.0",
        ):
            try:
                lib = ctypes.CDLL(cand)
                break
            except OSError:
                continue
        if lib is None:
            raise RuntimeError("未找到 libcudart.so，请检查 CUDA/JetPack 环境。")
        self.lib = lib

        self.lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.lib.cudaMalloc.restype = ctypes.c_int
        self.lib.cudaFree.argtypes = [ctypes.c_void_p]
        self.lib.cudaFree.restype = ctypes.c_int
        self.lib.cudaMemcpyAsync.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p
        ]
        self.lib.cudaMemcpyAsync.restype = ctypes.c_int
        self.lib.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self.lib.cudaStreamCreate.restype = ctypes.c_int
        self.lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
        self.lib.cudaStreamSynchronize.restype = ctypes.c_int
        self.lib.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
        self.lib.cudaStreamDestroy.restype = ctypes.c_int

    def _check(self, err: int, name: str):
        if err != 0:
            raise RuntimeError(f"{name} 失败，CUDA 错误码: {err}")

    def malloc(self, nbytes: int) -> ctypes.c_void_p:
        ptr = ctypes.c_void_p()
        self._check(self.lib.cudaMalloc(ctypes.byref(ptr), nbytes), "cudaMalloc")
        return ptr

    def free(self, ptr: ctypes.c_void_p):
        if ptr and ptr.value:
            self.lib.cudaFree(ptr)

    def create_stream(self) -> ctypes.c_void_p:
        stream = ctypes.c_void_p()
        self._check(self.lib.cudaStreamCreate(ctypes.byref(stream)), "cudaStreamCreate")
        return stream

    def sync_stream(self, stream: ctypes.c_void_p):
        self._check(self.lib.cudaStreamSynchronize(stream), "cudaStreamSynchronize")

    def destroy_stream(self, stream: ctypes.c_void_p):
        if stream and stream.value:
            self.lib.cudaStreamDestroy(stream)

    def memcpy_h2d_async(self, dst_dev: ctypes.c_void_p, src_np: np.ndarray, stream: ctypes.c_void_p):
        self._check(
            self.lib.cudaMemcpyAsync(
                dst_dev, ctypes.c_void_p(src_np.ctypes.data), src_np.nbytes, self.H2D, stream
            ),
            "cudaMemcpyAsync(H2D)",
        )

    def memcpy_d2h_async(self, dst_np: np.ndarray, src_dev: ctypes.c_void_p, stream: ctypes.c_void_p):
        self._check(
            self.lib.cudaMemcpyAsync(
                ctypes.c_void_p(dst_np.ctypes.data), src_dev, dst_np.nbytes, self.D2H, stream
            ),
            "cudaMemcpyAsync(D2H)",
        )


class TRTRunner:
    def __init__(self, engine_path: Path, cudart: CudaRT, max_batch: int = 64):
        self.cudart = cudart
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        with open(engine_path, "rb") as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"反序列化引擎失败: {engine_path}")

        self.context = self.engine.create_execution_context()
        self.stream = cudart.create_stream()

        self.inputs = {}
        self.outputs = {}
        self.dev_ptrs = {}
        self.dtypes = {}

        if not hasattr(self.engine, "num_io_tensors"):
            raise RuntimeError("需要 TensorRT >= 8.5 (JetPack 5.1+ / 6.x)。")

        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            mode = self.engine.get_tensor_mode(name)
            dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(name)))
            shape = tuple(self.engine.get_tensor_shape(name))
            self.dtypes[name] = dtype


            max_shape = tuple(max_batch if d < 0 else d for d in shape)
            nbytes = int(np.prod(max_shape)) * dtype.itemsize
            ptr = cudart.malloc(nbytes)
            self.dev_ptrs[name] = ptr
            self.context.set_tensor_address(name, ptr.value)

            if mode == trt.TensorIOMode.INPUT:
                self.inputs[name] = shape
            else:
                self.outputs[name] = shape

    def infer(self, feed_dict: dict) -> dict:
        for name, arr in feed_dict.items():
            arr_c = np.ascontiguousarray(arr, dtype=self.dtypes[name])
            if -1 in self.inputs[name]:
                self.context.set_input_shape(name, arr_c.shape)
            self.cudart.memcpy_h2d_async(self.dev_ptrs[name], arr_c, self.stream)

        ok = self.context.execute_async_v3(self.stream.value)
        if not ok:
            raise RuntimeError("TensorRT execute_async_v3 执行失败。")

        results = {}
        for name in self.outputs:
            out_shape = tuple(self.context.get_tensor_shape(name))
            host_out = np.empty(out_shape, dtype=self.dtypes[name])
            self.cudart.memcpy_d2h_async(host_out, self.dev_ptrs[name], self.stream)
            results[name] = host_out

        self.cudart.sync_stream(self.stream)
        return results

    def close(self):
        for ptr in self.dev_ptrs.values():
            self.cudart.free(ptr)
        self.cudart.destroy_stream(self.stream)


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
                kb = int(line.split()[1])
                return kb / 1024.0
    except Exception:
        pass
    return -1.0


class TegrastatsMonitor:
    def __init__(self, interval_ms: int = 200):
        self.interval_ms = interval_ms
        self.proc = None
        self.thread = None
        self.samples_mw = []
        self.running = False

    def start(self):
        self.samples_mw = []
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

        pat = re.compile(r"(?:VDD_IN|POM_5V_IN)\s+(\d+)(?:mW)?")
        while self.running and self.proc and self.proc.stdout:
            line = self.proc.stdout.readline()
            if not line:
                break
            m = pat.search(line)
            if m:
                self.samples_mw.append(float(m.group(1)))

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
        if self.samples_mw:
            return float(np.mean(self.samples_mw) / 1000.0), float(np.max(self.samples_mw) / 1000.0)
        return None, None


def build_stream_indices(y: np.ndarray, bearing_ids: np.ndarray, protocol: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if protocol == "iid":
        return rng.permutation(len(y))
    ub = np.unique(bearing_ids)
    rng.shuffle(ub)
    return np.concatenate([np.where(bearing_ids == b)[0] for b in ub])


def run_trt_cbr_sac(
    hot_runner: TRTRunner,
    cold_runner: TRTRunner,
    init_mean: np.ndarray,
    init_var: np.ndarray,
    init_affine: np.ndarray,
    X_stream: np.ndarray,
    batch_size: int,
    prior_n: float = 16.0,
    cal_every_windows: int = 256,
    min_replace_prob: float = 0.05,
):
    rng = np.random.default_rng(SEED)
    cur_mean = init_mean.copy()
    cur_var = init_var.copy()
    cur_affine = init_affine.copy()

    buf_x = np.zeros((NUM_CLASSES, BUF_PER_CLASS, 1, 2048), dtype=np.float32)
    buf_count = [0] * NUM_CLASSES
    buf_seen = [0] * NUM_CLASSES

    n_total = len(X_stream)
    preds = np.empty(n_total, dtype=np.int64)

    hot_times_ms = []
    cold_times_ms = []
    step_times_ms = []

    processed = 0
    next_cal_marks = {64, 128}
    last_cal_at = 0

    t_wall_start = time.perf_counter()

    for start in range(0, n_total, batch_size):
        t_step0 = time.perf_counter()
        end = min(start + batch_size, n_total)
        bx = X_stream[start:end]

        t_h0 = time.perf_counter()
        logits = hot_runner.infer({"x": bx, "bn_affine": cur_affine})["logits"]
        t_h1 = time.perf_counter()
        hot_times_ms.append((t_h1 - t_h0) * 1000.0)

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

        processed = end
        trigger_warmup = any((start < mark <= end) for mark in next_cal_marks)
        trigger_periodic = (processed - last_cal_at) >= cal_every_windows

        if trigger_warmup or trigger_periodic:
            if trigger_periodic:
                last_cal_at = processed
            present = [c for c in range(NUM_CLASSES) if buf_count[c] >= 2]
            if present:
                t_c0 = time.perf_counter()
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

                out = cold_runner.infer({
                    "x_bal": x_bal.reshape(NUM_CLASSES * BUF_PER_CLASS, 1, 2048),
                    "lam": lam,
                    "beta": np.array([len(present) / float(NUM_CLASSES)], dtype=np.float32),
                    "cur_mean_in": cur_mean,
                    "cur_var_in": cur_var,
                })
                cur_mean = out["new_mean_out"]
                cur_var = out["new_var_out"]
                cur_affine = out["bn_affine_out"]
                t_c1 = time.perf_counter()
                cold_times_ms.append((t_c1 - t_c0) * 1000.0)

        step_times_ms.append((time.perf_counter() - t_step0) * 1000.0)

    total_ms = (time.perf_counter() - t_wall_start) * 1000.0
    return preds, {
        "total_ms": total_ms,
        "ms_per_window": total_ms / n_total,
        "throughput_wps": n_total / (total_ms / 1000.0),
        "hot_p50_ms": float(np.percentile(hot_times_ms, 50)),
        "hot_p95_ms": float(np.percentile(hot_times_ms, 95)),
        "cold_mean_ms": float(np.mean(cold_times_ms)) if cold_times_ms else 0.0,
        "cold_triggers": len(cold_times_ms),
        "step_p50_ms": float(np.percentile(step_times_ms, 50)),
        "step_p95_ms": float(np.percentile(step_times_ms, 95)),
        "step_p99_ms": float(np.percentile(step_times_ms, 99)),
    }


def main():
    power_mode = get_power_mode()
    print(f"=== Jetson Orin Nano Super 纯 TensorRT 实测 | 功耗模式: {power_mode} | TRT {trt.__version__} ===")

    hot_path = PACK_DIR / "edge_hot_fp16.engine"
    cold_path = PACK_DIR / "edge_cold_fp32.engine"
    if not hot_path.exists() or not cold_path.exists():
        raise FileNotFoundError("请先运行 trtexec 生成 edge_hot_fp16.engine 和 edge_cold_fp32.engine！")

    init_state = np.load(PACK_DIR / "init_bn_state.npz")
    init_mean = init_state["init_mean"]
    init_var = init_state["init_var"]
    init_affine = init_state["init_affine"]

    stream_data = np.load(PACK_DIR / "test_stream_D1.npz")
    X_all = stream_data["X"]
    y_all = stream_data["y"]
    b_all = stream_data["bearing_ids"]

    cudart = CudaRT()
    hot_runner = TRTRunner(hot_path, cudart, max_batch=64)
    cold_runner = TRTRunner(cold_path, cudart, max_batch=192)


    dummy_x = np.zeros((8, 1, 2048), dtype=np.float32)
    for _ in range(20):
        hot_runner.infer({"x": dummy_x, "bn_affine": init_affine})
    cold_runner.infer({
        "x_bal": np.zeros((192, 1, 2048), dtype=np.float32),
        "lam": np.ones((3, 1), dtype=np.float32),
        "beta": np.array([1.0], dtype=np.float32),
        "cur_mean_in": init_mean,
        "cur_var_in": init_var,
    })


    cases = [
        ("iid", 64),
        ("non_iid", 64),
        ("non_iid", 8),
        ("non_iid", 1),
    ]

    results = []
    for proto, bs in cases:
        order = build_stream_indices(y_all, b_all, protocol=proto, seed=SEED)
        X_s = X_all[order]
        y_s = y_all[order]

        mon = TegrastatsMonitor(interval_ms=100)
        mon.start()

        repeats = 5 if bs == 64 else (2 if bs == 8 else 1)
        last_preds, last_stat = None, None
        for _ in range(repeats):
            last_preds, last_stat = run_trt_cbr_sac(
                hot_runner, cold_runner, init_mean, init_var, init_affine, X_s, batch_size=bs
            )
        avg_w, peak_w = mon.stop()

        acc = float(np.mean(last_preds == y_s) * 100.0)
        peak_rss = get_process_peak_rss_mb()
        mj_per_win = (avg_w * last_stat["ms_per_window"]) if avg_w is not None else -1.0
        deadline_ms = bs * 32.0

        row = {
            "power_mode": power_mode,
            "protocol": proto,
            "batch_size": bs,
            "acc_pct": round(acc, 2),
            "ms_per_window": round(last_stat["ms_per_window"], 4),
            "throughput_wps": round(last_stat["throughput_wps"], 1),
            "step_p50_ms": round(last_stat["step_p50_ms"], 3),
            "step_p95_ms": round(last_stat["step_p95_ms"], 3),
            "step_p99_ms": round(last_stat["step_p99_ms"], 3),
            "cold_mean_ms": round(last_stat["cold_mean_ms"], 3),
            "deadline_ms": deadline_ms,
            "avg_power_w": round(avg_w, 2) if avg_w is not None else None,
            "mj_per_window": round(mj_per_win, 3) if avg_w is not None else None,
            "peak_rss_mb": round(peak_rss, 1),
        }
        results.append(row)

        pwr_str = f"{avg_w:.2f}W ({mj_per_win:.3f} mJ/win)" if avg_w is not None else "N/A"
        print(
            f"[{proto:7s} | BS={bs:2d}] Acc={acc:5.2f}% | "
            f"摊销={last_stat['ms_per_window']:.3f} ms/win ({last_stat['throughput_wps']:.0f} win/s) | "
            f"Step P50/P95/P99={last_stat['step_p50_ms']:.2f}/{last_stat['step_p95_ms']:.2f}/{last_stat['step_p99_ms']:.2f} ms "
            f"(截止期 {deadline_ms:.0f} ms) | Cold={last_stat['cold_mean_ms']:.2f} ms | "
            f"功耗={pwr_str} | 峰值RSS={peak_rss:.1f} MB"
        )

    out_file = PACK_DIR / f"orin_trt_bench_{power_mode.replace(' ', '_')}.json"
    out_file.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n实测结果已保存至: {out_file}")

    hot_runner.close()
    cold_runner.close()


if __name__ == "__main__":
    main()
