import sys
import time
from pathlib import Path
import numpy as np
import scipy.io as sio


sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_logger import log_experiment

try:
    from tqdm import tqdm
except ImportError:
    tqdm = lambda x, **kwargs: x


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "PU_raw"
OUT_DIR = ROOT / "data" / "PU_processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)


DOMAINS = [
    "N15_M07_F10",
    "N09_M07_F10",
    "N15_M01_F10",
    "N15_M07_F04",
]


BEARING_GROUPS = [
    (0, "Healthy",    ["K001", "K002", "K003", "K004", "K005"]),
    (1, "Outer_Race", ["KA04", "KA15", "KA16", "KA22", "KA30"]),
    (2, "Inner_Race", ["KI04", "KI14", "KI16", "KI18", "KI21"]),
]


WINDOW_LEN = 2048
STRIDE = 2048
MAX_WINDOWS_PER_FILE = 60


def load_vibration_channel(mat_path: Path) -> np.ndarray:

    mat = sio.loadmat(str(mat_path))
    data_keys = [k for k in mat.keys() if not k.startswith("__")]
    if not data_keys:
        raise ValueError(f"未找到有效数据键: {mat_path}")
    Y = mat[data_keys[0]][0, 0]["Y"][0]

    for ch in Y:
        ch_name = str(ch["Name"][0]).strip()
        if ch_name == "vibration_1":
            return ch["Data"].reshape(-1).astype(np.float32)

    raise ValueError(f"文件中未找到 vibration_1 通道: {mat_path}")


def slice_signal(sig: np.ndarray, win_len: int, stride: int, max_wins: int) -> np.ndarray:

    n_total = (len(sig) - win_len) // stride + 1
    n_take = min(n_total, max_wins)
    if n_take <= 0:
        raise ValueError(f"信号长度不足: {len(sig)} < {win_len}")
    windows = np.stack(
        [sig[i * stride : i * stride + win_len] for i in range(n_take)],
        axis=0,
    )
    return windows


def main():
    t0 = time.perf_counter()


    bearing_list = []
    for label, _, names in BEARING_GROUPS:
        for name in names:
            bearing_list.append((name, label, len(bearing_list)))

    bearing_names = np.array([b[0] for b in bearing_list])

    domain_metrics = []
    saved_artifacts = []
    total_samples = 0

    for domain in DOMAINS:
        print(f"\n=== 正在处理工况域: {domain} ===")
        X_list, y_list, b_id_list, f_id_list = [], [], [], []
        warn_count = 0

        for b_name, label, b_id in tqdm(bearing_list, desc=domain):
            b_dir = RAW_DIR / b_name
            mat_files = list(b_dir.rglob(f"{domain}_{b_name}_*.mat"))
            if len(mat_files) != 20:
                print(f"  [警告] {domain} - {b_name} 预期 20 个文件，实际找到 {len(mat_files)} 个")
                warn_count += 1


            mat_files.sort(key=lambda p: int(p.stem.split("_")[-1]))

            for mat_path in mat_files:
                file_idx = int(mat_path.stem.split("_")[-1])
                sig = load_vibration_channel(mat_path)
                wins = slice_signal(sig, WINDOW_LEN, STRIDE, MAX_WINDOWS_PER_FILE)

                n = len(wins)
                X_list.append(wins)
                y_list.append(np.full(n, label, dtype=np.int64))
                b_id_list.append(np.full(n, b_id, dtype=np.int64))
                f_id_list.append(np.full(n, file_idx, dtype=np.int64))

        X = np.concatenate(X_list, axis=0)
        y = np.concatenate(y_list, axis=0)
        bearing_ids = np.concatenate(b_id_list, axis=0)
        file_ids = np.concatenate(f_id_list, axis=0)

        save_path = OUT_DIR / f"{domain}.npz"
        np.savez(
            save_path,
            X=X,
            y=y,
            bearing_ids=bearing_ids,
            file_ids=file_ids,
            bearing_names=bearing_names,
        )

        size_mb = save_path.stat().st_size / (1024 * 1024)
        class_counts = np.bincount(y).tolist()
        total_samples += len(y)

        print(
            f"已保存 {save_path.name} | X={X.shape}, 类别分布={class_counts}, "
            f"大小={size_mb:.1f} MB"
        )

        domain_metrics.append({
            "工况域": domain,
            "样本形状": str(X.shape),
            "类别分布 [健康,外圈,内圈]": str(class_counts),
            "文件大小 (MB)": f"{size_mb:.1f}",
            "文件缺失警告": warn_count,
        })
        saved_artifacts.append(str(save_path.relative_to(ROOT)))

    elapsed = time.perf_counter() - t0
    print(f"\n全部 4 个工况域预处理完成！耗时 {elapsed:.1f} s")


    log_experiment(
        stage="DataPrep",
        title="Paderborn (PU) 15轴承 4工况无重叠振动切片",
        key_result=f"4域共 {total_samples} 样本 (每域 {total_samples // len(DOMAINS)}), 耗时 {elapsed:.1f}s",
        config={
            "dataset": "Paderborn Real Damage (15 bearings, 3 classes)",
            "channel": "vibration_1 (64 kHz)",
            "window_len": WINDOW_LEN,
            "stride": STRIDE,
            "max_windows_per_file": MAX_WINDOWS_PER_FILE,
            "domains": ", ".join(DOMAINS),
        },
        metrics=domain_metrics,
        artifacts=saved_artifacts,
        notes="零重叠顺序切片并保留 bearing_ids 与 file_ids (1~20)，确保后续划分无滑窗泄漏。",
        script_name="src/prepare_pu_dataset.py",
    )


if __name__ == "__main__":
    main()
