import urllib.request
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "CWRU_raw"
OUT_DIR.mkdir(parents=True, exist_ok=True)


FILE_IDS = [

    97, 98, 99, 100,

    105, 106, 107, 108,
    118, 119, 120, 121,
    130, 131, 132, 133,

    169, 170, 171, 172,
    185, 186, 187, 188,
    197, 198, 199, 200,

    209, 210, 211, 212,
    222, 223, 224, 225,
    234, 235, 236, 237,
]

BASE_URL = "https://engineering.case.edu/sites/default/files/{fid}.mat"

failed = []
for i, fid in enumerate(FILE_IDS, 1):
    dst = OUT_DIR / f"{fid}.mat"
    if dst.exists() and dst.stat().st_size > 10_000:
        print(f"[{i:2d}/40] 已存在，跳过: {dst.name}")
        continue
    url = BASE_URL.format(fid=fid)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            dst.write_bytes(resp.read())
        print(f"[{i:2d}/40] 下载完成: {dst.name} ({dst.stat().st_size / 1024:.0f} KB)")
    except Exception as e:
        print(f"[{i:2d}/40] 失败 {fid}.mat: {e}")
        failed.append(fid)

print(f"\n全部结束！成功 {40 - len(failed)}/40 个，失败列表: {failed}")
