import platform
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

SUMMARY_MARKER = "<!-- SUMMARY_END -->"

LOG_HEADER = f"""# EdgeTTA 工业故障诊断实验流水记录

> 本文件由 `src/exp_logger.py` 自动维护。每次实验结束后自动更新顶部索引表，并在文末追加详细配置与指标。

## 实验总览索引

| 编号 | 时间 | 阶段 | 实验标题 | 硬件环境 | 核心结果摘要 |
| :--- | :--- | :--- | :--- | :--- | :--- |
{SUMMARY_MARKER}

---

## 详细实验归档
"""


def _detect_hardware() -> str:

    os_name = platform.system()
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            return f"{gpu_name} ({os_name})"
    except Exception:
        pass
    return f"CPU / {platform.machine()} ({os_name})"


def _escape_md(val: Any) -> str:

    return str(val).replace("|", "\\|").replace("\n", " ")


def _format_table(metrics: Union[Dict[str, Any], List[Dict[str, Any]]]) -> str:

    if isinstance(metrics, dict):
        lines = ["| 指标项 | 数值 |", "| :--- | :--- |"]
        for k, v in metrics.items():
            lines.append(f"| {_escape_md(k)} | {_escape_md(v)} |")
        return "\n".join(lines)

    if isinstance(metrics, list) and len(metrics) > 0:
        headers = list(metrics[0].keys())
        lines = [
            "| " + " | ".join(_escape_md(h) for h in headers) + " |",
            "| " + " | ".join(":---" for _ in headers) + " |",
        ]
        for row in metrics:
            lines.append(
                "| " + " | ".join(_escape_md(row.get(h, "-")) for h in headers) + " |"
            )
        return "\n".join(lines)

    return "_无指标数据_"


def log_experiment(
    stage: str,
    title: str,
    key_result: str,
    config: Optional[Dict[str, Any]] = None,
    metrics: Optional[Union[Dict[str, Any], List[Dict[str, Any]]]] = None,
    artifacts: Optional[List[str]] = None,
    notes: str = "",
    script_name: str = "",
    log_path: Optional[Union[str, Path]] = None,
) -> str:

    if log_path is None:

        project_root = Path(__file__).resolve().parent.parent
        log_file = project_root / "results" / "EXPERIMENT_LOG.md"
    else:
        log_file = Path(log_path)

    log_file.parent.mkdir(parents=True, exist_ok=True)


    if not log_file.exists():
        content = LOG_HEADER
    else:
        content = log_file.read_text(encoding="utf-8")


    existing_ids = [int(x) for x in re.findall(r"### \[EXP-(\d+)\]", content)]
    next_num = max(existing_ids) + 1 if existing_ids else 1
    exp_id = f"EXP-{next_num:03d}"

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    hardware = _detect_hardware()


    summary_row = (
        f"| **{exp_id}** | {now_str} | `{_escape_md(stage)}` | "
        f"{_escape_md(title)} | {_escape_md(hardware)} | {_escape_md(key_result)} |"
    )
    if SUMMARY_MARKER in content:
        content = content.replace(
            SUMMARY_MARKER, f"{summary_row}\n{SUMMARY_MARKER}", 1
        )


    detail_lines = [
        f"\n### [{exp_id}] {title}",
        f"- **时间**：{now_str}",
        f"- **阶段**：`{stage}`",
        f"- **硬件**：{hardware}",
    ]
    if script_name:
        detail_lines.append(f"- **执行脚本**：`{script_name}`")

    if config:
        detail_lines.append("\n**实验配置**")
        for k, v in config.items():
            detail_lines.append(f"- `{k}`: `{v}`")

    if metrics:
        detail_lines.append("\n**实验结果**\n")
        detail_lines.append(_format_table(metrics))

    if artifacts:
        detail_lines.append("\n**生成文件 / 产物**")
        for item in artifacts:
            detail_lines.append(f"- `{item}`")

    if notes:
        detail_lines.append(f"\n**备注**\n> {notes}")

    detail_lines.append("\n---")

    content = content.rstrip() + "\n" + "\n".join(detail_lines) + "\n"
    log_file.write_text(content, encoding="utf-8")

    print(f"\n[ExpLogger] 已自动归档实验记录 {exp_id} -> {log_file}")
    return exp_id
