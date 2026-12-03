"""Static plots and evidence-linked descriptive failure summaries for a study."""

import json
from collections import Counter

import numpy as np

from .control import SIDES
from .experiment import summarize_cells, write_json_atomic
from .measurement import MEASUREMENT_VERSION


def write_grid_report(result_path):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    result = json.loads(result_path.read_text(encoding="utf-8"))
    if result.get("measurement_version") != MEASUREMENT_VERSION:
        raise ValueError("This report requires the frozen v2 scoring schema")
    episodes = result["episodes"]
    folder = result_path.with_suffix("")
    folder.mkdir(exist_ok=True)
    cells = summarize_cells(episodes)
    write_json_atomic(folder / "cell-summary.json", cells)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad("#dddddd")
    for a, side in enumerate(SIDES):
        for column, (metric, title) in enumerate(
            [
                ("grasp_successes", "grasp held >= 0.5 s"),
                ("placement_successes", "full pick and place"),
            ]
        ):
            ax = axes[a, column]
            values = np.full((2, 2), np.nan)
            selected = [item for item in cells.values() if item["active_arm"] == side]
            for item in selected:
                if item["n"]:
                    values[item["row"], item["column"]] = item[metric] / item["n"] * 100
            graphic = ax.imshow(values, origin="lower", extent=(20, 32, -18, -2), vmin=0, vmax=100, cmap=cmap)
            for item in selected:
                x = np.mean(item["bounds"]["x"]) * 100
                y = np.mean(item["bounds"]["y"]) * 100
                label = "no samples" if not item["n"] else f"{item[metric]}/{item['n']}\n{item[metric] / item['n']:.0%}"
                ax.text(x, y, label, ha="center", va="center", fontsize=12, color="black")
            ax.set_xticks([20, 26, 32])
            ax.set_yticks([-18, -10, -2])
            ax.grid(color="white", linewidth=1.5)
            ax.set_xlabel("Ball initial X in arm base frame (cm)")
            ax.set_ylabel("Ball initial Y in arm base frame (cm)")
            ax.set_title(f"{side.upper()}: {title}")
            fig.colorbar(graphic, ax=ax, label="Observed success (%)", shrink=0.8)
    fig.suptitle(
        ("SYNTHETIC VALIDATION | " if result.get("synthetic_data") else "")
        + f"PiPER 2x2 study: {len(episodes)}/{result['planned_trials']} trials saved\n"
        "Different sampled positions; fixed partner-ball start; both arms active",
        fontsize=13,
    )
    fig.savefig(folder / "success-maps.png", dpi=160)
    plt.close(fig)

    lines = [
        "PiPER 双臂 2×2 位置测试与失败分析",
        f"评分版本：{MEASUREMENT_VERSION}",
        f"完成场景轮次：{len(episodes)}/{result['planned_trials']}；完整计划完成：{result.get('complete', False)}",
        "主指标为夹持抬升连续保持至少 0.5 秒；完整抓放另行统计。",
        "每个位置仅改变被测一侧的球，另一侧球固定参考位置，另一臂仍正常工作。",
        "盒子固定初始位置但保持动态刚体；采样概率仅对应本仿真及区域内均匀摆放。",
        "失败标签描述观察现象，不代表已证实根因。单格样本数较小，满分不代表永远成功。",
        "",
    ]
    for side in SIDES:
        arm = SIDES.index(side)
        rows = [row for row in episodes if row["case"]["active_arm"] == side]
        labels = Counter(row["diagnostics"][side]["outcome"] for row in rows)
        grasp_labels = Counter(row["grasp_outcome"][arm] for row in rows)
        lines += [
            f"{side}：被测轮次 {len(rows)}，稳定抓起 {sum(row['grasp_success'][arm] for row in rows)}，"
            f"完整抓放 {sum(row[side + '_success'] for row in rows)}。",
            f"抓起结果：{dict(grasp_labels)}",
            f"完整流程结果：{dict(labels)}",
            f"实际 TCP 间距低于 14cm：{sum(row['minimum_tcp_separation_m'] < 0.14 for row in rows)} 轮。",
            f"采样两臂接触力大于 0.01N：{sum(row['peak_interarm_contact_force_n'] > 0.01 for row in rows)} 轮。",
            f"盒子位移超过 5mm：{sum(row['max_box_displacement_m'] > 0.005 for row in rows)} 轮。",
        ]
        seen = set()
        for row in rows:
            label = row["diagnostics"][side]["outcome"]
            if label not in seen and label != "success":
                case = row["case"]
                lines.append(
                    f"代表案例 {label}：{case.get('trial_id', case['case_id'])}；截图目录 "
                    f"scene_{row['scene']:02d}_{case.get('trial_id', case['case_id'])}；"
                    f"阶段历史和轨迹见 JSON 中对应 episodes 项。"
                )
                seen.add(label)
        lines.append("")
    (folder / "failure-analysis.txt").write_text("\n".join(lines), encoding="utf-8")
