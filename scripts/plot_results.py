#!/usr/bin/env python3
"""Static scientific plots from recorded measurements (matplotlib/Agg)."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    before = json.loads(a.before.read_text())["samples"]
    after = json.loads(a.after.read_text())["samples"]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.6), constrained_layout=True)
    for ax, dimension, label in zip(axes, [0, 2], ["Forward velocity (m/s)", "Yaw rate (rad/s)"]):
        t = np.array([x["time_s"] for x in after])
        cmd = np.array([x["command"][dimension] for x in after])
        ax.plot(t, cmd, "--", color="#14283e", lw=1.5, label="Command")
        for samples, color, name in [(before, "#9aa7b3", "Before"), (after, "#007f80", "After")]:
            tt = np.array([x["time_s"] for x in samples])
            value = np.array([x["velocity"][dimension] for x in samples])
            window = 10  # 0.2 seconds at the fixed 50 Hz evaluation rate
            smooth = np.convolve(
                np.pad(value, (window // 2, window // 2 - 1), mode="edge"),
                np.ones(window) / window,
                mode="valid",
            )
            ax.plot(tt, smooth, color=color, lw=1.2, label=name)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
        ax.set_xlim(0, 30)
    axes[0].legend(frameon=False, ncol=3, fontsize=8)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
