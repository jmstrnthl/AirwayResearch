"""Force plots in Newtons for both sensors: full recording, or single trials.

With no trial numbers: the full recording, with each trial's peaks labeled.
With trial numbers: one detailed figure per trial, every distinct peak labeled
with its force and time.

Filled dots are the peaks counted in the bar chart. For dynamic introducer
trials, open gray dots are the highest force during introducer withdrawal
(after the first anterior trachea peak), which the bar chart leaves out.

Usage:
    python plot_trials_newtons.py path/to/file.csv
    python plot_trials_newtons.py path/to/file.csv 1 2
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator
from scipy.signal import find_peaks

from plot_two_channel_peaks import (CHANNELS, FIRST_PEAK_CHANNEL, GROUPS,
                                    find_trials, first_peak_end, load_data)

DETAIL_PROMINENCE_N = 0.4   # label single-trial peaks standing out this much (N)
GRAY = "#6b6a66"


def trial_info(force, trials):
    """Return [(condition label, cutoff index)]; cutoff = trial end if none."""
    rules = [(label, rule) for label, n, rule in GROUPS for _ in range(n)]
    if len(rules) != len(trials):
        print("WARNING: GROUPS doesn't match this file; no conditions/cutoffs.")
        return [("", e) for _, e in trials]
    return [(label, s + first_peak_end(force[s:e, FIRST_PEAK_CHANNEL])
             if rule == "first" else e)
            for (s, e), (label, rule) in zip(trials, rules)]


def withdrawal_peak(y, cut, e):
    """Index of the highest force after the cutoff, or None if there is no
    separate peak (the force only keeps falling from the first one)."""
    if cut >= e:
        return None
    i = cut + int(y[cut:e].argmax())
    return i if i > cut else None


def plot_full(csv_path, t, force, trials, info):
    fig, axes = plt.subplots(len(CHANNELS), 1, figsize=(20, 11), sharex=True,
                             sharey=True)
    top = force.max()
    for c, (ax, (_, name, color)) in enumerate(zip(axes, CHANNELS)):
        y = force[:, c]
        ax.plot(t, y, color=color, linewidth=1.2)
        peaks = [s + int(y[s:cut].argmax())
                 for (s, _), (_, cut) in zip(trials, info)]
        for k, ((s, e), (_, cut), i) in enumerate(zip(trials, info, peaks)):
            ax.axvspan(t[s], t[e - 1], color="#888888", alpha=0.12, linewidth=0)
            # Lean labels apart when neighboring peaks are close together.
            ha, dx = "center", 0
            if k + 1 < len(peaks) and t[peaks[k + 1]] - t[i] < 12:
                ha, dx = "right", 6
            elif k and t[i] - t[peaks[k - 1]] < 10:
                ha, dx = "left", -6
            ax.plot(t[i], y[i], "o", color=color, markersize=7, zorder=4)
            ax.annotate(f"T{k + 1}\n{y[i]:.2f} N", (t[i], y[i]), xytext=(dx, 7),
                        textcoords="offset points", ha=ha, va="bottom",
                        fontsize=10, fontweight="bold", linespacing=1.05,
                        zorder=5)
            j = withdrawal_peak(y, cut, e)
            if j is not None:
                ax.plot(t[j], y[j], "o", markersize=7, markerfacecolor="white",
                        markeredgecolor=GRAY, markeredgewidth=1.5, zorder=4)
                ax.annotate(f"{y[j]:.2f} N", (t[j], y[j]), xytext=(0, 7),
                            textcoords="offset points", ha="center",
                            va="bottom", fontsize=9.5, color=GRAY, zorder=5)
        first = 0
        for label, n, _ in GROUPS if info[0][0] else []:
            x0, x1 = t[trials[first][0]], t[trials[first + n - 1][1] - 1]
            ax.plot([x0, x0, x1, x1], top * np.array([1.19, 1.21, 1.21, 1.19]),
                    color="#52514e", linewidth=1.5)
            ax.text((x0 + x1) / 2, top * 1.225, label.replace(" + ", "\n+ "),
                    ha="center", va="bottom", fontsize=10.5, linespacing=1.1)
            first += n
        ax.set_ylim(-0.2, top * 1.38)
        ax.yaxis.set_major_locator(MultipleLocator(1))
        ax.set_title(f"{name} Force", fontsize=14)
        ax.set_ylabel("Force (N)", fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xlabel("Time (s)", fontsize=12)
    if any(cut < e for (_, e), (_, cut) in zip(trials, info)):
        fig.text(0.99, 0.005, "Filled dots: peaks used in the bar chart. Open "
                 "gray dots: highest force during introducer withdrawal (not "
                 "used).", ha="right", va="bottom", fontsize=10, color=GRAY)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    return fig, csv_path.with_name(csv_path.stem + "_newtons.png")


def plot_trial(csv_path, t, force, trials, info, n):
    (s, e), (label, cut) = trials[n - 1], info[n - 1]
    fig, axes = plt.subplots(len(CHANNELS), 1, figsize=(14, 10), sharex=True)
    lo, hi = max(s - 4, 0), min(e + 4, len(t))
    x = t[lo:hi] - t[s]
    print(f"T{n} {label}")
    for c, (ax, (_, name, color)) in enumerate(zip(axes, CHANNELS)):
        y = force[lo:hi, c]
        ax.plot(x, y, ".-", color=color, linewidth=1.6, markersize=6)
        used = s - lo + int(force[s:cut, c].argmax())
        found, _ = find_peaks(y, prominence=DETAIL_PROMINENCE_N)
        for i in sorted(set(found.tolist()) | {used}):
            ax.plot(x[i], y[i], "o", color=color, markersize=9, zorder=4,
                    markerfacecolor=color if i == used else "white",
                    markeredgewidth=1.8)
            ax.annotate(f"{y[i]:.2f} N\n{x[i]:.1f} s", (x[i], y[i]),
                        xytext=(0, 8), textcoords="offset points", ha="center",
                        va="bottom", fontsize=9.5, linespacing=1.05,
                        fontweight="bold" if i == used else "normal", zorder=5)
            print(f"  {name:<17}{y[i]:>6.2f} N at {x[i]:>5.1f} s"
                  f"{'  <- used in bar chart' if i == used else ''}")
        if cut < e:
            ax.axvline(t[cut] - t[s], color=GRAY, linestyle="--", linewidth=1.3)
        ax.set_ylim(-0.03 * y.max(), y.max() * 1.18)
        ax.set_title(f"{name} Force", fontsize=13)
        ax.set_ylabel("Force (N)", fontsize=11)
        ax.xaxis.set_major_locator(MultipleLocator(1 if x[-1] < 20 else 2))
        ax.tick_params(labelbottom=True)
        ax.grid(True, alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xlabel(f"Time from start of trial (s); trial starts at "
                        f"{t[s]:.1f} s in the recording", fontsize=11)
    note = "filled dot = peak used in the bar chart"
    if cut < e:
        note += "; dashed line = withdrawal cutoff"
    fig.suptitle(f"T{n}: {label}\n({note})", fontsize=14)
    fig.tight_layout()
    return fig, csv_path.with_name(f"{csv_path.stem}_T{n}_newtons.png")


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    csv_path = Path(sys.argv[1])
    numbers = [int(a) for a in sys.argv[2:]]
    t, force = load_data(csv_path)
    trials = find_trials(t, force)
    if not trials:
        sys.exit(f"No trials found in {csv_path.name}")
    if not all(1 <= n <= len(trials) for n in numbers):
        sys.exit(f"Trial numbers must be 1 to {len(trials)}")
    info = trial_info(force, trials)

    if numbers:
        plots = [plot_trial(csv_path, t, force, trials, info, n)
                 for n in numbers]
    else:
        plots = [plot_full(csv_path, t, force, trials, info)]
    for fig, out_png in plots:
        fig.savefig(out_png, dpi=150)
        print(f"Saved plot to {out_png}")
    plt.show()


if __name__ == "__main__":
    main()
