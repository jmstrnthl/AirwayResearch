"""Plot anterior trachea (ch1) and arytenoid (ch2) force, with one peak per trial.

A trial is a stretch where EITHER channel is above the resting baseline, so
trials are numbered the same way in both panels even when one sensor barely
responds. Forces are normalized to the largest peak across both channels.

Also makes a bar chart of the mean peak per test condition (error bars = 1
sample SD), with a sample trial under each condition. Conditions are assigned
from GROUPS; if its trial counts don't add up to the number of trials found,
the condition labels and bar chart are skipped.

The peak is each sensor's highest point in the trial. For conditions marked
"withdrawal" in GROUPS, only the part of the trial before the dynamic introducer
starts to come back out counts, on both sensors, so placing the introducer and
sliding the ETT in over it both count. Those times were read from the test video
and are listed per file in WITHDRAWAL_START. The part left out is drawn faded.

The bar chart also marks the peak forces predicted by the shooting solver in
Shooting_Solver (see MODEL), as a range across its pinned and fixed
support types. The
model is a plain PVC tube with no stylet or introducer, so it is only drawn for
the conditions listed in MODEL["conditions"].

Usage:
    python plot_two_channel_peaks.py path/to/file.csv
"""

import importlib.util
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba

# --- Tunable settings -------------------------------------------------------
CHANNELS = [  # (CSV column, name, line color)
    ("ch1-Newtons", "Anterior Trachea", "#2a78d6"),
    ("ch2-Newtons", "Arytenoids", "#1baf7a"),
]
GROUPS = [  # (test condition, number of trials, peak rule), in run order
    ("Rigid Stylet + Standard ETT", 3, "highest"),
    ("Rigid Stylet + Reinforced ETT", 3, "highest"),
    ("Dynamic Introducer + Standard ETT", 3, "withdrawal"),
    ("Dynamic Introducer + Reinforced ETT", 5, "withdrawal"),
]
# {CSV name without .csv: {trial number: seconds of the last counted reading}}
# Each is the last reading visible on the laptop in the video before the
# introducer starts to move back out. Good to about one reading (0.25 s).
WITHDRAWAL_START = {
    "LarynxData_29122026_1459": {   # video: IMG_0326.MOV
        7: 127.4, 8: 164.7, 9: 199.2, 10: 253.8,
        11: 296.1, 12: 329.8, 13: 363.8, 14: 422.0,
    },
}
ONSET_THRESHOLD_N = 0.05   # force above this (N) on either channel = in a trial
MERGE_GAP_S = 3.0          # quiet gaps shorter than this stay in the same trial
MIN_TRIAL_PEAK_N = 0.1     # ignore trials that never exceed this on any channel

# Shooting-solver prediction. Geometry is the solver's "From 2D Model" set-up
# (mm, arytenoid at the origin); change the tube size to match the test.
MODEL = dict(
    solver=(Path(__file__).resolve().parents[2] / "Shooting_Solver"
            / "261028_ett_shooting_solver_v3_springb.py"),
    E_MPa=14.5, od_mm=8.9, id_mm=6.5,
    A=(40.8, -0.5), B=(0.0, 0.0),
    C=[(-33.6, -5.3), (-38.7, -8.0), (-49.3, -13.1), (-58.9, -17.8),
       (-68.92, -22.7)],
    wall_angles=[29.5 - 180, 26.3 - 180, 25.9 - 180, 26.2 - 180, 25.7 - 180],
    mu=0.3,              # friction, lubricated tube (estimate, not measured)
    kappa0=-1 / 140,
    # "cantilever" is left out: it clamps the tube at the arytenoids, so there is
    # no glottis support and the arytenoid force comes out too low.
    supports=("pinned", "fixed"),
    outputs=("C_wall_normal", "B_normal"),   # solver output for each CHANNEL
    conditions=("Rigid Stylet + Standard ETT",),
)
MODEL_COLOR = "#7a1fa2"
# ---------------------------------------------------------------------------


def model_ranges():
    """Predicted (low, high) peak force in N for each channel.

    For each support type, takes the highest force as the tip moves along the
    contact points; the range is across support types.
    """
    spec = importlib.util.spec_from_file_location("ett_solver", MODEL["solver"])
    solver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(solver)
    EI = solver.tube_EI(MODEL["E_MPa"], MODEL["od_mm"], MODEL["id_mm"])
    peaks = []
    print(f"\nModel: {MODEL['id_mm']} mm ID, {MODEL['od_mm']} mm OD, "
          f"EI = {EI:.0f} N*mm^2, mu = {MODEL['mu']}")
    for mode in MODEL["supports"]:
        path = solver.sweep_path(MODEL["A"], MODEL["B"], MODEL["C"], mode, EI,
                                 wall_angles=MODEL["wall_angles"], n_steps=6,
                                 mu=MODEL["mu"], kappa0=MODEL["kappa0"],
                                 phi_clamp=None, n_ramp=5)
        if not all(r["C_contact_ok"] for r in path):
            print(f"  WARNING: {mode} has points where wall contact is lost")
        peaks.append([max(float(r[k]) for r in path) for k in MODEL["outputs"]])
        print(f"  {mode:<11}" + "".join(
            f"{name} {v:.2f} N (at tip step {[float(r[k]) for r in path].index(v)}"
            f" of {len(path) - 1})  "
            for (_, name, _), k, v in zip(CHANNELS, MODEL["outputs"], peaks[-1])))
    peaks = np.array(peaks)
    return list(zip(peaks.min(axis=0), peaks.max(axis=0)))


def load_data(csv_path):
    # Line 1 is a title; line 2 is the header; rows end with trailing ';'.
    df = pd.read_csv(csv_path, sep=";", skiprows=1, skipinitialspace=True,
                     index_col=False)
    df.columns = df.columns.str.strip()
    force = df[[col for col, _, _ in CHANNELS]].to_numpy(float)
    return df["seconds"].to_numpy(float), force


def find_trials(t, force):
    """Return (start, end) index pairs (end exclusive), one per trial."""
    strongest = force.max(axis=1)
    edges = np.diff((strongest > ONSET_THRESHOLD_N).astype(int),
                    prepend=0, append=0)
    trials = []
    for s, e in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if trials and t[s] - t[trials[-1][1] - 1] < MERGE_GAP_S:
            trials[-1][1] = e
        else:
            trials.append([s, e])
    return [(s, e) for s, e in trials
            if strongest[s:e].max() >= MIN_TRIAL_PEAK_N]


def assign_groups(stem, t, trials):
    """Return (groups, cutoffs) for the trials of the file named stem.

    groups = [(label, [trial indices])]; cutoffs[k] = sample index where trial k
    stops counting. groups is empty if GROUPS or WITHDRAWAL_START doesn't fit.
    """
    ends = [e for _, e in trials]
    n_expected = sum(n for _, n, _ in GROUPS)
    if n_expected != len(trials):
        print(f"WARNING: GROUPS covers {n_expected} trials but {len(trials)} "
              "were found; skipping conditions, cutoffs and bar chart.")
        return [], ends
    groups, cutoffs, first = [], list(ends), 0
    times = WITHDRAWAL_START.get(stem, {})
    for label, n, rule in GROUPS:
        members = list(range(first, first + n))
        groups.append((label, members))
        first += n
        if rule != "withdrawal":
            continue
        for k in members:
            s, e = trials[k]
            # +0.1: times are rounded, and readings are 0.25 s apart
            cut = int(np.searchsorted(t, times.get(k + 1, -1) + 0.1))
            if not s < cut <= e:
                print(f"WARNING: no valid WITHDRAWAL_START for T{k + 1} of "
                      f"{stem}; skipping conditions, cutoffs and bar chart.")
                return [], ends
            cutoffs[k] = cut
    return groups, cutoffs


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    csv_path = Path(sys.argv[1])
    t, force = load_data(csv_path)
    trials = find_trials(t, force)
    if not trials:
        sys.exit(f"No trials found in {csv_path.name}")

    max_n = force.max()

    groups, cutoffs = assign_groups(csv_path.stem, t, trials)

    # peaks[k, c] = sample index of channel c's maximum before trial k's cutoff
    peaks = np.array([s + force[s:cut].argmax(axis=0)
                      for (s, _), cut in zip(trials, cutoffs)])
    excluded = np.zeros(len(t), dtype=bool)
    for (_, e), cut in zip(trials, cutoffs):
        excluded[cut:e] = True

    print(f"{csv_path.name}: {len(trials)} trials, largest peak {max_n:.3f} N")
    print("trial  start (s)  counted to (s)" + "".join(f"  {name + ' (N)':>20}"
                                       for _, name, _ in CHANNELS))
    for k, (s, _) in enumerate(trials):
        print(f"{'T' + str(k + 1):>5}  {t[s]:>9.1f}  {t[cutoffs[k] - 1]:>14.1f}"
              + "".join(f"  {force[peaks[k, c], c]:>20.3f}"
                        for c in range(len(CHANNELS))))

    plot_traces(csv_path, t, force / max_n, trials, peaks, groups, max_n,
                excluded)
    if groups:
        plot_bars(csv_path, t, force / max_n, trials, peaks, groups, max_n,
                  excluded)
    plt.show()


def plot_force(ax, t, y, excluded, color, linewidth):
    """Draw a force line, faded where it is excluded from the peaks."""
    ax.plot(t, y, color=color, linewidth=linewidth, alpha=0.3)
    ax.plot(t, np.where(excluded, np.nan, y), color=color, linewidth=linewidth)


def plot_traces(csv_path, t, force_norm, trials, peaks, groups, max_n,
                excluded):
    """Force vs time, one panel per sensor, with trials and conditions."""
    fig, axes = plt.subplots(len(CHANNELS), 1, figsize=(16, 9),
                             sharex=True, sharey=True)
    for c, (ax, (_, name, color)) in enumerate(zip(axes, CHANNELS)):
        y = force_norm[:, c]
        for s, e in trials:
            ax.axvspan(t[s], t[e - 1], color="#888888", alpha=0.12, linewidth=0)
        plot_force(ax, t, y, excluded, color, 1.2)
        pk = peaks[:, c]
        ax.plot(t[pk], y[pk], "o", markersize=8, markerfacecolor="none",
                markeredgecolor="#d62728", markeredgewidth=1.5)
        for k, i in enumerate(pk, 1):
            ax.annotate(f"T{k}", (t[i], y[i]), xytext=(0, 8),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=10, fontweight="bold", color="#d62728")
        ax.set_title(f"{name} Force", fontsize=13)
        ax.set_ylabel("Force (normalized)", fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
        for label, members in groups:
            x0 = t[trials[members[0]][0]]
            x1 = t[trials[members[-1]][1] - 1]
            ax.plot([x0, x0, x1, x1], [1.19, 1.22, 1.22, 1.19],
                    color="#52514e", linewidth=1.5)
            ax.text((x0 + x1) / 2, 1.24, label.replace(" + ", "\n+ "),
                    ha="center", va="bottom", fontsize=9.5, linespacing=1.1)
    axes[0].set_ylim(-0.05, 1.42 if groups else 1.15)
    axes[-1].set_xlabel("Time (s)", fontsize=11)
    fig.suptitle("Force vs Time with Peak per Trial "
                 f"(1.0 = {max_n:.2f} N; faded = excluded from peaks)"
                 if excluded.any() else "Force vs Time with Peak per Trial "
                 f"(1.0 = {max_n:.2f} N)", fontsize=14)
    fig.tight_layout()

    out_png = csv_path.with_name(csv_path.stem + "_two_channel_peaks.png")
    fig.savefig(out_png, dpi=150)
    print(f"Saved plot to {out_png}")


def plot_bars(csv_path, t, force_norm, trials, peaks, groups, max_n, excluded):
    """Mean peak +/- SD per condition and sensor, with a sample trial below."""
    n_groups, n_ch = len(groups), len(CHANNELS)
    peak_vals = np.take_along_axis(force_norm, peaks, axis=0)  # trial x channel

    fig = plt.figure(figsize=(12, 9.5))
    gs = fig.add_gridspec(2, n_groups, height_ratios=[2.2, 1], hspace=0.38,
                          wspace=0.12)
    ax = fig.add_subplot(gs[0, :])
    width = 0.36
    wave_axes = []
    model = model_ranges()

    print("\nMean peak +/- sample SD:")
    for g, (label, members) in enumerate(groups):
        vals = peak_vals[members]
        means = vals.mean(axis=0)
        sds = (vals.std(axis=0, ddof=1) if len(members) > 1
               else np.full(n_ch, np.nan))
        # Sample trial: the one closest to the condition's means overall.
        sample = members[int(np.abs(vals - means).sum(axis=1).argmin())]
        print(f"  {label} (n={len(members)}, sample trial T{sample + 1})")

        for c, (_, name, color) in enumerate(CHANNELS):
            x = g + (c - (n_ch - 1) / 2) * (width + 0.03)
            ax.bar(x, means[c], width=width, color=color, zorder=2,
                   label=name if g == 0 else None)
            ax.errorbar(x, means[c], yerr=sds[c], fmt="none", ecolor="#0b0b0b",
                        elinewidth=1.5, capsize=5, capthick=1.5, zorder=3)
            if label in MODEL["conditions"]:
                lo, hi = np.array(model[c]) / max_n
                ax.add_patch(plt.Rectangle(
                    (x - width / 2 - 0.012, lo), width + 0.024, hi - lo,
                    facecolor=to_rgba(MODEL_COLOR, 0.22), edgecolor=MODEL_COLOR,
                    linewidth=1.8, linestyle="--", zorder=2.5))
            offsets = np.linspace(-0.09, 0.09, len(members))
            ax.plot(x + offsets, vals[:, c], "o", markersize=5,
                    markerfacecolor="white", markeredgecolor="#3a3a3a",
                    markeredgewidth=1, zorder=4)
            top = max(np.nansum([means[c], sds[c]]), vals[:, c].max())
            ax.text(x, top + 0.03, f"{means[c]:.2f} ± {sds[c]:.2f}",
                    ha="center", va="bottom", fontsize=9)
            print(f"    {name:<17} {means[c]:.3f} +/- {sds[c]:.3f} normalized"
                  f"  = {means[c] * max_n:.2f} +/- {sds[c] * max_n:.2f} N")

        wax = fig.add_subplot(gs[1, g],
                              sharey=wave_axes[0] if wave_axes else None)
        wave_axes.append(wax)
        s, e = trials[sample]
        win = (t >= t[s] - 1.0) & (t <= t[e - 1] + 1.0)
        for c, (_, _, color) in enumerate(CHANNELS):
            plot_force(wax, t[win] - t[s], force_norm[win, c], excluded[win],
                       color, 1.5)
            i = peaks[sample, c]
            wax.plot(t[i] - t[s], force_norm[i, c], "o", markersize=7,
                     markerfacecolor="none", markeredgecolor="#d62728",
                     markeredgewidth=1.5)
        wax.set_xlabel("Time from start (s)", fontsize=11)
        wax.tick_params(labelsize=10, labelleft=(g == 0))
        wax.grid(True, alpha=0.3)
        wax.spines[["top", "right"]].set_visible(False)

    ax.set_xlim(-0.5, n_groups - 0.5)
    ax.set_ylim(0, 1.22)  # headroom for value labels and legend
    ax.set_xticks(range(n_groups))
    ax.set_xticklabels([f"{label.replace(' + ', chr(10) + '+ ')}\n(n={len(m)})"
                        for label, m in groups], fontsize=11)
    ax.set_ylabel(f"Mean Peak Force (1.0 = {max_n:.2f} N)", fontsize=11)
    ax.set_title("Average Peak Force by Condition (mean ± SD)", fontsize=13)
    ax.grid(True, axis="y", alpha=0.3, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ranges = []
    for (_, name, _), limits in zip(CHANNELS, model):
        lo, hi = (f"{v:.1f}" for v in limits)
        ranges.append(f"{name.lower()} {lo if lo == hi else f'{lo}–{hi}'} N")
    ranges = ", ".join(ranges)
    ax.add_patch(plt.Rectangle((0, 0), 0, 0, linestyle="--", linewidth=1.8,
                               facecolor=to_rgba(MODEL_COLOR, 0.22),
                               edgecolor=MODEL_COLOR,
                               label=f"Model, plain ETT ({ranges})"))
    ax.legend(loc="upper center", ncol=n_ch + 1, frameon=False, fontsize=10.5)
    wave_axes[0].set_ylabel("Force (normalized)", fontsize=11)
    wave_axes[0].set_ylim(-0.05, 1.08)

    fig.subplots_adjust(left=0.08, right=0.98, top=0.95, bottom=0.085)
    left, right = wave_axes[0].get_position(), wave_axes[-1].get_position()
    fig.text((left.x0 + right.x1) / 2, left.y1 + 0.015, "Sample Waveforms",
             ha="center", va="bottom", fontsize=13)

    if excluded.any():
        fig.text(0.98, 0.008, "Dynamic introducer: peaks taken up to the start "
                 "of introducer withdrawal (from video); later forces (faded) "
                 "excluded.",
                 ha="right", va="bottom", fontsize=9, color="#52514e")

    out_png = csv_path.with_name(csv_path.stem + "_two_channel_groups.png")
    fig.savefig(out_png, dpi=150)
    print(f"Saved bar chart to {out_png}")


if __name__ == "__main__":
    main()
