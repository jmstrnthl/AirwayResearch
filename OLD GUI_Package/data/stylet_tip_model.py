"""Predicted anterior trachea force for the rigid stylet + standard ETT trials.

The stylet tip is placed where the test video (IMG_0326.MOV) shows it, just past
the arytenoids. The ETT is treated as clamped to the stylet there, and only the
bare tube beyond the tip bends as it slides along the front wall ("cantilever"
mode of the shooting solver in Shooting_Solver).

Coordinates are those of "Updated Fixture.step" in mm (x, z). Video frames were
matched to the CAD using the fixture's screws. Tip height and angle are read by
eye, to roughly +/-1 mm and +/-3 degrees; the script prints what that does to
the result.

It does not predict the arytenoid force: the stylet itself presses on the
arytenoids, and how hard depends on how it is held.

Usage:
    python stylet_tip_model.py        (prints the forces and saves a figure)
"""

import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SOLVER = (Path(__file__).resolve().parents[2] / "Shooting_Solver"
          / "261028_ett_shooting_solver_v3_springb.py")
OUT_PNG = SOLVER.with_name("20261229_ett_6p5mm_stylet_tip_model.png")

E_MPA, OD_MM, ID_MM = 14.5, 8.9, 6.5
MU = 0.3              # friction, lubricated tube (estimate, not measured)
KAPPA0 = -1 / 140     # natural curve of the ETT (1/mm)

# {trial: (stylet tip x, z on the tube's centerline, degrees tilted toward the
# front wall)}, read from the video during insertion
STYLET_TIP = {1: (-65.0, 112.3, 8.0), 2: (-61.0, 110.5, 1.0),
              3: (-65.0, 111.2, 3.0)}

# Inner face of the "Anterior Trachea Plate" (the ch1 sensor plate), from CAD
FRONT_WALL = np.array([
    (-66, 127.4), (-69.2, 126.9), (-72.3, 126.2), (-75.2, 125.3), (-78.7, 123.8),
    (-81, 122.6), (-84.8, 120.1), (-88.6, 117.7), (-92.4, 115.5), (-96.4, 113.5),
    (-100.5, 111.5), (-104.7, 109.6), (-109, 107.7), (-113.3, 105.7),
    (-115.1, 104.9), (-150, 88.2)])
# Top of the arytenoid part, from CAD (drawn for reference only)
ARYTENOID = np.array([
    (-46.9, 104.4), (-48.5, 109.3), (-49.4, 110.8), (-50.8, 111.8), (-52.5, 112.3),
    (-54.1, 112.0), (-59.1, 110.3), (-64.2, 108.4), (-69.2, 106.4), (-74.1, 104.3)])
WALL_X = np.arange(-79.0, -119.0, -1.0)   # where the ETT tip meets the wall


def load_solver():
    spec = importlib.util.spec_from_file_location("ett_solver", SOLVER)
    solver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(solver)
    return solver


def tip_path():
    """Tube-centerline points and wall angles (deg) as the tip slides down."""
    d = np.diff(FRONT_WALL, axis=0)
    mid = (FRONT_WALL[1:, 0] + FRONT_WALL[:-1, 0]) / 2
    slope = np.degrees(np.arctan2(d[:, 1], d[:, 0]) % (2 * np.pi))
    angle = np.interp(-WALL_X, -mid, slope)
    a = np.radians(angle)
    z = np.interp(-WALL_X, -FRONT_WALL[:, 0], FRONT_WALL[:, 1])
    # half a tube diameter in from the wall
    center = np.c_[WALL_X, z] + OD_MM / 2 * np.c_[-np.sin(a), np.cos(a)]
    return center, angle - 360


def solve_trial(solver, x, z, tilt, mu=MU, e_mpa=E_MPA):
    """Solver results along the wall, only where the tube presses on it."""
    EI = solver.tube_EI(e_mpa, OD_MM, ID_MM)
    results, prev = [], None
    for C, wall in zip(*tip_path()):
        prev = solver.solve(None, (x, z), C, "cantilever", EI,
                            phi_clamp=180 - tilt, wall_angle=wall, mu=mu,
                            kappa0=KAPPA0, start=prev, steps=15,
                            n_ramp=12 if prev is None else 2)
        # P_normal > 0: the wall pushes the tube away from it. (The solver's own
        # C_contact_ok guesses the wall's side wrongly for small tilts.)
        if prev["P_normal"] > 0:
            results.append(prev)
    return results


def peak_force(results):
    return max(float(r["C_wall_normal"]) for r in results)


def predicted_peaks():
    """{trial: predicted peak anterior trachea force in N}"""
    solver = load_solver()
    return {k: peak_force(solve_trial(solver, *tip))
            for k, tip in STYLET_TIP.items()}


def print_sensitivity(solver):
    changes = [("as measured", {}), ("tip 1 mm lower", {"z": -1}),
               ("tip 1 mm higher", {"z": 1}), ("tilt 3 deg less", {"tilt": -3}),
               ("tilt 3 deg more", {"tilt": 3}), ("tip 2 mm further in", {"x": -2}),
               ("friction 0", {"mu": 0.0}), ("friction 0.5", {"mu": 0.5})]
    print(f"{'Peak trachea force (N)':<24}"
          + "".join(f"{'T' + str(k):>7}" for k in STYLET_TIP))
    for name, ch in changes:
        row = [peak_force(solve_trial(solver, x + ch.get("x", 0),
                                      z + ch.get("z", 0), tilt + ch.get("tilt", 0),
                                      mu=ch.get("mu", MU)))
               for x, z, tilt in STYLET_TIP.values()]
        print(f"{name:<24}" + "".join(f"{v:>7.2f}" for v in row))


def plot_model(solver):
    colors = {1: "#d1495b", 2: "#2a78d6", 3: "#1baf7a"}
    fig = plt.figure(figsize=(14, 8))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.5], hspace=0.22,
                          top=0.92)
    force_ax = fig.add_subplot(gs[1, :])
    for col, (k, (x, z, tilt)) in enumerate(STYLET_TIP.items()):
        results = solve_trial(solver, x, z, tilt)
        force = [float(r["C_wall_normal"]) for r in results]
        best = int(np.argmax(force))
        ax = fig.add_subplot(gs[0, col])
        ax.plot(*FRONT_WALL.T, color="#52514e", linewidth=2)
        ax.plot(*ARYTENOID.T, color="#b07d2b", linewidth=2)
        for i in {0, best, len(results) - 1}:
            s = np.asarray(results[i]["shape"])
            ax.plot(s[:, 0], s[:, 1], color=colors[k],
                    linewidth=2.6 if i == best else 1.3,
                    alpha=1 if i == best else 0.45)
        r = np.radians(180 - tilt)
        ax.plot([x, x - 22 * np.cos(r)], [z, z - 22 * np.sin(r)], color="black",
                linewidth=4, solid_capstyle="round")
        ax.set(xlim=(-125, -40), ylim=(92, 130), aspect="equal",
               xlabel="x (mm)", title=f"T{k}: stylet tilted {tilt:.0f}°, "
               f"peak {force[best]:.1f} N")
        ax.grid(True, alpha=0.3)
        if col == 0:
            ax.set_ylabel("z (mm)")
            ax.text(-93, 123, "Front wall", ha="right", fontsize=9.5)
            ax.text(-60, 97, "Arytenoid", color="#8a5f1c", ha="center",
                    fontsize=9.5)
            ax.text(-54, 118, "Stylet", ha="center", fontsize=9.5)
        depth = [x - r["C"][0] for r in results]
        force_ax.plot(depth, force, color=colors[k], linewidth=2, label=f"T{k}")
        force_ax.plot(depth[best], force[best], "o", color=colors[k])
    force_ax.set(xlabel="How far the ETT tip is past the stylet tip (mm)",
                 ylabel="Predicted force on front wall (N)", ylim=(0, None))
    force_ax.legend(title="Stylet position from", frameon=False)
    force_ax.grid(True, alpha=0.3)
    force_ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Model with the stylet tip where the video shows it "
                 f"({ID_MM} mm ID ETT, friction {MU})\nThick line: tube at peak "
                 "force; faint lines: first contact and deepest point "
                 "(tube centerlines, so they stop half a tube width from the wall)",
                 fontsize=13)
    fig.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
    print(f"Saved plot to {OUT_PNG}")


if __name__ == "__main__":
    ett_solver = load_solver()
    print_sensitivity(ett_solver)
    plot_model(ett_solver)
    plt.show()
