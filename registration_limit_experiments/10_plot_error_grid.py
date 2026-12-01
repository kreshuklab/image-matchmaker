"""Paper figure: per-landmark registration error for the weakest and strongest perturbations.

Columns are the perturbations, rows the weakest and strongest setting. Each panel projects onto
the first (vertical) and third (horizontal) principal axis of the fixed nuclei, which shows the
larva from above with the head up, independent of how the volume is rotated. Grey dots are the
nuclei left in the perturbed moving image, drawn at their fixed position, so removed nuclei leave a gap. For region removal, the dashed line is the
convex hull of the removed nuclei. The landmarks (metric_ids.txt) are drawn at their fixed position
and coloured by their error on the unperturbed warped image (`full_pointset_alignment_transform`),
the same error as in the LRE table.
Run from the output folder ($OUT) with imm_env, after step 05:
    python 10_plot_error_grid.py <output_dir>
Writes <output_dir>/results_registration_limits.{svg,pdf,png}.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from matplotlib.colors import LinearSegmentedColormap, Normalize
from scipy.spatial import ConvexHull

from image_matchmaker.utils import extract_centroids, read_volume
from lre import FIXED_PATH, LANDMARKS_PATH, landmark_errors

OUT_DIR = Path(sys.argv[1])
MOVING = "platy1_muscles_stardist_elastic"
SIMILARITY_LIMIT = 4.90
NEIGHBOUR_DIST = 3.74  # mean distance between neighbouring nuclei, sets the jitter offset
COLUMNS = [  # (title, weakest setting, strongest setting)
    ("Random removal", "ri-0.1", "ri-0.9"),
    ("Region removal, head", "sphere-center1-0.1", "sphere-center1-0.5"),
    ("Region removal, tail", "sphere-center2-0.1", "sphere-center2-0.5"),
    ("Jitter", "ji-0.25", "ji-2.5"),
]
FRAME = "#80057d"
# Single-hue sequential ramp in the frame purple; starts above white so small errors stay visible.
CMAP = LinearSegmentedColormap.from_list("err", ["#e6d3ea", "#b26bb4", FRAME, "#2e0230"])
NORM = Normalize(0, 20)

plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6, "svg.fonttype": "none"})


def centroid_dict(seg):
    """{label: (x, y, z)} in µm; the test volumes have 1 µm voxels."""
    labels, coords = extract_centroids(seg.astype(np.int32), (1, 1, 1))
    return dict(zip(labels.astype(int), coords))


def principal_projection(points):
    """Return a function that projects (x, y, z) points to (principal axis 3, principal axis 1)."""
    mean = points.mean(0)
    _, _, vt = np.linalg.svd(points - mean, full_matrices=False)

    def project(p):
        p = (np.atleast_2d(p) - mean) @ vt.T
        return -p[:, 2], p[:, 0]  # rotation, not mirroring, of the head-right view; head (+axis 1) up
    return project


def setting_data(tag, fixed_c, fixed, landmarks):
    full = tifffile.imread(f"data/deformed_data_{tag}/{MOVING}_full.tif")
    kept = np.setdiff1d(np.unique(tifffile.imread(f"data/deformed_data_{tag}/{MOVING}.tif")), [0])
    removed = np.setdiff1d(np.setdiff1d(np.unique(full), [0]), kept)
    warped = read_volume(f"results/{tag}/moving_image.n5", "full_pointset_alignment_transform")
    ids, dist, _, _ = landmark_errors(fixed, warped.astype(np.int32), landmarks)
    return {
        "kept": np.array([fixed_c[i] for i in kept if i in fixed_c]),
        "removed": np.array([fixed_c[i] for i in removed if i in fixed_c]).reshape(-1, 3),
        "landmarks": np.array([fixed_c[i] for i in ids]),
        "dist": dist,
        "removed_pct": 100 * len(removed) / (len(kept) + len(removed)),
        "tag": tag,
    }


def draw(ax, d, is_region, project):
    ax.scatter(*project(d["kept"]), s=0.3, c="#c8c8c8", linewidths=0, rasterized=True)
    if is_region and len(d["removed"]) >= 3:
        pts = np.column_stack(project(d["removed"]))
        hull = ConvexHull(pts)
        loop = np.append(hull.vertices, hull.vertices[0])
        ax.plot(pts[loop, 0], pts[loop, 1], ls="--", lw=0.7, c="#555555")
    order = np.argsort(d["dist"])  # largest errors on top
    ax.scatter(*project(d["landmarks"][order]), s=7, c=d["dist"][order], cmap=CMAP, norm=NORM,
               edgecolors="white", linewidths=0.25, rasterized=True)
    lre = d["dist"].mean()
    f = d["tag"].rsplit("-", 1)[1]
    if d["tag"].startswith("ji-"):
        detail = f"offset ≤ {round(float(f) * NEIGHBOUR_DIST)} µm"
    else:
        detail = f"{d['removed_pct']:.1f} % removed"
    ax.text(0.5, -0.02, f"$f$ = {f}, {detail}\nLRE {lre:.2f} µm", transform=ax.transAxes, ha="center",
            va="top", fontweight="bold" if lre > SIMILARITY_LIMIT else "normal")
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(FRAME)


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fixed = tifffile.imread(FIXED_PATH).astype(np.int32)
    landmarks = np.loadtxt(LANDMARKS_PATH, dtype=int)
    fixed_c = centroid_dict(fixed)

    project = principal_projection(np.array(list(fixed_c.values())))

    fig, axes = plt.subplots(2, 4, figsize=(7.2, 6.0), sharex=True, sharey=True)
    axes[0, 0].set_ylabel("weakest")
    axes[1, 0].set_ylabel("strongest")
    for col, (title, weak, strong) in enumerate(COLUMNS):
        axes[0, col].set_title(title)
        for row, tag in enumerate((weak, strong)):
            d = setting_data(tag, fixed_c, fixed, landmarks)
            draw(axes[row, col], d, title.startswith("Region"), project)
            print(f"{tag}: {len(d['dist'])} landmarks, LRE {d['dist'].mean():.2f}", flush=True)
    # Scale bar instead of axis ticks.
    ax = axes[-1, 0]
    x0, y0 = ax.get_xlim()[0] + 5, ax.get_ylim()[0] + 5
    ax.plot([x0, x0 + 50], [y0, y0], c="black", lw=1)
    ax.text(x0 + 25, y0 + 2, "50 µm", ha="center", va="bottom")

    fig.subplots_adjust(left=0.04, right=0.88, top=0.95, bottom=0.08, wspace=0.05, hspace=0.18)
    cax = fig.add_axes([0.9, 0.25, 0.015, 0.5])
    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=CMAP), cax=cax, extend="max")
    cbar.set_label("landmark error (µm)")
    cbar.ax.axhline(SIMILARITY_LIMIT, c="black", lw=0.8)
    cbar.set_ticks([0, SIMILARITY_LIMIT, 10, 15, 20], labels=["0", "4.9\n(similarity\nlimit)", "10", "15", "20"])

    for ext in ("svg", "pdf", "png"):
        fig.savefig(OUT_DIR / f"results_registration_limits.{ext}", dpi=300, bbox_inches="tight")
