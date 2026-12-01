"""Landmark overlays of the fixed and the registered, perturbed moving image.

For the weakest and strongest setting of each perturbation, the moving image that IMM registered
(key `pointset_alignment`, i.e. with removal or jitter) is drawn with the fixed image, in the style
of the brain landmark overlays (`plot_landmark_overlay`). Landmarks are the nuclei of
metric_ids.txt that are present in the warped image and do not touch its border (as in lre.py).
A random subset of N_SHOWN landmarks is drawn. The title gives the LRE of all these landmarks
and the table LRE (unperturbed `full` image).
Run from the output folder ($OUT) with imm_env, after step 05:
    python 09_plot_overlays.py
Writes results/overlays/landmark_overlay_<setting>.pdf.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from image_matchmaker.utils import extract_centroids, plot_landmark_overlay, read_volume
from lre import FIXED_PATH, LANDMARKS_PATH, landmark_errors

SETTINGS = {
    "ri-0.1": "random removal, f=0.1", "ri-0.9": "random removal, f=0.9",
    "sphere-center1-0.1": "region removal head, f=0.1", "sphere-center1-0.5": "region removal head, f=0.5",
    "sphere-center2-0.1": "region removal tail, f=0.1", "sphere-center2-0.5": "region removal tail, f=0.5",
    "ji-0.25": "jitter, f=0.25", "ji-2.5": "jitter, f=2.5",
}
OUT_DIR = Path("results/overlays")
N_SHOWN = 100  # landmarks drawn per plot; the LRE uses all of them


def centroid_dict(seg):
    """{label: (x, y, z)} in µm; the test volumes have 1 µm voxels."""
    labels, coords = extract_centroids(seg, (1, 1, 1))
    return dict(zip(labels.astype(int), coords))


if __name__ == "__main__":
    OUT_DIR.mkdir(exist_ok=True)
    fixed = tifffile.imread(FIXED_PATH).astype(np.int32)
    landmarks = np.loadtxt(LANDMARKS_PATH, dtype=int)
    table = pd.read_csv("results/lre_imm.tsv", sep="\t").query("variant == 'full'").set_index("setting")
    fixed_c = centroid_dict(fixed)

    for tag, label in SETTINGS.items():
        warped = read_volume(f"results/{tag}/moving_image.n5", "pointset_alignment").astype(np.int32)
        ids, dist, _, _ = landmark_errors(fixed, warped, landmarks)
        warped_c = centroid_dict(warped)
        shown = np.random.default_rng(0).choice(ids, min(N_SHOWN, len(ids)), replace=False)
        save_path = OUT_DIR / f"landmark_overlay_{tag}.pdf"
        plot_landmark_overlay(
            fixed_c, warped_c, {str(i): int(i) for i in shown},
            save_path=save_path,
            title=f"{label} | LRE {dist.mean():.2f} µm ({len(ids)} landmarks, {len(shown)} shown), "
                  f"table LRE {table.loc[tag, 'Mean']:.2f} µm",
            fixed_bg=np.array(list(fixed_c.values())),
            moving_bg=np.array(list(warped_c.values())),
            show_names=False,
        )
        print(f"{tag}: {len(ids)} landmarks, LRE {dist.mean():.2f}, written to {save_path}", flush=True)
