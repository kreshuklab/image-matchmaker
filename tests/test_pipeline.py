import yaml
import shutil
import numpy as np
import tifffile as tiff
from pathlib import Path
from importlib.resources import files, as_file

from image_matchmaker.data_processing.deform_test_data import deform_test_data
from image_matchmaker.workflows import run_snakemake
from image_matchmaker.utils import (
    load_config,
    read_volume,
    download_file,
    check_no_new_ids,
    compute_centroid_distances,
    assert_arrays_equal,
)


def run_pipline(
    registration_config_path=None,
    transform_config_path=None,
    default_reg_config="register_config_test_rigid.yaml",
    default_tf_config="register_config_test_rigid_apply_transform.yaml",
    cores=8,
    test_dir="tmp_pytest",
    enable_aniso=False,
    enable_elastic=False,
):
    test_dir = Path(test_dir)

    if test_dir.exists() and test_dir.is_dir():
        shutil.rmtree(test_dir)
    test_dir.mkdir(parents=True)

    # Load config files
    if registration_config_path is None:
        default_reg_config_path = f"configs/{default_reg_config}"
        reg_config = files("image_matchmaker").joinpath(default_reg_config_path).read_text(encoding="utf-8")
        registration_config = yaml.safe_load(reg_config)
        print(f"\n🚀 Test registration workflow using default config: {default_reg_config_path}")
    else:
        registration_config = load_config(registration_config_path)
        print(f"\n🚀 Test registration workflow using custom config: {registration_config_path}")

    if transform_config_path is None:
        default_tf_config_path = f"configs/{default_tf_config}"
        tf_config = files("image_matchmaker").joinpath(default_tf_config_path).read_text(encoding="utf-8")
        transform_config = yaml.safe_load(tf_config)
        print(f"\n🚀 Test apply-transform workflow using default config: {default_tf_config_path}")
    else:
        transform_config = load_config(transform_config_path)
        print(f"\n🚀 Test apply-transform workflow using custom config: {transform_config_path}")

    # Generate deformed data
    deform_test_data(config=registration_config, enable_aniso=enable_aniso, enable_elastic=enable_elastic)

    ori_log_dir = registration_config["log_dir"]
    registration_config["log_dir"] = str(test_dir)
    registration_config["matching"]["max_dist"] = 10

    tmp_config_path = test_dir / "registration.yaml"
    with open(tmp_config_path, "w") as f:
        yaml.dump(registration_config, f)

    # Run registration snakemake workflow
    run_snakemake(
        workflow="register",
        configfile=tmp_config_path,
        cores=cores,
    )

    log_dir = Path(transform_config["log_dir"].replace(ori_log_dir, str(test_dir)))
    log_dir.mkdir(parents=True, exist_ok=True)

    for moving_img in transform_config["moving_images"]:
        moving_img["input_path"] = moving_img["input_path"].replace(ori_log_dir, str(test_dir))
        moving_img["output_path"] = moving_img["output_path"].replace(ori_log_dir, str(test_dir))
    transform_config["log_dir"] = str(log_dir)
    transform_config["parameter_map_path"] = transform_config[
        "parameter_map_path"
    ].replace(ori_log_dir, str(test_dir))
    prealignment_transform_path = transform_config.get("prealignment_transform_path")
    if prealignment_transform_path:
        transform_config["prealignment_transform_path"] = prealignment_transform_path.replace(ori_log_dir, str(test_dir))

    tmp_config_path = log_dir / "apply_transform.yaml"
    with open(tmp_config_path, "w") as f:
        yaml.dump(transform_config, f)

    # Run apply_transform snakemake workflow
    run_snakemake(
        workflow="apply",
        configfile=tmp_config_path,
        cores=cores,
    )

    # Compare results
    moving_name = registration_config["moving_image"].get("name", "moving_image")
    moving_path = test_dir / f"{moving_name}.n5"

    input_img = read_volume(moving_path, "input")
    result_img = read_volume(moving_path, "pointset_alignment")
    warped_img = read_volume(moving_path, "pointset_alignment_transform")

    assert_arrays_equal(result_img, warped_img)

    ref_path = registration_config["moving_image"]["ref_path"]
    if not Path(ref_path).exists():
        Path(ref_path).parent.mkdir(parents=True, exist_ok=True)
        ref_url = registration_config["moving_image"]["ref_url"]
        download_file(ref_path, ref_url)

    ref_img = tiff.imread(ref_path)

    # NOTE:
    # Numerical results are not bitwise deterministic across NumPy versions.
    # In practice, small voxel-level differences may occur between releases
    # (e.g. NumPy 1.x vs 2.x), so we validate structural consistency instead
    # of strict array equality.

    no_new_id, new_ids = check_no_new_ids(input_img, result_img)
    assert no_new_id, f"Found new ids in result_img: {new_ids}"

    centroid_distances = compute_centroid_distances(result_img, ref_img, exclude_id=0)
    max_distance = np.max(centroid_distances)
    print("Max centroid distance:", max_distance)
    assert max_distance < 1

    print("✅ compare_results finished.")
    shutil.rmtree(test_dir)


def test_workflow():
    run_pipline(
        default_reg_config="register_config_test_rigid.yaml",
        default_tf_config="register_config_test_rigid_apply_transform.yaml",
    )

    run_pipline(
        default_reg_config="register_config_test_aniso_rigid.yaml",
        default_tf_config="register_config_test_aniso_rigid_apply_transform.yaml",
        enable_aniso=True,
    )

    run_pipline(
        default_reg_config="register_config_test_elastic.yaml",
        default_tf_config="register_config_test_elastic_apply_transform.yaml",
        enable_elastic=True,
    )
