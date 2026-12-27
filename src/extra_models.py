"""Optional checkpoints outside the ten-model official evaluation."""

from pathlib import Path

from src.demo import DemoModelRegistry


def add_extras(registry: DemoModelRegistry) -> list[str]:
    """Register experiments without loading their weights or changing the test roster."""
    root = Path(__file__).resolve().parents[1] / "experiments"
    trials = [
        "stage5_bonus2_grid/adamw_1e-3/best",
        "stage5_bonus2_grid/adamw_1e-4/best",
        "stage5_bonus2_grid/adamw_3e-4/best",
        "stage5_bonus2_grid/sgd_1e-1/best",
        "stage5_bonus2_grid/sgd_1e-2/best",
        "stage5_bonus2_grid/sgd_1e-3/best",
        "stage6_hillclimb/s6_confirm_segw05_seed43/best",
        "stage6_hillclimb/s6_step1_convnext_base/best",
        "stage6_hillclimb/s6_step1_convnext_small/best",
        "stage6_hillclimb/s6_step2_enclr_1e-4/best",
        "stage6_hillclimb/s6_step3_aug_strong/best",
        "stage6_hillclimb/s6_step4_combined_seed42/best",
        "stage6_hillclimb/s6_step4_combined_seed43/best",
        "stage1_colab_overfit/best",
        "stage1_kaggle_bench/bench_base_unet/best",
        "stage1_kaggle_bench/bench_base_unet/last",
        "stage1_kaggle_bench/bench_effnet_b0/best",
        "stage1_kaggle_bench/bench_effnet_b0/last",
    ]
    paths = {trial.replace("/", "_"): root / f"{trial}.pt" for trial in trials}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    registry.ckpt_paths.update(paths)
    return list(paths)
