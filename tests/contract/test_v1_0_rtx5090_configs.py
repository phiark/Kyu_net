from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_section(config_path: str, section_name: str):
    return yaml.safe_load((REPO_ROOT / config_path).read_text(encoding="utf-8"))[section_name]


def test_rtx5090_study_uses_dedicated_high_throughput_configs():
    study = _load_section("configs/study/plan_a_v1_0_decision_regret_seen_unseen_rtx5090.yaml", "study")

    assert study["study_id"] == "2026-05-12_v1.0_decision_regret_seen_unseen_rtx5090"
    assert study["train_config"] == "configs/train/plan_a_v1_0_rtx5090_high_throughput_curriculum.yaml"
    assert study["reference_config"] == "configs/reference/plan_a_v1_0_softmax_ce_reference_rtx5090.yaml"
    assert study["seeds"] == [7, 17, 27]
    assert study["protocol_controls"]["require_strict_frozen_final"] is True


def test_rtx5090_train_config_enables_effective_gpu_throughput_knobs():
    train = _load_section("configs/train/plan_a_v1_0_rtx5090_high_throughput_curriculum.yaml", "train")

    assert train["runtime"]["backend"] == "cuda"
    assert train["runtime"]["amp_enabled"] is True
    assert train["dataloader"]["batch_size"] == 512
    assert train["dataloader"]["num_workers"] == 8
    assert train["dataloader"]["persistent_workers"] is True
    assert train["dataloader"]["pin_memory"] is True
    assert train["dataloader"]["prefetch_factor"] == 4
    assert train["validation"]["dataloader"]["batch_size"] == 1024
    assert train["checkpointing"]["save_every_epochs"] == 5


def test_rtx5090_reference_config_matches_gpu_profile():
    reference = _load_section("configs/reference/plan_a_v1_0_softmax_ce_reference_rtx5090.yaml", "reference_train")

    assert reference["runtime"]["backend"] == "cuda"
    assert reference["runtime"]["amp_enabled"] is True
    assert reference["dataloader"]["batch_size"] == 1024
    assert reference["dataloader"]["num_workers"] == 8
    assert reference["inference_dataloader"]["batch_size"] == 2048
    assert reference["inference_dataloader"]["persistent_workers"] is True
