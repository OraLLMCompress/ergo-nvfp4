"""The start checks of Ora's variants in Ergo's model code (`vllm/models/ergo/model.py`).

They run inside the image; the command is in the README's Build section.
"""

import json
import os
from types import SimpleNamespace

import pytest

from vllm.models.ergo import model

TESTED_LAYOUT = {"tensor_parallel_size": 8, "pipeline_parallel_size": 1, "data_parallel_size": 1}
SHA_A, SHA_B, SHA_C = "a" * 64, "b" * 64, "c" * 64
CALIBRATED = model.CalibratedRelease("Amazon-FMR/Ergo", "r1", {"s1.safetensors": SHA_A, "s2.safetensors": SHA_B})


@pytest.fixture
def variant(monkeypatch, tmp_path):
    """Set the variant's environment, with a scales file calibrated on two shards."""
    scales = tmp_path / "scales.json"
    scales.write_text(json.dumps({"l2_activation_scale": {"1": 0.5},
                                  "calibrated_on": {"repo": "Amazon-FMR/Ergo", "revision": "r1",
                                                    "shard_sha256": CALIBRATED.shard_sha256}}))

    def set_variant(routed="nvfp4", shared="mxfp8", scales_path=scales):
        monkeypatch.setenv("VLLM_ERGO_ROUTED_FORMAT", routed)
        monkeypatch.setenv("VLLM_ERGO_SHARED_DTYPE", shared)
        monkeypatch.setenv("VLLM_ERGO_L2_SCALES", str(scales_path))
        model.ergo_mega_moe_variant.cache_clear()

    yield set_variant
    model.ergo_mega_moe_variant.cache_clear()


@pytest.fixture
def gpu(monkeypatch):
    """Patch the device: `gpu(True)` is a B200, `gpu(False)` a B300."""
    def set_gpu(is_b200: bool):
        monkeypatch.setattr(model.torch.accelerator, "current_device_index", lambda: 0)
        monkeypatch.setattr(model.current_platform, "is_device_capability",
                            lambda capability, device_id=0: is_b200 and capability == 100)
        monkeypatch.setattr(model.current_platform, "get_device_name",
                            lambda device_id=0: "NVIDIA B200" if is_b200 else "NVIDIA B300")
    return set_gpu


def config(**layout):
    return SimpleNamespace(parallel_config=SimpleNamespace(**{**TESTED_LAYOUT, **layout}))


def test_the_tested_setup_starts(variant, gpu):
    variant()
    gpu(True)
    model.check_ergo_variant_setup(config())


@pytest.mark.parametrize("routed, shared", [("nvfp4", "bf16"), ("mxfp4", "mxfp8")])
def test_a_gpu_other_than_b200_is_refused(variant, gpu, routed, shared):
    variant(routed, shared)
    gpu(False)
    with pytest.raises(RuntimeError, match="B200 GPUs .* not on NVIDIA B300"):
        model.check_ergo_variant_setup(config())


@pytest.mark.parametrize("layout", [{"tensor_parallel_size": 4}, {"pipeline_parallel_size": 2},
                                    {"data_parallel_size": 2}])
def test_an_untested_layout_is_refused(variant, gpu, layout):
    variant()
    gpu(True)
    with pytest.raises(RuntimeError, match="tested with"):
        model.check_ergo_variant_setup(config(**layout))


def test_the_release_precisions_are_not_checked(variant, gpu):
    variant("mxfp4", "bf16")
    gpu(False)
    model.check_ergo_variant_setup(config(tensor_parallel_size=4))


def test_a_scales_file_without_its_release_shards_is_refused(variant, tmp_path):
    scales = tmp_path / "bare.json"
    scales.write_text(json.dumps({"l2_activation_scale": {"1": 0.5}}))
    variant(scales_path=scales)
    with pytest.raises(ValueError, match="calibrated_on"):
        model.ergo_mega_moe_variant()


def test_the_image_scales_name_the_65_release_shards(monkeypatch):
    monkeypatch.setenv("VLLM_ERGO_ROUTED_FORMAT", "nvfp4")
    monkeypatch.setenv("VLLM_ERGO_L2_SCALES", "/opt/ergo/l2_activation_scales.json")
    model.ergo_mega_moe_variant.cache_clear()
    assert len(model.ergo_mega_moe_variant().calibrated_on.shard_sha256) == 65
    model.ergo_mega_moe_variant.cache_clear()


@pytest.fixture
def snapshot(tmp_path):
    """A Hugging Face cache snapshot whose shards link to `blobs/<sha256>`."""
    blobs, folder = tmp_path / "blobs", tmp_path / "snapshots" / "rev"
    blobs.mkdir()
    folder.mkdir(parents=True)

    def make(shards: dict[str, str]):
        for name, sha256 in shards.items():
            (blobs / sha256).touch()
            os.symlink(f"../../blobs/{sha256}", folder / name)
        return str(folder)
    return make


def test_the_calibrated_release_passes(snapshot):
    model.check_release_weights(snapshot(CALIBRATED.shard_sha256), CALIBRATED)


@pytest.mark.parametrize("shards", [
    {"s1.safetensors": SHA_A, "s2.safetensors": SHA_C},
    {"s1.safetensors": SHA_A},
    {**CALIBRATED.shard_sha256, "s3.safetensors": SHA_C},
])
def test_other_release_weights_are_refused(snapshot, shards):
    with pytest.raises(RuntimeError, match="differ from the ones.*revision r1 of Amazon-FMR/Ergo"):
        model.check_release_weights(snapshot(shards), CALIBRATED)


def test_a_shard_outside_the_cache_is_refused(tmp_path):
    for name in CALIBRATED.shard_sha256:
        (tmp_path / name).touch()
    with pytest.raises(RuntimeError, match="not in the Hugging Face cache"):
        model.check_release_weights(str(tmp_path), CALIBRATED)
