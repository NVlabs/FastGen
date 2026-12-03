# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regressions for the pinned Diffusers API used by existing networks."""

import torch


def test_flux2_vae_without_legacy_force_upcast_keeps_native_fp32(monkeypatch):
    from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2
    from fastgen.networks.Flux2 import network

    # Diffusers 0.42 removed force_upcast from this constructor/config.
    vae = AutoencoderKLFlux2(
        down_block_types=("DownEncoderBlock2D",),
        up_block_types=("UpDecoderBlock2D",),
        block_out_channels=(4,),
        layers_per_block=1,
        latent_channels=2,
        norm_num_groups=1,
        sample_size=8,
        mid_block_add_attention=False,
    ).eval()
    assert not hasattr(vae.config, "force_upcast")
    monkeypatch.setattr(network, "hf_load", lambda *args, **kwargs: vae)
    encoder = network.Flux2ImageEncoder("unused")
    encoder._set_precision(precision_model=torch.bfloat16)
    assert encoder.precision_model == torch.float32
    assert encoder.precision_opt == torch.float32
    image = torch.randn(1, 3, 8, 8)
    with torch.no_grad():
        latent = encoder.encode(image)
        reconstruction = encoder.decode(latent)
    assert latent.dtype == reconstruction.dtype == torch.float32
    assert reconstruction.shape == image.shape
    assert torch.isfinite(reconstruction).all()


def test_kandinsky6_processor_loads_offline_tokenizer_subfolder_without_model_config(tmp_path, monkeypatch):
    from transformers import Qwen2Tokenizer, Qwen2_5_VLProcessor, Qwen2VLImageProcessor, Qwen2VLVideoProcessor
    from fastgen.networks.Kandinsky6 import preprocessors

    revision = "a" * 40
    folder = tmp_path / "models--test--kandinsky6" / "snapshots" / revision / "tokenizer"
    processor = Qwen2_5_VLProcessor(
        image_processor=Qwen2VLImageProcessor(),
        video_processor=Qwen2VLVideoProcessor(),
        tokenizer=Qwen2Tokenizer(vocab={"<|endoftext|>": 0, "x": 1}, merges=[]),
    )
    processor.save_pretrained(folder)
    assert not (folder / "config.json").exists()
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_FILES_ONLY", "true")
    # Exercise the real cached processor/tokenizer; learned encoder weights are irrelevant to loading it.
    monkeypatch.setattr(preprocessors, "load_component", lambda *args, **kwargs: torch.nn.Module())
    monkeypatch.setattr(preprocessors.CLIPTokenizer, "from_pretrained", lambda *args, **kwargs: object())

    encoder = preprocessors.Kandinsky6TextEncoder("test/kandinsky6", revision=revision)
    expected = processor(text=["xx"], return_tensors="pt")["input_ids"]
    actual = encoder.tokenizer(text=["xx"], return_tensors="pt")["input_ids"]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
