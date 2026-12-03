# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the vendored video VAE to the pinned official implementation."""

import importlib.util
import os
from pathlib import Path

import pytest
import torch


@pytest.mark.parametrize("device,dtype", [("cpu", torch.float32), ("cuda", torch.float16)])
@pytest.mark.parametrize("tiled", [False, True])
def test_kandinsky6_video_vae_matches_native_on_aligned_tiles(device, dtype, tiled):
    root = os.environ.get("KANDINSKY6_REFERENCE_ROOT")
    if root is None:
        pytest.skip("Set KANDINSKY6_REFERENCE_ROOT to the pinned official checkout")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA parity requires an allocated GPU")
    source = Path(root) / "kandinsky/core/components/hunyuan_vae.py"
    spec = importlib.util.spec_from_file_location("native_kandinsky6_video_vae", source)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    from fastgen.networks.Kandinsky6.vae import AutoencoderKLHunyuanVideo

    kwargs = dict(latent_channels=4, block_out_channels=(8, 8, 8, 8), layers_per_block=1, norm_num_groups=4)
    reference = native.AutoencoderKLHunyuanVideo(**kwargs).to(device=device, dtype=dtype).eval()
    actual = AutoencoderKLHunyuanVideo(**kwargs).to(device=device, dtype=dtype).eval()
    actual.load_state_dict(reference.state_dict(), strict=True)
    shape = (1, 3, 25, 48, 48) if tiled else (1, 3, 1, 16, 16)
    tile = ((1, 17, 32, 32), (8, 16, 16)) if tiled else ((1, 17, 16, 16), (8, 16, 16))
    for vae in (reference, actual):
        vae.get_enc_optimal_tiling = vae.get_dec_optimal_tiling = lambda shape, **kwargs: tile
    video = torch.randn(shape, device=device, dtype=dtype)
    with torch.no_grad():
        expected_posterior = reference.encode(video).latent_dist
        posterior = actual.encode(video).latent_dist
        torch.testing.assert_close(posterior.mean, expected_posterior.mean, atol=0, rtol=0)
        torch.testing.assert_close(posterior.logvar, expected_posterior.logvar, atol=0, rtol=0)
        expected = reference.decode(expected_posterior.mode()).sample
        decoded = actual.decode(posterior.mode()).sample
    assert decoded.shape == video.shape
    assert torch.isfinite(decoded).all()
    torch.testing.assert_close(decoded, expected, atol=0, rtol=0)
