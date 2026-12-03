# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real MiniMax video codec loading and its native FP32 projection boundaries."""

import copy

import pytest
import torch
from diffusers.models.autoencoders import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio

from fastgen.networks.MiniMaxH3.network import MiniMaxH3VAE
from tests.utils import RunIf


@pytest.fixture(scope="module")
def minimax_checkpoint(tmp_path_factory):
    """Local real weights, with active attention and nonzero register tokens."""
    root = tmp_path_factory.mktemp("minimax_precision")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1202)
        video = AutoencoderKLMiniMaxH3(
            latent_channels=4,
            block_out_channels=(8, 8, 8, 8, 8, 8),
            layers_per_block=1,
            spatial_downsample_factors=(2, 2, 2, 2, 1, 1),
            temporal_downsample_factors=(1, 2, 2, 1, 1, 1),
            norm_num_groups=4,
            decoder_num_layers=2,
            decoder_num_attention_heads=2,
            decoder_attention_head_dim=8,
            decoder_num_register_tokens=3,
            latents_mean=(0.125, -0.25, 0.0625, 0.0),
            latents_std=(0.75, 1.25, 0.5, 1.0),
        )
        with torch.no_grad():
            for block in video.decoder.transformer_blocks:
                block.scale1.fill_(0.2)
                block.scale2.fill_(0.3)
            values = torch.arange(video.decoder.register_tokens.numel()).float()
            video.decoder.register_tokens.copy_(values.sin().reshape_as(video.decoder.register_tokens) * 0.137)
        video.save_pretrained(root / "vae")
        audio = AutoencoderKLMiniMaxH3Audio(
            encoder_dim=2,
            latent_dim=8,
            latent_channels=2,
            num_attention_heads=2,
            encoder_rates=(2, 2),
            decoder_dim=16,
            decoder_rates=(2, 2),
            decoder_kernel_sizes=(4, 4),
            resblock_kernel_sizes=(3, 7),
            resblock_dilation_sizes=((1, 3), (1, 3)),
            latents_mean=(0.0, 0.0),
            latents_std=(1.0, 1.0),
        )
        audio.save_pretrained(root / "audio_vae")
    return root


@pytest.fixture(autouse=True)
def precise_test_math(monkeypatch):
    # The cancellation below distinguishes FP32 projection from FP16 weight
    # rounding; allowing TF32 would introduce a separate rounding policy.
    monkeypatch.setattr(torch.backends.cuda.matmul, "fp32_precision", "ieee")
    monkeypatch.setattr(torch.backends.cudnn.conv, "fp32_precision", "ieee")
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", True)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous_threads)


def load_minimax(checkpoint, tiled=False):
    wrapper = MiniMaxH3VAE(str(checkpoint), enable_tiling=tiled).eval()
    wrapper._set_precision(precision_model=torch.bfloat16)
    assert wrapper.precision_model == torch.float32
    if tiled:
        wrapper._video_vae.enable_tiling(
            tile_sample_min_height=32,
            tile_sample_min_width=32,
            tile_sample_min_overlap_height=16,
            tile_sample_min_overlap_width=16,
        )
    return wrapper


@pytest.mark.parametrize("projection", ["proj_in", "proj_out"])
@pytest.mark.parametrize(
    "device,dtype,autocast",
    [
        pytest.param("cpu", torch.float32, False, id="cpu-fp32"),
        pytest.param("cuda", torch.float32, False, marks=RunIf(min_gpus=1), id="cuda-fp32"),
        pytest.param("cuda", torch.float32, True, marks=RunIf(min_gpus=1), id="cuda-fp32-fp16-autocast"),
        pytest.param("cuda", torch.float16, True, marks=RunIf(min_gpus=1), id="cuda-fp16-fp16-autocast"),
    ],
)
def test_loaded_minimax_projection_preserves_native_cancellation(
    minimax_checkpoint, projection, device, dtype, autocast
):
    # Load through the real FastGen constructor, then copy the installed
    # projection. Its bound method must use the copied parameters.
    wrapper = load_minimax(minimax_checkpoint).to(device)
    layer = copy.deepcopy(getattr(wrapper._video_vae.decoder, projection))
    with torch.no_grad():
        layer.weight.zero_()
        layer.bias.zero_()
        layer.weight[0, 0] = 1.0 + 2.0**-12
        layer.weight[0, 1] = 1.0
        layer.weight[1, 0] = 1.0 + 2.0**-12
    value = torch.zeros(1, 1, layer.in_features, device=device, dtype=dtype)
    value[..., 0], value[..., 1] = 1.0, -1.0
    value.requires_grad_()
    with torch.autocast(device_type=device, dtype=torch.float16, enabled=autocast):
        output = layer(value)
    # Native FP32 GEMM retains 2^-12. Autocast-rounded FP16 weights give zero.
    expected = torch.zeros_like(output)
    expected[..., 0] = 2.0**-12
    # Native input projection rounds back to the incoming activation precision
    # before FP32 register concatenation; returning the raw FP32 GEMM is wrong too.
    expected[..., 1] = 1.0 if dtype == torch.float16 else 1.0 + 2.0**-12
    torch.testing.assert_close(output, expected, atol=0, rtol=0)
    assert output.dtype == (torch.float32 if projection == "proj_in" else dtype)
    output[..., 0].sum().backward()
    expected_input_grad = layer.weight[0].detach().to(dtype).reshape_as(value)
    torch.testing.assert_close(value.grad, expected_input_grad, atol=0, rtol=0)
    expected_weight_grad = torch.zeros_like(layer.weight)
    expected_weight_grad[0, 0], expected_weight_grad[0, 1] = 1.0, -1.0
    torch.testing.assert_close(layer.weight.grad, expected_weight_grad, atol=0, rtol=0)
    expected_bias_grad = torch.zeros_like(layer.bias)
    expected_bias_grad[0] = 1.0
    torch.testing.assert_close(layer.bias.grad, expected_bias_grad, atol=0, rtol=0)


def test_minimax_projection_installation_preserves_checkpoint_state(minimax_checkpoint):
    wrapper = load_minimax(minimax_checkpoint)
    # Real save/load remains compatible: no new parameter or buffer names.
    raw = AutoencoderKLMiniMaxH3.from_pretrained(minimax_checkpoint / "vae")
    assert wrapper._video_vae.state_dict().keys() == raw.state_dict().keys()
    for name, value in raw.state_dict().items():
        torch.testing.assert_close(wrapper._video_vae.state_dict()[name], value, atol=0, rtol=0)


@pytest.mark.parametrize("tiled", [False, True], ids=["untiled", "tiled"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=RunIf(min_gpus=1))])
def test_loaded_minimax_decode_preserves_native_precision_and_gradients(minimax_checkpoint, tiled, device):
    wrapper = load_minimax(minimax_checkpoint, tiled).to(device)
    decoder = wrapper._video_vae.decoder
    assert all(parameter.dtype == torch.float32 for parameter in wrapper.parameters())
    observed = {}
    handles = []

    def observe(name):
        def hook(module, inputs, output):
            assert torch.isfinite(inputs[0]).all() and torch.isfinite(output).all()
            observed.setdefault(name, []).append((inputs[0].dtype, output.dtype))

        return hook

    for name in ("proj_in", "transformer_blocks.0", "proj_out"):
        handles.append(decoder.get_submodule(name).register_forward_hook(observe(name)))
    latents = torch.linspace(-0.7, 0.9, 4 * 7 * 3 * 4, device=device).reshape(1, 4, 7, 3, 4).requires_grad_()
    try:
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            pixels = wrapper.decode(latents)
            assert pixels.shape == (1, 3, 22, 48, 64)
            assert pixels.dtype == torch.float32 and torch.isfinite(pixels).all()
            pixels.square().mean().backward()
    finally:
        for handle in handles:
            handle.remove()
    # Observe real neural floats before FastGen's output clamp, and the register
    # carrier entering attention. CUDA post-quantization runs under FP16 AMP.
    input_dtype = torch.float16 if device == "cuda" else torch.float32
    assert all(pair == (input_dtype, torch.float32) for pair in observed["proj_in"])
    assert all(pair == (torch.float32, torch.float32) for pair in observed["transformer_blocks.0"])
    assert all(pair == (torch.float32, torch.float32) for pair in observed["proj_out"])
    assert torch.isfinite(latents.grad).all() and latents.grad.abs().max() > 0
    gradients = {
        name: parameter.grad for name, parameter in wrapper._video_vae.named_parameters() if parameter.grad is not None
    }
    assert gradients and all(torch.isfinite(value).all() for value in gradients.values())
    for name in (
        "post_quant_conv.weight",
        "decoder.proj_in.weight",
        "decoder.proj_out.weight",
        "decoder.register_tokens",
        "decoder.transformer_blocks.0.attn.to_q.weight",
        "decoder.transformer_blocks.0.ff.net.0.proj.weight",
    ):
        assert gradients[name].abs().max() > 0, name
