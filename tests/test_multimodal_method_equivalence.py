# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent modality equivalence for the consistency and paired-trajectory methods."""

from copy import deepcopy

import pytest
import torch

import fastgen.methods.trajectory_matching.CM as cm_module
from fastgen.configs.methods.config_cm import ModelConfig as CMConfig
from fastgen.configs.methods.config_tcm import ModelConfig as TCMConfig
from fastgen.methods import CMModel, KDModel, TCMModel
from fastgen.methods.trajectory_matching.CM import ode_solver
from fastgen.methods.trajectory_matching.TCM import TCMPrecond
from fastgen.networks.noise_schedule import StudentGridConfig
from fastgen.utils.tree_utils import cast_like
from tests.test_multimodal import (
    _IndependentX0Network,
    _base_model_state,
    _deterministic_noise_like,
    _diverse_schedule_configs,
    _guidance_config,
    _method_batch,
)


class _IndependentNetwork(_IndependentX0Network):
    """The shared FP64 fixture with the output-dtype contract needed for low-precision guidance."""

    def forward(self, x_t, t, output_dtype="same", **kwargs):
        prediction = super().forward(x_t, t, **kwargs)
        return cast_like(prediction, x_t, output_dtype)


@pytest.fixture(params=[("cpu", torch.float64), ("cuda", torch.float32), ("cuda", torch.bfloat16)])
def runtime(request):
    device, dtype = request.param
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA equivalence is run on allocated compute nodes")
    return torch.device(device), dtype


def _model(kind, modality, runtime, use_cd=False, weighting="default", boundary_prob=0.5, steps=2):
    device, dtype = runtime
    config = TCMConfig() if kind == "tcm" else CMConfig()
    config.sample_t_cfg.time_dist_type = "uniform"
    config.sample_t_cfg.min_t, config.sample_t_cfg.max_t = 0.4, 0.8
    config.loss_config.use_cd = use_cd
    config.loss_config.weighting_ct_loss = weighting
    config.guidance_cfg = _guidance_config(modality)
    configs = _diverse_schedule_configs()
    # Use a non-divisible base/student grid and distinct EDM, shifted-RF and trig schedules.
    sampling = StudentGridConfig(steps=steps, grid_type="explicit", grid_kwargs={"timesteps": [0.9, 0.6, 0.25, 0.0]})
    for schedule in configs.values():
        schedule["student_grid_cfg"] = deepcopy(sampling)
    cls = {"cm": CMModel, "tcm": TCMModel, "kd": KDModel}[kind]
    model = object.__new__(cls)
    torch.nn.Module.__init__(model)
    _base_model_state(model, config, _IndependentNetwork(configs, modality=modality))
    model.device, model.precision = device, dtype
    model.sample_t_cfg, model.loss_config = config.sample_t_cfg, config.loss_config
    model.ratio = 0.95 if kind == "tcm" else 0.85
    model.teacher = _IndependentNetwork(configs, modality=modality, role_offset=0.08).requires_grad_(False)
    if kind == "tcm":
        config.transition_t, config.boundary_prob, config.w_boundary = 0.4, boundary_prob, 0.3
        model.cm_teacher = deepcopy(model.net).requires_grad_(False)
        model.net_tcm = TCMPrecond(model.cm_teacher, model.net, config.transition_t)
    model.to(device=device, dtype=dtype)
    # Logging and reward hooks are irrelevant to this arithmetic comparison.
    model._get_outputs = lambda prediction, **kwargs: {"prediction": prediction}
    model.apply_reward = lambda prediction, data, losses: losses
    return model


def _real(runtime):
    device, dtype = runtime
    # Different ranks and element counts catch accidental shared dimensional reductions.
    shapes = {"image": (2, 2, 2, 2), "audio": (2, 3, 2), "depth": (2, 2)}
    return {
        key: torch.linspace(-0.8, 1.1, torch.Size(shape).numel(), device=device, dtype=dtype).reshape(shape)
        for key, shape in shapes.items()
    }


def _compare_step(kind, runtime, monkeypatch, source=None, **kwargs):
    monkeypatch.setattr(cm_module, "randn_like", _deterministic_noise_like)
    real = _real(runtime)
    joint = _model(kind, None, runtime, **kwargs)
    references = {key: _model(kind, key, runtime, **kwargs) for key in real}
    data = _method_batch(real)
    if source == "noise":
        data["noise"] = _deterministic_noise_like(real)
    elif source == "path":
        data["path"] = {key: torch.stack([value + 0.2 * i for i in range(3)], dim=1) for key, value in real.items()}
    torch.manual_seed(730)
    joint_losses, joint_outputs = joint.single_train_step(data, 0)
    joint_losses["total_loss"].backward()
    total = 0
    for key, reference in references.items():
        batch = {name: value[key] if isinstance(value, dict) else value for name, value in data.items()}
        torch.manual_seed(730)
        losses, outputs = reference.single_train_step(batch, 0)
        losses["total_loss"].backward()
        for name, value in losses.items():
            if name != "total_loss":
                torch.testing.assert_close(joint_losses[f"{key}_{name}"], value, rtol=0, atol=0)
        torch.testing.assert_close(joint_outputs["prediction"][key], outputs["prediction"], rtol=0, atol=0)
        total = total + losses["total_loss"]
        for name, parameter in joint.net.heads[key].named_parameters():
            expected = dict(reference.net.heads[key].named_parameters())[name]
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
            assert parameter.grad.abs().sum() > 0
            torch.testing.assert_close(parameter.grad, expected.grad, rtol=0, atol=0)
        assert all(parameter.grad is None for parameter in reference.teacher.parameters())
        if kind == "tcm":
            assert all(parameter.grad is None for parameter in reference.cm_teacher.parameters())
    # TCM sums regular/boundary contributions before applying the boundary weight, so the
    # total can differ by a final rounding bit from summing separately weighted modality totals.
    torch.testing.assert_close(joint_losses["total_loss"], total, rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize("use_cd", [False, True], ids=["CT", "CD"])
@pytest.mark.parametrize("weighting", ["default", "c_out", "c_out_sq", "sigma_sq", "sqrt", "one"])
def test_cm_independent_modality_losses_and_gradients(runtime, monkeypatch, use_cd, weighting):
    _compare_step("cm", runtime, monkeypatch, use_cd=use_cd, weighting=weighting)


@pytest.mark.parametrize("use_cd", [False, True], ids=["CT", "CD"])
@pytest.mark.parametrize("boundary_prob", [0.0, 0.5, 1.0])
def test_tcm_independent_modality_losses_and_gradients(runtime, monkeypatch, use_cd, boundary_prob):
    _compare_step("tcm", runtime, monkeypatch, use_cd=use_cd, boundary_prob=boundary_prob)


@pytest.mark.parametrize(("source", "steps"), [("noise", 1), ("path", 1), ("path", 2)])
def test_kd_independent_modality_losses_and_gradients(runtime, monkeypatch, source, steps):
    _compare_step("kd", runtime, monkeypatch, source=source, steps=steps)


@pytest.mark.parametrize("pred_type", ["x0", "eps", "flow"])
def test_guided_cd_trajectory_matches_independent_modalities(runtime, pred_type):
    joint = _model("cm", None, runtime)
    real = _real(runtime)
    references = {key: _model("cm", key, runtime) for key in real}
    t_init = torch.tensor(0.9, device=runtime[0], dtype=torch.float64)
    state = joint.net.noise_scheduler.latents(_deterministic_noise_like(real), t_init=t_init)
    isolated = {key: value.clone() for key, value in state.items()}
    data = _method_batch(real)
    grid = torch.tensor([0.9, 0.6, 0.25, 0.0], device=runtime[0], dtype=torch.float64)
    for start, end in zip(grid[:-1], grid[1:]):
        t, r = start.expand(2), end.expand(2)
        args = dict(
            t=t, t_next=r, condition=data["condition"], neg_condition=data["neg_condition"], pred_type=pred_type
        )
        state = ode_solver(joint.net, state, guidance_cfg=joint.config.guidance_cfg, **args)
        for key, reference in references.items():
            isolated[key] = ode_solver(reference.net, isolated[key], guidance_cfg=reference.config.guidance_cfg, **args)
            torch.testing.assert_close(state[key], isolated[key], rtol=0, atol=0)
