# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parametric Trajectory Distillation (PTD).

The student takes one step per interval ("hop") of its student grid. From the
state ``x_k`` at the start of hop ``k``, one forward of that hop's expert
predicts a mean velocity ``h`` and ``K`` curvature coefficients ``c_j``, which
parameterize the student's path over the whole hop of signed length ``dt``::

    x(tau) = x_k + dt * (tau * h + sum_j b_j(tau) c_j),    b_j(tau) = tau (tau - 1) P_j(2 tau - 1)

with Legendre polynomials ``P_j``. The basis vanishes at both ends, so the hop
ends at ``x_k + dt * h`` for any coefficients: sampling uses ``h`` alone and the
curvature head is a training scaffold. The velocity along the path is
``h + sum_j b_j'(tau) c_j``.

Training reads the teacher twice per hop, at one time in each half of the hop
and at the corresponding points of the student's own path, and fits the
student's velocity profile to the two reads by least squares. Gradients follow
the exact mean/deviation split of that loss: ``h`` learns from the mean of the
reads and the coefficients from their deviations. On the last hop, ``h``
optionally regresses the mean velocity of a teacher Euler march from the
carried state instead (``loss_config.march_last_hop``).

Rollouts are data-free and lockstep: every rank trains the same hop in an
iteration, and the detached end of the hop is carried to the next iteration
(``CarryCallback``). ``student_sample_type="sde"`` replaces the noise of that
state at every transition but the last, in training and in sampling alike.

Handles both unimodal (plain tensor) and multimodal (dict-of-tensors) inputs.
"""

from __future__ import annotations

import bisect
import time
from typing import Any, Callable, Dict, TYPE_CHECKING

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, distribute_tensor

from fastgen.methods import FastGenModel
from fastgen.methods.backward_simulation import attach_trajectory_carry, resolve_trajectory_point
from fastgen.networks.lora_utils import SharedBaseTeacher
from fastgen.utils.guidance import predict_with_guidance
from fastgen.utils.tensor import expand_like
from fastgen.utils.tree_utils import (
    DICT_TYPES,
    TensorOrDict,
    detach,
    get_batch_size,
    get_device,
    per_modality,
    randn_like,
    to_dict,
)
import fastgen.utils.logging_utils as logger

if TYPE_CHECKING:
    from fastgen.configs.methods.config_ptd import ModelConfig
    from fastgen.networks.network import FastGenNetwork


def curve_basis(tau: torch.Tensor, dt: torch.Tensor, curve_terms: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The curvature basis at the hop fraction ``tau``, for ``curve_terms`` terms.

    Returns ``(offsets, slopes)``, each ``[batch, curve_terms]``: the position offsets ``dt * b_j(tau)`` and
    the velocity weights ``b_j'(tau)``.
    """
    x = 2.0 * tau - 1.0
    # Legendre polynomials and their derivatives by the three-term recurrence.
    legendre = [torch.ones_like(x), x]
    derivative = [torch.zeros_like(x), torch.ones_like(x)]
    for j in range(1, curve_terms - 1):
        legendre.append(((2 * j + 1) * x * legendre[j] - j * legendre[j - 1]) / (j + 1))
        derivative.append(((2 * j + 1) * (legendre[j] + x * derivative[j]) - j * derivative[j - 1]) / (j + 1))
    bump = tau * (tau - 1.0)
    offsets = torch.stack([dt * bump * legendre[j] for j in range(curve_terms)], dim=1)
    slopes = torch.stack([x * legendre[j] + 2.0 * bump * derivative[j] for j in range(curve_terms)], dim=1)
    return offsets, slopes


def _combine(weights: torch.Tensor, coefficients: torch.Tensor) -> torch.Tensor:
    """``sum_j weights[:, j] * coefficients[:, j]`` for ``[batch, K]`` weights and ``[batch, K, ...]`` coefficients."""
    weights = weights.view(*weights.shape, *([1] * (coefficients.dim() - 2))).to(coefficients.dtype)
    return (weights * coefficients).sum(dim=1)


def _to_loss_precision(x: torch.Tensor) -> torch.Tensor:
    """Losses are evaluated in at least float32."""
    return x.to(torch.promote_types(x.dtype, torch.float32))


def _write_parameter(parameter: torch.Tensor, value: torch.Tensor) -> None:
    """Write the full tensor ``value``, identical on every rank, into a parameter that FSDP2 may have sharded."""
    value = value.to(device=parameter.device, dtype=parameter.dtype)
    with torch.no_grad():
        if isinstance(parameter, DTensor):
            local = distribute_tensor(value, parameter.device_mesh, parameter.placements).to_local()
            parameter.to_local().copy_(local)
        else:
            parameter.copy_(value)


def _full_tensor(parameter: torch.Tensor) -> torch.Tensor:
    return parameter.full_tensor() if isinstance(parameter, DTensor) else parameter


def _all_reduce(tensor: torch.Tensor) -> None:
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(tensor)


class PTDModel(FastGenModel):
    """Parametric Trajectory Distillation of a network built with ``make_ptd``."""

    student_sample_types = ("ode", "sde")

    def __init__(self, config: ModelConfig):
        """
        Args:
            config (ModelConfig): The configuration for the PTD model
        """
        loss_config = config.loss_config
        if loss_config.march_steps <= 0:
            raise ValueError(f"march_steps must be positive, got {loss_config.march_steps}.")
        if loss_config.inner_steps < 0:
            raise ValueError(f"inner_steps must be non-negative, got {loss_config.inner_steps}.")
        if loss_config.inner_steps > 0 and loss_config.inner_lr <= 0:
            raise ValueError(f"inner_lr must be positive, got {loss_config.inner_lr}.")
        if loss_config.march_shift is not None and loss_config.march_shift <= 0:
            raise ValueError(f"march_shift must be positive or None, got {loss_config.march_shift}.")
        super().__init__(config)
        # Least-squares statistics of the curvature heads, collected per accumulation round and
        # consumed after the optimizer step; Adam moments of the inner loop per (hop, modality).
        self._inner_statistics: Dict[tuple[int, str | None], list[dict[str, Any]]] = {}
        self._inner_moments: Dict[tuple[int, str | None], dict[str, Any]] = {}
        self._march_logged = False

    def build_model(self):
        super().build_model()
        if not hasattr(self.net, "ptd_hops"):
            raise TypeError(f"{type(self).__name__} requires a PTD network (see make_ptd).")
        self.load_student_weights_and_ema()
        self.build_teacher()

    def build_teacher(self):
        # Without an explicit teacher, the student's trunk with the adapters off is the teacher.
        if self.config.teacher is None:
            logger.info("Building shared-base teacher (student net with adapters disabled)")
            self.teacher = SharedBaseTeacher(self.net)
            return
        super().build_teacher()

    # ------------------------------------------------------------------
    # Teacher
    # ------------------------------------------------------------------

    def _teacher_flow(self, x_t: TensorOrDict, t: torch.Tensor, condition: Any, neg_condition: Any) -> TensorOrDict:
        """Return one guided teacher flow in the state's dtype."""
        # ``skip_inactive=False`` keeps the set of forwards identical on every rank.
        return predict_with_guidance(
            self.teacher,
            x_t,
            t,
            guidance_cfg=self.config.guidance_cfg,
            condition=condition,
            neg_condition=neg_condition,
            skip_inactive=False,
            fwd_pred_type="flow",
        )

    def _march_nodes(self, t_start: torch.Tensor, t_end: torch.Tensor) -> torch.Tensor:
        """Teacher Euler nodes from ``t_start`` to ``t_end``, uniform under ``loss_config.march_shift``."""
        loss_config = self.config.loss_config
        scheduler = self.net.noise_scheduler
        scheduler = getattr(scheduler, "primary", scheduler)
        ends = torch.stack([t_start, t_end])
        shift = loss_config.march_shift
        if shift is not None:
            ends = scheduler.shift_t(ends, shift=1.0 / shift)
        nodes = torch.linspace(
            float(ends[0]), float(ends[1]), loss_config.march_steps + 1, dtype=ends.dtype, device=ends.device
        )
        if shift is not None:
            nodes = scheduler.shift_t(nodes, shift=shift)
        # The hop ends exactly on its student-grid nodes.
        nodes[0], nodes[-1] = t_start, t_end
        return nodes

    def _march_mean_velocity(
        self, state: TensorOrDict, t_start: torch.Tensor, t_end: torch.Tensor, condition: Any, neg_condition: Any
    ) -> TensorOrDict:
        """Mean velocity over the hop of a teacher Euler march from ``state``."""
        nodes = self._march_nodes(t_start, t_end)
        if not self._march_logged:
            self._march_logged = True
            logger.info(f"[PTD] teacher march over the nodes {[round(node, 4) for node in nodes.tolist()]}")
        batch_size = get_batch_size(state)
        scheduler = self.net.noise_scheduler
        end = state
        for t, t_next in zip(nodes[:-1], nodes[1:]):
            flow = self._teacher_flow(end, t.expand(batch_size), condition, neg_condition)
            end = scheduler.step(end, flow, t, t_next, pred_type="flow", sample_type="ode")
        hop_length = t_end - t_start
        return per_modality(
            lambda x_end, x_start: _to_loss_precision(x_end - x_start) / hop_length.to(torch.float32), end, state
        )

    # ------------------------------------------------------------------
    # Student
    # ------------------------------------------------------------------

    def _transition(
        self,
        net: FastGenNetwork,
        state: TensorOrDict,
        mean_velocity: TensorOrDict,
        t: torch.Tensor,
        t_next: torch.Tensor,
    ) -> TensorOrDict:
        """The state at ``t_next`` of a hop that starts at ``state`` with ``mean_velocity``.

        ``"ode"`` and the last hop take the Euler step on the shared time. ``"sde"`` keeps the hop's clean
        endpoint and draws the noise of the next node afresh. The clean endpoint is ``flow_to_x0`` of the mean
        velocity at the hop's start: the end of the hop's chord where a modality's noise level is the shared
        time, and the mean velocity read as the flow at the hop's start where its clock is warped.
        """
        if self.config.student_sample_type == "sde" and bool((t_next > 0).all()):
            scheduler = net.noise_scheduler
            x0 = scheduler.flow_to_x0(state, mean_velocity, t)
            return scheduler.forward_process(x0, randn_like(x0), t_next)
        return per_modality(
            lambda x, velocity: x + expand_like((t_next - t).to(x.dtype), x) * velocity.to(x.dtype),
            state,
            mean_velocity,
        )

    @staticmethod
    def _owning_hop(net: FastGenNetwork, step_index: int, num_steps: int) -> int:
        """The expert that owns the start of interval ``step_index`` of a ``num_steps``-step student grid.

        With one step per expert, that is the interval's own expert. On an anchored student grid, the
        intervals of another step count start on nodes of the base grid that the scheduler selects
        (``grid_kwargs.indices`` included), and the owner is the expert whose hop contains that node. An
        unanchored grid shares no nodes across step counts, so its intervals map to the experts in proportion.
        """
        hops = net.ptd_hops
        scheduler = net.noise_scheduler
        base_steps = scheduler.student_base_steps
        if num_steps == hops or base_steps is None or num_steps > base_steps:
            return step_index * hops // num_steps
        expert_nodes = scheduler.student_grid_indices(hops).tolist()
        start = int(scheduler.student_grid_indices(num_steps)[step_index])
        return bisect.bisect_right(expert_nodes, start) - 1

    def _advance_student_step(
        self,
        net: FastGenNetwork,
        state: TensorOrDict,
        step_index: int,
        student_grid: torch.Tensor,
        condition: Any = None,
    ) -> TensorOrDict:
        """Advance across ``student_grid[step_index:step_index + 2]`` with the hop expert that owns its start."""
        num_steps = len(student_grid) - 1
        if not isinstance(step_index, int) or not 0 <= step_index < num_steps:
            raise ValueError(f"step_index must be an int in [0, {num_steps - 1}], got {step_index!r}.")
        batch_size = get_batch_size(state)
        t = student_grid[step_index].expand(batch_size)
        t_next = student_grid[step_index + 1].expand(batch_size)
        mean_velocity = net(
            state,
            t,
            condition=condition,
            hop=self._owning_hop(net, step_index, num_steps),
            fwd_pred_type="flow",
        )
        return self._transition(net, state, mean_velocity, t, t_next)

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------

    def _compute_loss(
        self,
        state: TensorOrDict,
        hop: int,
        student_grid: torch.Tensor,
        condition: Any,
        neg_condition: Any,
    ) -> tuple[dict[str, torch.Tensor], TensorOrDict, TensorOrDict | None]:
        """Run the expert of ``hop`` once and return loss, x0 approximation, and the state at the next node."""
        loss_config = self.config.loss_config
        curve_terms = self.net.curve_terms
        batch_size = get_batch_size(state)
        device = get_device(state)
        num_hops = len(student_grid) - 1
        t_start = student_grid[hop].expand(batch_size)
        t_end = student_grid[hop + 1].expand(batch_size)
        hop_length = t_end - t_start
        march = loss_config.march_last_hop and hop == num_hops - 1
        inner_loop = loss_config.inner_steps > 0 and not march and torch.is_grad_enabled()
        if inner_loop:
            for projection in self._output_projections().values():
                projection.fan_chead.capture = True

        prediction = per_modality(
            _to_loss_precision, self.net(state, t_start, condition=condition, hop=hop, curve=True)
        )
        coefficients = per_modality(lambda p: p[:, :curve_terms], prediction)
        mean_velocity = per_modality(lambda p: p[:, curve_terms], prediction)

        with torch.no_grad():
            velocity_detached, coefficients_detached = detach(mean_velocity), detach(coefficients)
            if march:
                target = self._march_mean_velocity(state, t_start[0], t_end[0], condition, neg_condition)
            else:
                # One read time in each half of the hop, in random order, shared by the batch.
                tau = torch.rand(2, device=device, dtype=student_grid.dtype) * 0.5
                tau[1] += 0.5
                if torch.rand((), device=device) < 0.5:
                    tau = tau.flip(0)
                reads, slopes = [], []
                for read_tau in tau:
                    read_tau = read_tau.expand(batch_size)
                    offsets, read_slopes = curve_basis(read_tau, hop_length, curve_terms)
                    point = per_modality(
                        lambda x, velocity, coeffs: (
                            x
                            + expand_like((read_tau * hop_length).to(velocity.dtype), x) * velocity
                            + _combine(offsets, coeffs)
                        ).to(x.dtype),
                        state,
                        velocity_detached,
                        coefficients_detached,
                    )
                    read = self._teacher_flow(point, t_start + read_tau * hop_length, condition, neg_condition)
                    reads.append(per_modality(_to_loss_precision, read))
                    slopes.append(read_slopes)
                target = per_modality(lambda first, second: 0.5 * (first + second), *reads)
                mean_slopes = 0.5 * (slopes[0] + slopes[1])

        if march:
            # Last hop: the mean velocity regresses the marched one; no curvature target.
            loss = per_modality(torch.nn.functional.mse_loss, mean_velocity, target)
        else:
            if inner_loop:
                self._collect_inner_statistics(hop, coefficients, reads, [s - mean_slopes for s in slopes])

            # Mean/deviation split of the two-read least-squares loss: the same value, with the mean equation
            # routed to the mean velocity and the deviation equation to the coefficients.
            def least_squares(velocity, coeffs, mean_read, first, second):
                mean_curve = _combine(mean_slopes, coeffs)
                mean_term = (velocity + mean_curve.detach() - mean_read).pow(2).mean()
                deviation_term = sum(
                    (_combine(read_slopes, coeffs) - mean_curve - (read - mean_read)).pow(2).mean()
                    for read_slopes, read in zip(slopes, (first, second))
                )
                return mean_term + 0.5 * deviation_term

            loss = per_modality(least_squares, mean_velocity, coefficients, target, *reads)

        with torch.no_grad():
            metrics = to_dict(
                per_modality(torch.nn.functional.mse_loss, velocity_detached, target), suffix=f"hop{hop}_h_loss"
            )
            if not march:
                # How much of the teacher's velocity change between the two reads the coefficients explain.
                def explained(coeffs, first, second):
                    change = second - first
                    residual = _combine(slopes[1] - slopes[0], coeffs) - change
                    return 1.0 - residual.pow(2).sum() / change.pow(2).sum().clamp(min=1e-12)

                metrics.update(
                    to_dict(per_modality(explained, coefficients_detached, *reads), suffix=f"hop{hop}_curve_expl")
                )

        if loss_config.modality_lossnorm and isinstance(loss, DICT_TYPES):
            # Each modality's loss divided by its own detached value: the gradient of the sum of log-losses.
            loss = {key: value / (value.detach() + 1e-12) for key, value in loss.items()}
        loss_map = {"total_loss": sum(to_dict(loss).values()), **metrics}

        with torch.no_grad():
            x0_approx = self.net.noise_scheduler.flow_to_x0(state, velocity_detached, t_start)
            next_state = None
            if hop + 1 < num_hops:
                next_state = self._transition(self.net, state, velocity_detached, t_start, t_end)
        return loss_map, x0_approx, next_state

    # ------------------------------------------------------------------
    # Curvature-head inner loop
    # ------------------------------------------------------------------

    def _output_projections(self) -> Dict[str | None, Any]:
        """The output projections by modality; the sole key is ``None`` for a unimodal network."""
        projections = self.net.ptd_output_projections
        return dict(projections) if isinstance(projections, DICT_TYPES) else {None: projections}

    def _collect_inner_statistics(
        self, hop: int, coefficients: TensorOrDict, reads: list[TensorOrDict], slopes: list[torch.Tensor]
    ) -> None:
        """Accumulate the normal equations of the curvature heads for the deviation equation of this batch.

        The heads are linear, so their least-squares problem is determined by ``S = sum z z^T`` over the head
        inputs ``z = [features; 1]`` (the features alone for a head without a bias) and ``B = sum z b^T`` with
        the per-token targets ``b``: the read
        deviations mapped back to the head's output layout through the network's linear unpatchify, which
        autograd provides. ``slopes`` are the centred velocity weights of the reads, ``[batch, K]`` each.
        """
        curve_terms = self.net.curve_terms
        weights = torch.stack([s[0].detach() for s in slopes])  # [reads, K]: the read times are batch-uniform
        gram = (weights.T @ weights).float()
        for key, projection in self._output_projections().items():
            head = projection.fan_chead
            coeffs = coefficients if key is None else coefficients[key]
            features, output = head.captured
            head.capture, head.captured = False, None
            with torch.no_grad():
                modality_reads = [(read if key is None else read[key]).float() for read in reads]
                mean_read = sum(modality_reads) / len(modality_reads)
                target = 0.0
                energy = 0.0
                for read_weights, read in zip(weights, modality_reads):
                    deviation = (read - mean_read).unsqueeze(1)
                    energy += float(deviation.pow(2).sum())
                    target = (
                        target + read_weights.float().view(1, curve_terms, *([1] * (deviation.dim() - 2))) * deviation
                    )
            # Token selection and output scale of the unpatchify, then the per-token targets in the head layout.
            selection = torch.autograd.grad(coeffs.sum(), output, retain_graph=True)[0]
            head_target = torch.autograd.grad((coeffs.float() * target).sum(), output, retain_graph=True)[0]
            with torch.no_grad():
                width = output.shape[-1]
                selection = selection.reshape(-1, width).float()
                rows = (selection.abs().sum(dim=-1) > 0).nonzero(as_tuple=False).squeeze(1)
                selected = selection[rows]
                scale = float(selected.mean()) if selected.numel() else 1.0
                if selected.numel() and float((selected - scale).abs().max()) > 1e-3 * abs(scale):
                    raise RuntimeError(
                        "The curvature-head inner loop requires the head-to-output map to be a scaled permutation."
                    )
                features = features.reshape(-1, features.shape[-1])
                head_target = head_target.reshape(-1, width)
                has_bias = head.heads[hop].bias is not None
                dim = features.shape[-1] + int(has_bias)
                normal = torch.zeros(dim, dim, device=features.device, dtype=torch.float32)
                moment = torch.zeros(dim, width, device=features.device, dtype=torch.float32)
                # Chunked, so the selected rows are never materialized at once. The sums need IEEE float32
                # matmuls, the default of ``trainer.tf32_matmul``.
                for chunk in rows.split(4096):
                    z = features.index_select(0, chunk).float()
                    if has_bias:
                        z = torch.cat([z, z.new_ones(z.shape[0], 1)], dim=1)
                    normal.addmm_(z.T, z)
                    moment.addmm_(z.T, head_target.index_select(0, chunk).float())
                self._inner_statistics.setdefault((hop, key), []).append(
                    {
                        "normal": normal.cpu(),
                        "moment": moment.cpu(),
                        "gram": gram.cpu(),
                        "count": float(rows.numel()),
                        "energy": energy,
                        "scale": scale,
                    }
                )

    def _inner_loop_step(self, iteration: int) -> None:
        """Take ``inner_steps`` Adam steps on the curvature head of the trained hop alone.

        The objective is the deviation equation of the whole batch: all accumulation rounds and, through an
        all-reduce of every gradient, all ranks. Every rank applies the identical update and writes its own
        shard. The Adam moments persist per (hop, modality); ``InnerLoopCallback`` checkpoints them, so a
        resumed run continues the inner loop instead of restarting it.
        """
        statistics, self._inner_statistics = self._inner_statistics, {}
        loss_config = self.config.loss_config
        beta1, beta2, eps = 0.9, 0.99, 1e-8
        projections = self._output_projections()
        start = time.time()
        for (hop, key), rounds in sorted(statistics.items(), key=lambda item: (item[0][0], str(item[0][1]))):
            normals = [r["normal"].to(self.device) for r in rounds]
            moments = [r["moment"].to(self.device) for r in rounds]
            grams = [r["gram"].to(self.device) for r in rounds]
            scales = [r["scale"] for r in rounds]
            totals = torch.tensor(
                [sum(r["count"] for r in rounds), sum(r["energy"] for r in rounds)],
                dtype=torch.float64,
                device=self.device,
            )
            _all_reduce(totals)
            count, energy = float(totals[0]), float(totals[1])

            linear = projections[key].fan_chead.heads[hop]
            # FSDP may keep the shards on the CPU; the update itself runs on the method's device.
            weight = _full_tensor(linear.weight).detach().to(self.device, torch.float32)
            if linear.bias is not None:
                bias = _full_tensor(linear.bias).detach().to(self.device, torch.float32)
                weight = torch.cat([weight, bias.unsqueeze(1)], dim=1)
            else:
                weight = weight.clone()
            rows, dim = weight.shape
            # The head's rows read (patch, K, C), see ``PTDOutputProj``; the read weights couple the K axis.
            layout = (projections[key].patch_factor, grams[0].shape[0], -1, dim)

            def residual(w: torch.Tensor) -> float:
                """Deviation-equation residual of the whole batch at ``w``, for the log."""
                terms = torch.zeros(2, dtype=torch.float64, device=self.device)
                for normal, moment, gram, scale in zip(normals, moments, grams, scales):
                    quadratic = torch.einsum("pjci,pkci->jk", (w @ normal).view(layout), w.view(layout))
                    terms[0] += scale * scale * (gram * quadratic).sum()
                    terms[1] += 2.0 * (w * moment.T).sum()
                _all_reduce(terms)
                return float(terms[0] - terms[1]) + energy

            state = self._inner_moments.setdefault(
                (hop, key), {"m": torch.zeros(rows, dim), "v": torch.zeros(rows, dim), "t": 0}
            )
            first, second = state["m"].to(self.device), state["v"].to(self.device)
            residual_before, initial = residual(weight), weight.clone()
            for _ in range(loss_config.inner_steps):
                gradient = torch.zeros_like(weight)
                for normal, moment, gram, scale in zip(normals, moments, grams, scales):
                    coupled = torch.einsum("jk,pkci->pjci", gram, (weight @ normal).view(layout))
                    gradient += 2.0 * scale * scale * coupled.reshape(rows, dim)
                    gradient -= 2.0 * moment.T
                _all_reduce(gradient)
                gradient /= max(count, 1.0)
                state["t"] += 1
                first.mul_(beta1).add_(gradient, alpha=1.0 - beta1)
                second.mul_(beta2).addcmul_(gradient, gradient, value=1.0 - beta2)
                first_hat = first / (1.0 - beta1 ** state["t"])
                second_hat = second / (1.0 - beta2 ** state["t"])
                weight -= loss_config.inner_lr * first_hat / (second_hat.sqrt() + eps)
            state["m"], state["v"] = first.cpu(), second.cpu()
            residual_after = residual(weight)

            if linear.bias is not None:
                _write_parameter(linear.weight, weight[:, :-1].contiguous())
                _write_parameter(linear.bias, weight[:, -1].contiguous())
            else:
                _write_parameter(linear.weight, weight)
            logger.info(
                f"[PTD] iteration {iteration} hop {hop}{'' if key is None else ' ' + key}: curvature-head inner loop, "
                f"deviation R2 {1.0 - residual_before / max(energy, 1e-30):+.4f} -> "
                f"{1.0 - residual_after / max(energy, 1e-30):+.4f}, "
                f"update rms {float((weight - initial).pow(2).mean().sqrt()):.3e} ({time.time() - start:.1f}s)"
            )

    def inner_loop_state(self) -> dict[str, dict[str, Any]]:
        """The Adam moments of the inner loop by ``"<hop>:<modality>"``, for a checkpoint."""
        return {
            f"{hop}:{'' if key is None else key}": {"m": state["m"].clone(), "v": state["v"].clone(), "t": state["t"]}
            for (hop, key), state in self._inner_moments.items()
        }

    def load_inner_loop_state(self, state: dict[str, dict[str, Any]]) -> None:
        """Restore the Adam moments returned by ``inner_loop_state``."""
        self._inner_moments = {}
        for name, moments in state.items():
            hop, _, key = name.partition(":")
            self._inner_moments[(int(hop), key or None)] = {
                "m": moments["m"].clone(),
                "v": moments["v"].clone(),
                "t": int(moments["t"]),
            }

    def optimizers_schedulers_step(self, iteration: int) -> None:
        super().optimizers_schedulers_step(iteration)
        if self._inner_statistics:
            self._inner_loop_step(iteration)

    # ------------------------------------------------------------------
    # Train step
    # ------------------------------------------------------------------

    def single_train_step(
        self, data: Dict[str, Any], iteration: int
    ) -> tuple[dict[str, torch.Tensor], dict[str, TensorOrDict | Callable]]:
        """
        Single training step for PTD model

        Args:
            data (Dict[str, Any]): Data dict for the current iteration.
            iteration (int): Current training iteration

        Returns:
            loss_map (dict[str, torch.Tensor]): Dictionary containing the loss values
            outputs (dict[str, torch.Tensor]): Dictionary containing the network output

        """
        condition = data.get("condition")
        neg_condition = data.get("neg_condition")
        batch_size = self._batch_size(data)
        # One expert per interval: training always uses the grid with ``ptd_hops`` intervals.
        num_hops = self.net.ptd_hops
        student_grid = self.net.noise_scheduler.student_grid(num_hops, device=self.device)

        # Lockstep rollout: every rank sits on the same hop, which a fresh trajectory reaches by
        # walking the earlier hops without gradients.
        state, hop = resolve_trajectory_point(
            data,
            net=self.net,
            student_grid=student_grid,
            input_shape=self.input_shape,
            batch_size=batch_size,
            dtype=self.precision,
            condition=condition,
            advance_step=self._advance_student_step,
            iteration=iteration,
            update_period=1,
            owner="PTD",
            advance_empty=torch.is_grad_enabled(),
            advance_type="synced",
        )

        loss_map, x0_approx, next_state = self._compute_loss(state, hop, student_grid, condition, neg_condition)
        loss_map["hop"] = torch.tensor(float(hop), device=self.device)

        outputs = self._get_outputs(x0_approx, condition=condition, neg_condition=neg_condition)
        attach_trajectory_carry(
            outputs,
            data,
            current_step=hop,
            num_steps=num_hops,
            next_state=next_state,
            advance_type="synced",
        )
        return loss_map, outputs
