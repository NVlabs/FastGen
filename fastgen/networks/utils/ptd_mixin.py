# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parametric Trajectory Distillation (PTD) network wrapper.

``make_ptd`` turns a rectified-flow ``FastGenNetwork`` whose final output layer
is an ``nn.Linear`` into a PTD student; a small ``PTDSpec`` supplies the
architecture-specific details (which ``nn.Linear`` layers get an adapter, where
the output projection lives and how its features are laid out)::

    WanPTD = make_ptd(
        Wan,
        PTDSpec(
            final_linear="transformer.proj_out",
            channel_layout="patch_major",
            out_channels_path="transformer.config.out_channels",
            lora_roots=("transformer.blocks",),
            lora_targets=("to_q", "to_k", "to_v", "to_out.0", "ffn.net.0.proj", "ffn.net.2"),
        ),
        module=__name__,
    )
    net = WanPTD(student_grid_cfg=..., model_id_or_local_path=...)

A PTD student takes one step per interval ("hop") of its student grid and owns
one adapter set per hop on a frozen trunk:

* ``HopLoRALinear``: a frozen ``nn.Linear`` plus one LoRA pair per hop.
* ``PTDOutputProj``: replaces an output projection. A per-hop LoRA on the frozen
  projection predicts the hop's mean velocity ``h``; a zero-initialized per-hop
  head predicts ``curve_terms`` curvature coefficients, read only in training.

All of them read the active hop from one ``HopRef`` that ``forward(hop=...)``
sets. With the adapters disabled (``adapters_disabled``) the network is the
unmodified base model, so the same trunk serves as the teacher through
``SharedBaseTeacher``. Adapter state keeps one layout for every architecture
(``lora_A.<hop>``, ``lora_B.<hop>``, ``fan_chead.heads.<hop>``), which is also
the layout of the checkpoints released with the paper.
"""

import contextlib
from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple, Union

import torch
from torch import nn

from fastgen.networks.network import FastGenNetwork
from fastgen.networks.utils.pdd_mixin import CHANNEL_LAYOUTS
from fastgen.utils.basic_utils import nested_get, nested_set
from fastgen.utils.module import module_state_names
from fastgen.utils.tree_utils import per_modality
import fastgen.utils.logging_utils as logger


class HopRef:
    """Routing state shared by every hop module of one network."""

    def __init__(self, num_hops: int):
        self.num_hops = num_hops
        # Active hop expert.
        self.hop = 0
        # Training read: curvature coefficients and mean velocity; otherwise the mean velocity alone.
        self.curve = False
        # False selects the base model: adapters off and the original output projections.
        self.enabled = True


def _link_idle(parameters: Sequence[torch.Tensor], reference: torch.Tensor) -> torch.Tensor:
    """A zero in *reference*'s dtype that depends on *parameters*, so autograd reports an exactly-zero
    gradient for them."""
    idle = reference.new_zeros(())
    for parameter in parameters:
        idle = idle + parameter.sum() * 0.0
    return idle.to(reference.dtype)


def _adopt_base_keys(state_dict: Dict[str, Any], prefix: str, base: str) -> None:
    """Move the ``weight`` / ``bias`` that the un-wrapped ``nn.Linear`` has under *prefix* to the frozen base
    layer at ``prefix + base``, so a checkpoint of the base network loads into its PTD variant."""
    for name in ("weight", "bias"):
        if prefix + name in state_dict and prefix + base + name not in state_dict:
            state_dict[prefix + base + name] = state_dict.pop(prefix + name)


class HopLoRALinear(nn.Module):
    """A frozen ``nn.Linear`` with one LoRA pair per hop: ``y = W x + b + B_hop A_hop x``.

    ``A`` is drawn from ``N(0, 1 / rank^2)`` and ``B`` starts at zero, so every hop starts as the base layer.
    With ``link_idle_hops``, the pairs of the other hops stay in the autograd graph with an exactly-zero
    gradient, so a momentum optimizer keeps moving them between their visits.
    """

    def __init__(self, base: nn.Linear, rank: int, hop_ref: HopRef, link_idle_hops: bool = True):
        super().__init__()
        self.base = base
        self.hop_ref = hop_ref
        self.link_idle_hops = link_idle_hops
        factory = dict(dtype=base.weight.dtype, device=base.weight.device)
        self.lora_A = nn.ModuleList(
            nn.Linear(base.in_features, rank, bias=False, **factory) for _ in range(hop_ref.num_hops)
        )
        self.lora_B = nn.ModuleList(
            nn.Linear(rank, base.out_features, bias=False, **factory) for _ in range(hop_ref.num_hops)
        )
        # Meta tensors receive rank 0's values during preparation.
        if not base.weight.is_meta:
            for lora_a, lora_b in zip(self.lora_A, self.lora_B):
                nn.init.normal_(lora_a.weight, std=1.0 / rank)
                nn.init.zeros_(lora_b.weight)

    # Callers that read the wrapped layer's attributes see the frozen base.
    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return self.base.bias

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        """Load the un-wrapped layer of a base checkpoint into the frozen base; leave a PTD checkpoint unchanged."""
        _adopt_base_keys(state_dict, prefix, "base.")
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        ref = self.hop_ref
        if not ref.enabled:
            return y
        lora_a, lora_b = self.lora_A[ref.hop], self.lora_B[ref.hop]
        y = y + lora_b(lora_a(x.to(lora_a.weight.dtype))).to(y.dtype)
        if not self.link_idle_hops:
            return y
        idle = [
            pair[hop].weight for hop in range(ref.num_hops) if hop != ref.hop for pair in (self.lora_A, self.lora_B)
        ]
        return y + _link_idle(idle, y)


class HopCurveHead(nn.Module):
    """One zero-initialized linear head per hop, mapping the final features to the curvature coefficients.

    With ``capture`` set, the head keeps its last input and output so that the method can build the
    least-squares statistics of the curvature-head inner loop without another forward pass.
    """

    def __init__(self, base: nn.Linear, curve_terms: int, hop_ref: HopRef, link_idle_hops: bool = True):
        super().__init__()
        self.hop_ref = hop_ref
        self.link_idle_hops = link_idle_hops
        self.capture = False
        self.captured: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self.heads = nn.ModuleList(
            nn.Linear(
                base.in_features,
                base.out_features * curve_terms,
                bias=base.bias is not None,
                dtype=base.weight.dtype,
                device=base.weight.device,
            )
            for _ in range(hop_ref.num_hops)
        )
        if not base.weight.is_meta:
            for head in self.heads:
                nn.init.zeros_(head.weight)
                if head.bias is not None:
                    nn.init.zeros_(head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ref = self.hop_ref
        y = self.heads[ref.hop](x)
        if self.capture:
            self.captured = (x.detach(), y)
        if not self.link_idle_hops:
            return y
        idle = [
            parameter for hop in range(ref.num_hops) if hop != ref.hop for parameter in self.heads[hop].parameters()
        ]
        return y + _link_idle(idle, y)


class PTDOutputProj(nn.Module):
    """Output projection of a PTD student.

    ``main`` is the frozen projection with a per-hop LoRA of full rank, i.e. an exact dense per-hop delta, and
    predicts the mean velocity ``h`` of the hop. ``fan_chead`` predicts the curvature coefficients; the name
    is the one in the released checkpoints. The head axis is inserted immediately before the channel axis, as
    for PDD (``CHANNEL_LAYOUTS``), so the unpatchified channel axis of the training read is
    ``(curve_terms + 1, C)``: the coefficients, then ``h``.
    """

    def __init__(
        self,
        base: nn.Linear,
        hop_ref: HopRef,
        curve_terms: int,
        patch_factor: int,
        channel_layout: str,
        link_idle_hops: bool = True,
    ):
        super().__init__()
        self.hop_ref = hop_ref
        self.curve_terms = curve_terms
        self.patch_factor = patch_factor
        self.channel_layout = channel_layout
        self.main = HopLoRALinear(base, base.out_features, hop_ref, link_idle_hops)
        self.fan_chead = HopCurveHead(base, curve_terms, hop_ref, link_idle_hops)

    @property
    def weight(self) -> torch.Tensor:
        return self.main.weight

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return self.main.bias

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        """Load the un-wrapped projection of a base checkpoint into the frozen base; leave a PTD checkpoint
        unchanged."""
        _adopt_base_keys(state_dict, prefix, "main.base.")
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ref = self.hop_ref
        if not (ref.enabled and ref.curve):
            return self.main(x)
        terms = self.curve_terms
        if self.channel_layout == "channel_major":
            mean_velocity = self.main(x).unsqueeze(-2)
            coefficients = self.fan_chead(x).unflatten(-1, (terms, -1))
            return torch.cat([coefficients, mean_velocity], dim=-2).flatten(-2)
        mean_velocity = self.main(x).unflatten(-1, (self.patch_factor, 1, -1))
        coefficients = self.fan_chead(x).unflatten(-1, (self.patch_factor, terms, -1))
        return torch.cat([coefficients, mean_velocity], dim=-2).flatten(-3)


@dataclass
class PTDSpec:
    """Per-architecture description of the layers PTD adapts.

    ``final_linear``, ``channel_layout`` and ``out_channels_path`` have the meaning of the ``PDDSpec`` fields
    of the same name and likewise accept one value or a ``{modality: value}`` mapping.

    Args:
        final_linear: Dotted path to the final ``nn.Linear`` from the network instance, or
            ``{modality: path}`` for a multimodal network.
        channel_layout: ``"patch_major"`` or ``"channel_major"``.
        lora_roots: Dotted paths to the modules searched for LoRA targets.
        lora_targets: Suffixes of the qualified names, relative to a root, of the ``nn.Linear`` layers that
            get a per-hop LoRA.
        out_channels_path: Dotted path to the latent channel count; required for ``"patch_major"``.
    """

    final_linear: Union[str, Mapping[str, str]]
    channel_layout: Union[str, Mapping[str, str]]
    lora_roots: Tuple[str, ...]
    lora_targets: Tuple[str, ...]
    out_channels_path: Optional[Union[str, Mapping[str, str]]] = None

    def __post_init__(self):
        for key in self.final_linears:
            layout = self.resolve(self.channel_layout, key)
            if layout not in CHANNEL_LAYOUTS:
                raise ValueError(
                    f"channel_layout must be one of {CHANNEL_LAYOUTS}, got {layout!r}"
                    + (f" for modality {key!r}" if key is not None else "")
                )
            if layout == "patch_major" and self.resolve(self.out_channels_path, key) is None:
                raise ValueError("patch_major layout needs out_channels_path")

    @property
    def final_linears(self) -> Dict[Optional[str], str]:
        """``{modality: path}``; the sole key is ``None`` for a unimodal spec."""
        if isinstance(self.final_linear, str):
            return {None: self.final_linear}
        return dict(self.final_linear)

    @staticmethod
    def resolve(value: Any, key: Optional[str]) -> Any:
        """Read a per-modality spec field for *key*, or broadcast a single value."""
        if key is not None and isinstance(value, Mapping):
            return value.get(key)
        return value


def _wrap_linears(root: nn.Module, targets: Sequence[str], wrap: Callable[[nn.Linear], nn.Module]) -> int:
    """Replace every ``nn.Linear`` under *root* whose qualified name ends with one of *targets*."""
    num_wrapped = 0
    for name, module in list(root.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if not any(name == target or name.endswith(f".{target}") for target in targets):
            continue
        nested_set(root, name, wrap(module), separator=".")
        num_wrapped += 1
    return num_wrapped


class PTDMixin:
    """Mixin that turns a rectified-flow ``FastGenNetwork`` into a PTD student.

    Combine with a base network via ``make_ptd``. The student has one hop expert per interval of its
    default student grid. Only the adapters and the curvature heads train; the trunk stays the base model
    and, with the adapters disabled, is the teacher.
    """

    # Set by ``make_ptd``; may also be passed as ``ptd_spec=`` to ``__init__``.
    PTD_SPEC: Optional[PTDSpec] = None

    # Attribute overrides applied around teacher calls (``SharedBaseTeacher``); PTD needs none.
    base_model_overrides: Optional[Dict[str, Any]] = None

    def __init__(
        self,
        *args,
        lora_rank: int = 128,
        curve_terms: int = 8,
        link_idle_hops: bool = True,
        ptd_spec: Optional[PTDSpec] = None,
        **kwargs,
    ):
        """Build the base network, then add the per-hop adapters and output heads.

        Args:
            lora_rank: Rank of the per-hop LoRA on every target layer.
            curve_terms: Number of curvature coefficients per hop, ``K`` in ``1..8``.
            link_idle_hops: Keep the adapters of the hops that are not trained in an iteration in the
                autograd graph with a zero gradient, so a momentum optimizer keeps moving them.
        """
        if not isinstance(lora_rank, int) or isinstance(lora_rank, bool) or lora_rank < 1:
            raise ValueError(f"lora_rank must be a positive int, got {lora_rank!r}")
        if not isinstance(curve_terms, int) or isinstance(curve_terms, bool) or not 1 <= curve_terms <= 8:
            raise ValueError(f"curve_terms must be an int in [1, 8], got {curve_terms!r}")

        # Build the underlying network first (mixin precedes the base in MRO).
        super().__init__(*args, **kwargs)

        spec = ptd_spec if ptd_spec is not None else type(self).PTD_SPEC
        if spec is None:
            raise ValueError(
                "PTDMixin requires a PTDSpec. Build the class via make_ptd(base, spec) "
                "or pass ptd_spec=... to the constructor."
            )
        if self.net_pred_type != "flow":
            raise ValueError(f"PTD heads predict a flow, got net_pred_type={self.net_pred_type!r}")

        # The configured grid rather than ``default_student_steps``: the process-wide ``STUDENT_STEPS``
        # override changes the sampling NFE, never the number of experts.
        hops = self.noise_scheduler.student_grid_cfg.steps
        if not isinstance(hops, int) or isinstance(hops, bool) or hops < 1:
            raise ValueError(f"student_grid_cfg.steps must be a positive int, got {hops!r}")
        self.ptd_hops = hops
        self.curve_terms = curve_terms
        self._hop_ref = HopRef(self.ptd_hops)

        num_wrapped = 0
        for root_path in spec.lora_roots:
            num_wrapped += _wrap_linears(
                nested_get(self, root_path, separator="."),
                spec.lora_targets,
                lambda linear: HopLoRALinear(linear, lora_rank, self._hop_ref, link_idle_hops),
            )
        if num_wrapped == 0:
            raise ValueError(
                f"PTDSpec matched no nn.Linear in {type(self).__name__} "
                f"(roots {spec.lora_roots}, targets {spec.lora_targets})."
            )

        output_paths: Dict[Optional[str], str] = {}
        enabled = getattr(self, "modalities", None)
        for key, path in spec.final_linears.items():
            if key is not None and enabled is not None and key not in enabled:
                continue
            base = nested_get(self, path, separator=".")
            if not isinstance(base, nn.Linear):
                raise TypeError(f"PTD final layer at '{path}' must be nn.Linear, got {type(base).__name__}.")
            layout = spec.resolve(spec.channel_layout, key)
            patch_factor = 1
            if layout == "patch_major":
                out_channels = nested_get(self, spec.resolve(spec.out_channels_path, key), separator=".")
                if base.out_features % out_channels != 0:
                    raise ValueError(
                        f"out_features={base.out_features} is not divisible by out_channels={out_channels}."
                    )
                patch_factor = base.out_features // out_channels
            projection = PTDOutputProj(base, self._hop_ref, curve_terms, patch_factor, layout, link_idle_hops)
            nested_set(self, path, projection, separator=".")
            output_paths[key] = path
        # Paths rather than modules: storing the layers again would register them twice.
        self._ptd_output_paths: Union[str, Dict[str, str]] = (
            output_paths[None] if isinstance(spec.final_linear, str) else output_paths
        )

        self.requires_grad_(True)
        logger.info(
            f"[PTD] {type(self).__name__}: {self.ptd_hops} hops, rank-{lora_rank} LoRA on {num_wrapped} layers "
            f"and on {len(output_paths)} output projection(s), {curve_terms} curvature terms"
        )

    @property
    def ptd_output_projections(self) -> Union[PTDOutputProj, Dict[str, PTDOutputProj]]:
        """The output projection(s), preserving the spec's unimodal or multimodal structure."""
        return per_modality(lambda path: nested_get(self, path, separator="."), self._ptd_output_paths)

    # ------------------------------------------------------------------
    # Adapter policy; mirrors ``LoRAMixin`` for bases that do not derive from it
    # ------------------------------------------------------------------

    @property
    def lora_enabled(self) -> bool:
        return True

    def _is_adapter_tensor(self, name: str) -> bool:
        """Whether the qualified tensor ``name`` belongs to a per-hop adapter or curvature head."""
        return "lora_" in name or "fan_chead" in name

    def adapter_state_dict(self) -> Dict[str, torch.Tensor]:
        """State dict restricted to the per-hop adapters and curvature heads."""
        return {name: tensor for name, tensor in self.state_dict().items() if self._is_adapter_tensor(name)}

    def requires_grad_(self, requires_grad: bool = True):
        """ "Trainable" means the per-hop adapters and curvature heads; the base stays frozen."""
        nn.Module.requires_grad_(self, False)
        if requires_grad:
            for name, parameter in self.named_parameters():
                if self._is_adapter_tensor(name):
                    parameter.requires_grad_(True)
        return self

    def _fixed_precision_overrides(self) -> Dict[str, torch.dtype]:
        """Keep the frozen base in ``precision_model``; only the adapters use the optimization precision."""
        overrides = super()._fixed_precision_overrides()
        if self.precision_model is not None:
            for name in module_state_names(self, exclude=self._nearest_nested_modules()):
                if not self._is_adapter_tensor(name):
                    overrides.setdefault(name, self.precision_model)
        return overrides

    @contextlib.contextmanager
    def adapters_disabled(self):
        """Run the block as the base model: adapters off and the original output projections."""
        ref = self._hop_ref
        enabled = ref.enabled
        ref.enabled = False
        try:
            yield
        finally:
            ref.enabled = enabled

    def forward(
        self,
        x_t: Any,
        t: torch.Tensor,
        condition: Optional[Any] = None,
        hop: Optional[int] = None,
        curve: bool = False,
        **fwd_kwargs,
    ) -> Any:
        """Run the expert of ``hop``, or the base model inside ``adapters_disabled``.

        ``curve=False`` returns the hop's mean velocity like any single-time prediction, so every
        ``fwd_pred_type`` applies. ``curve=True`` is the training read and returns, per modality,
        ``[batch, curve_terms + 1, C, ...]``: the curvature coefficients, then the mean velocity, as native
        flows. It accepts no ``fwd_pred_type`` and applies no output conditioning, which are defined on
        single-time predictions.
        """
        ref = self._hop_ref
        if not ref.enabled:
            return super().forward(x_t, t, condition, **fwd_kwargs)
        if not isinstance(hop, int) or isinstance(hop, bool) or not 0 <= hop < self.ptd_hops:
            raise ValueError(f"PTD forward requires hop as an int in [0, {self.ptd_hops - 1}], got {hop!r}")
        # The routing stays set after the call: activation-checkpoint recomputation replays the forward with it.
        ref.hop = hop
        ref.curve = curve
        if not curve:
            return super().forward(x_t, t, condition, **fwd_kwargs)
        if "fwd_pred_type" in fwd_kwargs or fwd_kwargs.get("apply_output_conditioning", False):
            raise TypeError("The PTD training read returns native flows without output conditioning")
        fwd_kwargs["apply_output_conditioning"] = False
        output = super().forward(x_t, t, condition, **fwd_kwargs)
        if not isinstance(output, (torch.Tensor, dict)):
            raise TypeError(f"The PTD training read needs a tensor or per-modality dict, got {type(output).__name__}")
        return per_modality(lambda out: out.unflatten(1, (self.curve_terms + 1, -1)), output)


def make_ptd(
    base_cls: type,
    spec: PTDSpec,
    name: Optional[str] = None,
    mixin_cls: type = PTDMixin,
    module: Optional[str] = None,
) -> type:
    """Create a PTD variant of ``base_cls`` bound to ``spec``.

    The result takes the base network arguments plus optional ``lora_rank=``, ``curve_terms=`` and
    ``link_idle_hops=``. Module-level wrappers should pass ``module=__name__`` so the generated class is
    importable as a network ``_target_`` from the module where it is bound.
    """
    if not issubclass(base_cls, FastGenNetwork):
        raise TypeError(f"PTD can only wrap a FastGenNetwork, got {base_cls.__name__}")
    name = name or f"{base_cls.__name__}PTD"
    namespace: Dict[str, Any] = {"PTD_SPEC": spec}
    if module is not None:
        namespace["__module__"] = module
    return type(name, (mixin_cls, base_cls), namespace)
