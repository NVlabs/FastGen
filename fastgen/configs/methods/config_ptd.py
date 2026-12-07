# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import attrs
from omegaconf import DictConfig

from fastgen.callbacks.carry import CarryCallback
from fastgen.callbacks.inner_loop import InnerLoopCallback
from fastgen.configs.instantiate import LazyCall as L
from fastgen.configs.config import (
    BaseModelConfig,
    BaseConfig,
)
from fastgen.configs.callbacks import BASE_CALLBACKS
from fastgen.configs.callbacks import GradClip_CALLBACK
from fastgen.methods import PTDModel


@attrs.define
class LossConfig:
    """Config for the losses in PTD"""

    # on the last hop, regress the mean velocity of a teacher Euler march from the carried state
    # instead of the two teacher reads on the student's path
    march_last_hop: bool = True
    # number of teacher Euler steps of the march
    march_steps: int = 8
    # exponential time shift under which the march nodes are uniform; None spaces them uniformly in time
    march_shift: float | None = None
    # Adam steps on the trained hop's curvature head after every optimizer step, on the deviation
    # equation of the whole batch; 0 disables the inner loop. Its statistics need IEEE float32 matmuls
    # (trainer.tf32_matmul=False, the default).
    inner_steps: int = 0
    # learning rate of the inner loop
    inner_lr: float = 1e-4
    # multimodal networks: divide each modality's loss by its own detached value
    modality_lossnorm: bool = True


@attrs.define
class ModelConfig(BaseModelConfig):
    # Hop transition in training and sampling: "ode" takes the Euler step; "sde" keeps the hop's clean
    # endpoint and draws the noise of the next node afresh, at every transition but the last.
    student_sample_type: str = "sde"
    # config for losses
    loss_config: LossConfig = attrs.field(factory=LossConfig)


@attrs.define
class Config(BaseConfig):
    model: ModelConfig = attrs.field(factory=ModelConfig)
    model_class: DictConfig = attrs.field(factory=lambda: L(PTDModel)(config=None))


def create_config():
    config = Config()

    # trainer
    config.trainer.callbacks = DictConfig(
        {
            **GradClip_CALLBACK,
            **BASE_CALLBACKS,
        }
    )
    # PTD rollouts are lockstep: the end of a hop is the next iteration's input.
    config.trainer.callbacks.carry = L(CarryCallback)()
    # The Adam moments of the curvature-head inner loop travel with the checkpoint.
    config.trainer.callbacks.inner_loop = L(InnerLoopCallback)()
    config.trainer.tf32_conv = False
    config.trainer.fp16_reduced_precision_reduction = False

    # The teacher is the student's trunk with the adapters off, so there is no separate teacher to shard.
    config.model.extra_fsdp_modules = []

    return config
