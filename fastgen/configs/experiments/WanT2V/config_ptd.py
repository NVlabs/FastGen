# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Four-step PTD recipe for Wan2.1 1.3B.

One recipe serves every PTD student: per-hop adapters on a frozen trunk that is
also the teacher, two teacher reads on the student's path on every hop but the
last, a teacher march on the last hop, and transitions that draw the noise of
the next node afresh. The Wan students train without the curvature-head inner
loop.
"""

import copy

import fastgen.configs.methods.config_ptd as config_ptd_default
from fastgen.configs.data import PromptLoaderConfig
from fastgen.configs.net import Wan_1_3B_Config
from fastgen.networks.Wan.network import Wan
from fastgen.networks.Wan.network_ptd import WanPTD

# Nodes of the shift-6 schedule at four uniform steps, with the first node on the network's bound.
STUDENT_GRID = [0.999, 0.947, 0.857, 0.667, 0.0]
GRID_SHIFT = 6.0


def create_config():
    config = config_ptd_default.create_config()

    config.trainer.fsdp = True
    config.model.precision_model = "bfloat16"
    config.model.precision_opt = "float32"
    config.model.precision_fsdp_reduce = "bfloat16"
    config.model.input_shape = [16, 21, 60, 104]

    # The student is the base model with per-hop adapters; with them disabled it is the teacher.
    config.model.net = copy.deepcopy(Wan_1_3B_Config)
    config.model.net._target_ = WanPTD
    config.model.net.lora_rank = 128
    config.model.net.curve_terms = 8
    config.model.student_grid_cfg.steps = len(STUDENT_GRID) - 1
    config.model.student_grid_cfg.grid_type = "explicit"
    config.model.student_grid_cfg.grid_kwargs = {"timesteps": list(STUDENT_GRID)}

    config.model.guidance_cfg = Wan.default_guidance_cfg()
    config.model.guidance_cfg.cfg.skip_layers = [10]

    # The last hop regresses eight teacher Euler steps, spaced like the student grid.
    config.model.loss_config.march_steps = 8
    config.model.loss_config.march_shift = GRID_SHIFT

    config.model.net_optimizer.lr = 1e-4
    config.model.net_optimizer.betas = (0.9, 0.99)
    config.model.net_optimizer.weight_decay = 0.0
    config.model.net_scheduler.warm_up_steps = [0]
    config.trainer.callbacks.grad_clip.grad_norm = 1

    # Generic prompt-only training loader.
    config.dataloader_train = copy.deepcopy(PromptLoaderConfig)
    config.dataloader_train.presets_map = {"neg_condition_raw": "neg_prompt_wan"}

    config.trainer.batch_size_global = 256
    # Every iteration trains one hop, so each hop is visited 24 times.
    config.trainer.max_iter = 96
    config.trainer.logging_iter = 1
    config.trainer.save_ckpt_iter = 32

    config.log_config.group = "wan_ptd"
    return config
