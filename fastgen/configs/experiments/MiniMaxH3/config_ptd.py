# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Four-step PTD recipe for MiniMax-H3 audio+video.

The full-resolution run requires
``PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`` to avoid allocator fragmentation.
"""

import copy

import fastgen.configs.methods.config_ptd as config_ptd_default
from fastgen.configs.data import PromptLoaderConfig
from fastgen.configs.net import MiniMaxH3_Config
from fastgen.networks.MiniMaxH3.network import MINIMAX_H3_FLOW_SHIFT, MiniMaxH3
from fastgen.networks.MiniMaxH3.network_ptd import MiniMaxH3PTD

# Nodes of the shift-6 schedule at four uniform steps, with the first node on the network's bound.
# The shared time is video's noise level; audio follows through the network's relative shift.
STUDENT_GRID = [0.999, 0.947, 0.857, 0.667, 0.0]
MARCH_STEPS = 8
MAX_ITER = 100


def create_config():
    config = config_ptd_default.create_config()

    # ---- precision ----
    config.trainer.fsdp = True
    config.trainer.fsdp_cpu_offload = True
    config.model.meta_init = True
    config.model.precision = "float32"
    config.model.precision_model = "bfloat16"
    config.model.precision_opt = "float32"
    # The text encoder does not fit next to the transformer's activations: shard it as well.
    config.model.extra_fsdp_modules = ["text_encoder"]

    # ---- network: the frozen release with per-hop adapters; with them disabled it is the teacher ----
    config.model.net = copy.deepcopy(MiniMaxH3_Config)
    config.model.net._target_ = MiniMaxH3PTD
    config.model.net.lora_rank = 128
    config.model.net.curve_terms = 8
    config.model.student_grid_cfg.steps = len(STUDENT_GRID) - 1
    config.model.student_grid_cfg.grid_type = "explicit"
    config.model.student_grid_cfg.grid_kwargs = {"timesteps": list(STUDENT_GRID)}
    # The release is guidance-distilled: one conditional teacher forward per read.
    config.model.guidance_cfg = MiniMaxH3.default_guidance_cfg()

    # ---- input shape (video + audio; audio is inferred from the video shape) ----
    # 768 x 1344, 124 frames; see the PDD recipe for the other presets.
    config.model.input_shape = {"video": [24, 37, 48, 84], "audio": None}

    # ---- last hop: teacher Euler steps spaced like the release sampler ----
    config.model.loss_config.march_steps = MARCH_STEPS
    config.model.loss_config.march_shift = MINIMAX_H3_FLOW_SHIFT
    # ---- curvature heads: four extra Adam steps per iteration ----
    config.model.loss_config.inner_steps = 4

    # ---- optimizer ----
    config.model.net_optimizer.lr = 1e-4
    config.model.net_optimizer.betas = (0.9, 0.99)
    config.model.net_optimizer.weight_decay = 0.0
    config.model.net_scheduler.warm_up_steps = [0]
    config.trainer.callbacks.grad_clip.grad_norm = 1

    # ---- generic prompt loader (PTD needs only the prompts) ----
    config.dataloader_train = copy.deepcopy(PromptLoaderConfig)
    # MiniMax-H3 is guidance-distilled and does not use a negative prompt.
    config.dataloader_train.presets_map = {}
    config.trainer.batch_size_global = 512

    # ---- trainer schedule ----
    # Every iteration trains one hop, so each hop is visited 25 times.
    config.trainer.max_iter = MAX_ITER
    config.trainer.logging_iter = 1
    config.trainer.save_ckpt_iter = 25
    # Write media/samples from 8 ranks (capped by world size) instead of just rank 0.
    config.trainer.callbacks.wandb.max_ranks = 8
    config.trainer.callbacks.wandb.sample_logging_iter = 50

    config.log_config.group = "minimax_h3_ptd"

    return config
