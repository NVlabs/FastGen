# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Four-step PTD recipe for Wan2.1 14B.

The 1.3B recipe with the 14B backbone, rank-512 adapters and CFG skip layer 12.
"""

import copy

import fastgen.configs.experiments.WanT2V.config_ptd as base
from fastgen.configs.net import Wan21_T2V_14B_Config
from fastgen.networks.Wan.network_ptd import WanPTD


def create_config():
    config = base.create_config()
    config.model.meta_init = True

    net = copy.deepcopy(Wan21_T2V_14B_Config)
    net._target_ = WanPTD
    net.lora_rank = 512
    net.curve_terms = config.model.net.curve_terms
    config.model.net = net
    config.model.guidance_cfg.cfg.skip_layers = [12]

    config.trainer.callbacks.wandb.sample_logging_iter = 50

    config.log_config.group = "wan14b_ptd"
    return config
