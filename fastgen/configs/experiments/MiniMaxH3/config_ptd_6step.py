# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Six-step PTD recipe for MiniMax-H3 audio+video.

The four-step recipe on the six-step nodes of the same schedule; its shorter last
hop is marched with six teacher steps.
"""

import fastgen.configs.experiments.MiniMaxH3.config_ptd as base

STUDENT_GRID = [0.999, 0.968, 0.923, 0.857, 0.750, 0.545, 0.0]
MARCH_STEPS = 6
MAX_ITER = 150


def create_config():
    config = base.create_config()

    config.model.student_grid_cfg.steps = len(STUDENT_GRID) - 1
    config.model.student_grid_cfg.grid_kwargs = {"timesteps": list(STUDENT_GRID)}
    config.model.loss_config.march_steps = MARCH_STEPS
    config.trainer.max_iter = MAX_ITER

    return config
