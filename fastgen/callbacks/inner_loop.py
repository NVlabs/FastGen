# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any, TYPE_CHECKING

from fastgen.callbacks.callback import Callback

if TYPE_CHECKING:
    from fastgen.methods import FastGenModel


class InnerLoopCallback(Callback):
    """Checkpoint the Adam moments of a method's inner loop.

    PTD's curvature heads take a few Adam steps of their own after every optimizer step, with moments
    that live on the method rather than in an optimizer. Without them a resumed run restarts that Adam
    from zero: its first steps are full-size sign steps, and the heads stay noisier for many
    iterations after every resume. This callback copies the moments into the checkpoint's callback
    state on save and hands them back to the method once a checkpoint is loaded.

    The method provides ``inner_loop_state()`` and ``load_inner_loop_state(state)``.
    """

    def __init__(self) -> None:
        self._state: dict[str, Any] = {}

    def on_save_checkpoint_start(self, model: FastGenModel, iteration: int = 0) -> None:
        self._state = model.inner_loop_state()

    def on_load_checkpoint_end(self, model: FastGenModel, iteration: int = 0) -> None:
        model.load_inner_loop_state(self._state)

    def state_dict(self) -> dict[str, Any]:
        return {"inner_loop": self._state}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self._state = state_dict.get("inner_loop", {})
