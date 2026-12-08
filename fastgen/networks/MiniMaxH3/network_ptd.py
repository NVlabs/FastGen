# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from fastgen.networks.MiniMaxH3.network import MiniMaxH3
from fastgen.networks.utils import make_ptd, PTDSpec

# Define the PTD specification for MiniMax-H3: a per-hop LoRA on the attention and feed-forward
# projections of every transformer and token-refiner block and on both output projections.
PTD_SPEC_MINIMAX_H3 = PTDSpec(
    final_linear={"video": "transformer.proj_out", "audio": "transformer.audio_proj_out"},
    channel_layout="channel_major",
    lora_roots=("transformer.transformer_blocks", "transformer.token_refiner"),
    lora_targets=("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "ff.net.0.proj", "ff.net.2"),
)
# Create the PTD variant of the MiniMax-H3 model
MiniMaxH3PTD = make_ptd(MiniMaxH3, PTD_SPEC_MINIMAX_H3, module=__name__)
