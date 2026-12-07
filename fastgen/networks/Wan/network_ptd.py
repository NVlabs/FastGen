# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from fastgen.networks.utils import make_ptd, PTDSpec
from fastgen.networks.Wan.network import Wan

# Define the PTD specification for the Wan model: a per-hop LoRA on the attention and
# feed-forward projections of every block and on the output projection.
PTD_SPEC_WAN = PTDSpec(
    final_linear="transformer.proj_out",
    channel_layout="patch_major",
    out_channels_path="transformer.config.out_channels",
    lora_roots=("transformer.blocks",),
    lora_targets=("to_q", "to_k", "to_v", "to_out.0", "ffn.net.0.proj", "ffn.net.2"),
)
# Create the PTD variant of the Wan model
WanPTD = make_ptd(Wan, PTD_SPEC_WAN, module=__name__)
