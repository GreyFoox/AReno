"""Device-specific tile sizes shared by native attention training and inference."""

from functools import cache

import torch


@cache
@torch.compiler.assume_constant_result
def _device_limits(device: torch.device) -> tuple[int, int]:
    from triton.runtime import driver

    # Use the same per-block opt-in limit as the Triton launcher.
    props = driver.active.utils.get_device_properties(device.index)
    return torch.cuda.get_device_capability(device)[0], props["max_shared_mem"]


def native_attention_tiles(device: torch.device, head_dim: int) -> tuple[int, int, int]:
    """Return packed query rows, KV columns (also used by decode), and backward rows."""
    major, shared = _device_limits(device)
    width = 1 << (head_dim - 1).bit_length()
    # Estimate two FP32-sized operands at the padded dot width (128 KiB
    # for a 64 x 256 tile on T4). Halving keeps the 256-token splits aligned.
    bytes_per_row = 2 * 4 * width
    block_n = 32 if width == 512 else 64
    while block_n > 16 and bytes_per_row * block_n > shared:
        block_n //= 2

    # Avoid Hopper WGMMA for packed queries so decode keeps the same MMA order.
    block_m = 16 if width == 512 else min(block_n, 32 if major == 9 else 64)
    # Backward also holds gradients. Halve the tile down to tl.dot's minimum.
    return block_m, block_n, max(16, block_n // 2)
