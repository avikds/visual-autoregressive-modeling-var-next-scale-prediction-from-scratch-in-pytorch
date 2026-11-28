"""
Visual Autoregressive Modeling (VAR): Next-Scale Prediction from Scratch in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - resize_map
def resize_map(x, size):
    """
    Resize a (B, C, h, h) feature map to (B, C, size, size).

    - Downsampling: Average non-overlapping spatial blocks.
    - Upsampling: Repeat each input cell using nearest-neighbor repetition.
    - Same size: Return the original tensor unchanged.
    """

    # Validate the input tensor dimensions.
    if x.ndim != 4:
        raise ValueError("Input must have shape (B, C, h, h).")

    batch_size, channels, height, width = x.shape

    # Ensure that the input feature map is square.
    if height != width:
        raise ValueError("Input feature map must have square spatial dimensions.")

    if height == 0:
        raise ValueError("Input spatial dimensions must be non-zero.")

    if not isinstance(size, int) or isinstance(size, bool):
        raise TypeError("size must be a positive integer.")

    if size <= 0:
        raise ValueError("size must be a positive integer.")

    # If the requested size is unchanged, return the original tensor.
    if size == height:
        return x

    # Case 1: Downsampling using block averaging.
    if size < height:

        if height % size != 0:
            raise ValueError("The target size must divide the input size exactly.")

        # Calculate the size of each averaging block.
        factor = height // size

        # Convert integer inputs to floating point so averaging
        # can produce fractional values.
        if not x.is_floating_point() and not x.is_complex():
            x = x.float()

        # Reshape into non-overlapping spatial blocks and average
        # across the two block dimensions.
        x = x.reshape(
            batch_size,
            channels,
            size,
            factor,
            size,
            factor
        )

        return x.mean(dim=(3, 5))

    # Case 2: Upsampling using nearest-neighbor repetition.
    else:

        if size % height != 0:
            raise ValueError("The target size must be divisible by the input size.")

        # Calculate the repetition factor.
        factor = size // height

        # Repeat each spatial element along both height and width.
        x = x.repeat_interleave(factor, dim=-2)
        x = x.repeat_interleave(factor, dim=-1)

        return x

