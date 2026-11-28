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

# Step 2 - quantize
def quantize(f, Z):
    """
    Quantize a feature map using the nearest codebook vector.

    Args:
        f: Feature map of shape (B, C, h, w).
        Z: Shared codebook of shape (V, C).

    Returns:
        Token map of shape (B, h, w), with dtype torch.int64.
        Each entry is the index of the nearest codebook vector.
    """

    # Validate input dimensions.
    if f.ndim != 4:
        raise ValueError("f must have shape (B, C, h, w).")

    if Z.ndim != 2:
        raise ValueError("Z must have shape (V, C).")

    if f.shape[1] != Z.shape[1]:
        raise ValueError("Feature channels must match codebook dimensions.")

    if Z.shape[0] == 0:
        raise ValueError("The codebook must contain at least one vector.")

    # Extract feature map dimensions.
    B, C, h, w = f.shape

    # Rearrange the feature map so that every spatial position
    # becomes a separate feature vector of dimension C.
    # Shape: (B * h * w, C).
    f_flat = f.permute(0, 2, 3, 1).reshape(-1, C)

    # Calculate squared Euclidean distances between every feature
    # vector and every codebook entry.
    #
    # ||f - Z||^2 = ||f||^2 + ||Z||^2 - 2(f . Z)
    #
    # This avoids explicitly constructing a large tensor of
    # pairwise feature differences.

    f_norm = f_flat.square().sum(dim=1, keepdim=True)
    Z_norm = Z.square().sum(dim=1).unsqueeze(0)

    distances = f_norm + Z_norm - 2.0 * (f_flat @ Z.T)

    # Find the nearest codebook entry for each feature vector.
    # torch.argmin returns the smallest index when distances tie.
    indices = distances.argmin(dim=1)

    # Restore the original spatial arrangement.
    # Shape: (B, h, w).
    return indices.reshape(B, h, w)


def lookup(Z, r):
    """
    Reconstruct a feature map from codebook indices.

    Args:
        Z: Shared codebook of shape (V, C).
        r: Integer token map of shape (B, h, w).

    Returns:
        Feature map of shape (B, C, h, w), where each spatial
        vector is the corresponding codebook entry.
    """

    # Validate input dimensions.
    if Z.ndim != 2:
        raise ValueError("Z must have shape (V, C).")

    if r.ndim != 3:
        raise ValueError("r must have shape (B, h, w).")

    # Look up the corresponding codebook vector at every position.
    # Shape: (B, h, w, C).
    features = Z[r]

    # Rearrange channels to obtain the required feature map shape.
    # Shape: (B, C, h, w).
    return features.permute(0, 3, 1, 2).contiguous()

