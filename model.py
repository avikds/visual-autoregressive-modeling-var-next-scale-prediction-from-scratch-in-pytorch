"""
Visual Autoregressive Modeling (VAR): Next-Scale Prediction from Scratch in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - resize_map
import math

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

# Step 3 - msvq_encode
def msvq_encode(f, Z, phis, sizes):
    """
    Multi-scale residual vector quantization encoding.

    Args:
        f: Encoder feature map of shape (B, C, H, H).
        Z: Shared codebook of shape (V, C).
        phis: List of K callable transformations. Each maps
              (B, C, H, H) to (B, C, H, H).
        sizes: Increasing list of K spatial resolutions,
               with sizes[-1] equal to H.

    Returns:
        R: List of K token maps, where each r_k has shape
           (B, h_k, h_k).
        residual: Final residual feature map of shape
                  (B, C, H, H).
    """

    # Validate the input feature map.
    if f.ndim != 4:
        raise ValueError("f must have shape (B, C, H, H).")

    B, C, H, W = f.shape

    if H != W:
        raise ValueError("The feature map must have square spatial dimensions.")

    # Ensure the codebook has the correct number of feature channels.
    if Z.ndim != 2 or Z.shape[1] != C:
        raise ValueError("Z must have shape (V, C), matching the feature channels.")

    # Ensure that every scale has a corresponding transformation.
    if len(phis) != len(sizes):
        raise ValueError("The number of phis must match the number of scales.")

    if len(sizes) == 0:
        raise ValueError("At least one scale must be provided.")

    if sizes[-1] != H:
        raise ValueError("The final scale size must equal the feature map size H.")

    # Validate that the scales are positive and strictly increasing.
    if any(not isinstance(s, int) or isinstance(s, bool) or s <= 0
           for s in sizes):
        raise ValueError("All scale sizes must be positive integers.")

    if any(sizes[k] >= sizes[k + 1] for k in range(len(sizes) - 1)):
        raise ValueError("Scale sizes must be strictly increasing.")

    # Store the token maps generated at each scale.
    R = []

    # The current residual initially equals the encoder feature map.
    residual = f

    # Process the scales from coarsest to finest.
    for k, (size, phi_k) in enumerate(zip(sizes, phis)):

        # Step 1: Resize the current residual to the resolution
        # of the current scale.
        # Shape: (B, C, h_k, h_k).
        resized_residual = resize_map(residual, size)

        # Quantize the resized residual using the shared codebook.
        # Shape: (B, h_k, h_k).
        r_k = quantize(resized_residual, Z)

        # Store the token map for this scale.
        R.append(r_k)

        # Step 2: Look up the codebook vectors corresponding
        # to the generated token indices.
        # Shape: (B, C, h_k, h_k).
        z_k = lookup(Z, r_k)

        # Resize the quantized feature map back to the original
        # feature map resolution H x H.
        # Shape: (B, C, H, H).
        z_k = resize_map(z_k, H)

        # Step 3: Apply the scale-specific transformation phi_k.
        # Each transformation preserves the original feature shape.
        reconstructed_scale = phi_k(z_k)

        # Validate the transformation output.
        if reconstructed_scale.shape != residual.shape:
            raise ValueError(
                f"phi_{k + 1} must return a tensor of shape "
                f"{tuple(residual.shape)}, but returned "
                f"{tuple(reconstructed_scale.shape)}."
            )

        # Subtract the reconstructed contribution of the current
        # scale from the residual before processing the next scale.
        residual = residual - reconstructed_scale

    # Return all scale-wise token maps and the final residual.
    return R, residual

# Step 4 - msvq_decode
def msvq_decode(R, Z, phis, sizes):
    """
    Multi-scale residual vector quantization reconstruction.

    Args:
        R: List of token maps [r_1, r_2, ..., r_K].
           Each r_k has shape (B, h_k, h_k).
           R may contain all K token maps or only a prefix.
        Z: Shared codebook of shape (V, C).
        phis: List of K callable transformations, each mapping
              a feature map of shape (B, C, H, H) to the same shape.
        sizes: Increasing list of spatial resolutions.
               The final size specifies the original resolution H.

    Returns:
        f_hat: Reconstructed feature map of shape (B, C, H, H).
        partial: List containing the reconstruction after each scale.
                 partial[k] represents the reconstruction after
                 processing the first k + 1 token maps.
    """

    # Validate the codebook.
    if Z.ndim != 2:
        raise ValueError("Z must have shape (V, C).")

    # Ensure that at least one scale is provided.
    if len(sizes) == 0:
        raise ValueError("At least one scale must be provided.")

    # Each scale must have a corresponding transformation.
    if len(phis) != len(sizes):
        raise ValueError("The number of phis must match the number of scales.")

    # R may contain all scales or only a prefix of the scales.
    if len(R) == 0:
        raise ValueError("At least one token map must be provided.")

    if len(R) > len(sizes):
        raise ValueError("The number of token maps cannot exceed the number of scales.")

    # Validate the scale sizes.
    if any(not isinstance(s, int) or isinstance(s, bool) or s <= 0
           for s in sizes):
        raise ValueError("All scale sizes must be positive integers.")

    if any(sizes[k] >= sizes[k + 1] for k in range(len(sizes) - 1)):
        raise ValueError("Scale sizes must be strictly increasing.")

    # The final scale represents the original feature map resolution.
    H = sizes[-1]

    # The scales must be compatible with resize_map.
    if any(H % size != 0 for size in sizes):
        raise ValueError("Every scale size must divide the final resolution H.")

    # Obtain batch size and channel count.
    B = R[0].shape[0]
    C = Z.shape[1]

    # Initialize the reconstructed feature map with zeros.
    # Shape: (B, C, H, H).
    f_hat = Z.new_zeros((B, C, H, H))

    # Store intermediate reconstructions after each scale.
    partial = []

    # Process token maps from coarsest to finest.
    for k, (r_k, phi_k, size) in enumerate(zip(R, phis, sizes)):

        # Verify the token map dimensions.
        if r_k.ndim != 3 or r_k.shape != (B, size, size):
            raise ValueError(
                f"Token map {k + 1} must have shape "
                f"({B}, {size}, {size})."
            )

        # Step 1: Retrieve codebook vectors using the token indices.
        # Shape: (B, C, h_k, h_k).
        z_k = lookup(Z, r_k)

        # Step 2: Resize the retrieved feature map to the original
        # feature map resolution.
        # Shape: (B, C, H, H).
        z_k = resize_map(z_k, H)

        # Step 3: Apply the corresponding scale-specific transformation.
        # Shape: (B, C, H, H).
        reconstructed_scale = phi_k(z_k)

        # Step 4: Add the current scale's contribution to the
        # reconstructed feature map.
        f_hat = f_hat + reconstructed_scale

        # Save the reconstruction after processing this scale.
        # A new list entry is created for every intermediate result.
        partial.append(f_hat)

    # Return the final reconstruction and all intermediate results.
    return f_hat, partial

# Step 5 - MultiScaleVQVAE
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiScaleVQVAE(nn.Module):
    """
    Multi-Scale Vector Quantized Variational Autoencoder.

    Combines an encoder, a shared codebook, multi-scale residual
    quantization, scale-specific convolutions, and a decoder.

    The forward method returns:
        im_hat: Reconstructed image.
        loss: Combined image reconstruction and feature reconstruction loss.
        R: List of multi-scale token maps.
    """

    def __init__(self, sizes=(1, 2, 4, 8), V=128, C=16, hidden=32):
        super().__init__()

        # Store the multi-scale configuration.
        self.sizes = list(sizes)
        self.V = V
        self.C = C

        # --------------------------------------------------
        # Encoder: 16 x 16 image -> 8 x 8 feature map
        # --------------------------------------------------
        self.enc = nn.Sequential(
            nn.Conv2d(1, hidden, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden, C, 1)
        )

        # --------------------------------------------------
        # Decoder: 8 x 8 feature map -> 16 x 16 image
        # --------------------------------------------------
        self.dec = nn.Sequential(
            nn.Conv2d(C, hidden, 3, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(hidden, hidden, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden, 1, 3, padding=1)
        )

        # --------------------------------------------------
        # Shared learnable codebook
        # Shape: (V, C)
        # --------------------------------------------------
        self.Z = nn.Parameter(torch.randn(V, C) * 0.1)

        # --------------------------------------------------
        # Scale-specific transformations phi_k.
        # One convolutional layer for each quantization scale.
        # Each preserves the feature map dimensions.
        # --------------------------------------------------
        self.phis = nn.ModuleList([
            nn.Conv2d(C, C, 3, padding=1)
            for _ in self.sizes
        ])

    def encode(self, im):
        """
        Encode an input image into multi-scale token maps.

        Args:
            im: Input image of shape (B, 1, 16, 16).

        Returns:
            R: List of K token maps at increasing spatial resolutions.
        """

        # Extract the encoder feature map.
        f = self.enc(im)

        # Apply multi-scale residual quantization.
        R, _ = msvq_encode(f, self.Z, self.phis, self.sizes)

        return R

    def decode(self, R):
        """
        Decode multi-scale token maps into an image.

        Args:
            R: List of multi-scale token maps.

        Returns:
            Reconstructed image of shape (B, 1, 16, 16).
        """

        # Reconstruct the quantized feature map from the token maps.
        f_hat, _ = msvq_decode(R, self.Z, self.phis, self.sizes)

        # Convert the reconstructed feature map into an image.
        return self.dec(f_hat)

    def forward(self, im):
        """
        Complete forward pass of the multi-scale VQ-VAE.

        Args:
            im: Input image of shape (B, 1, 16, 16).

        Returns:
            im_hat: Reconstructed image.
            loss: Combined reconstruction loss.
            R: Multi-scale token maps.
        """

        # Step 1: Extract the original encoder feature map.
        f = self.enc(im)

        # Step 2: Generate token maps using a detached feature map.
        # The discrete quantization indices do not carry gradients.
        R, _ = msvq_encode(
            f.detach(),
            self.Z,
            self.phis,
            self.sizes
        )

        # Step 3: Reconstruct the quantized feature map.
        f_hat, _ = msvq_decode(
            R,
            self.Z,
            self.phis,
            self.sizes
        )

        # Step 4: Apply the straight-through estimator.
        # Forward value equals f_hat, while gradients flow through f.
        f_st = f + (f_hat - f).detach()

        # Step 5: Decode the straight-through feature representation.
        im_hat = self.dec(f_st)

        # Step 6: Calculate the combined reconstruction loss.
        # Image-level reconstruction loss.
        image_loss = F.mse_loss(im_hat, im)

        # Feature-level reconstruction loss.
        feature_loss = F.mse_loss(f_hat, f)

        # Total training objective.
        loss = image_loss + feature_loss

        return im_hat, loss, R

# Step 6 - block_causal_mask
def block_causal_mask(sizes):
    """
    Construct the block-wise causal attention mask for VAR.

    Args:
        sizes: List of spatial resolutions [h_1, h_2, ..., h_K]
               corresponding to the multi-scale token maps.

    Returns:
        A boolean tensor of shape (L, L), where:
            L = sum(h_k ** 2)

        mask[i, j] is True if position i is allowed to
        attend to position j.

        A position can attend to:
            - All positions in earlier blocks.
            - All positions in its own block.

        A position cannot attend to later blocks.
    """

    # Convert sizes to a list for consistent processing.
    sizes = list(sizes)

    # Validate that at least one scale is provided.
    if len(sizes) == 0:
        raise ValueError("At least one scale must be provided.")

    # Ensure all spatial resolutions are positive integers.
    if any(not isinstance(h, int) or isinstance(h, bool) or h <= 0
           for h in sizes):
        raise ValueError("All scale sizes must be positive integers.")

    # Assign a block index to every token position.
    #
    # Each scale h_k contains h_k * h_k token positions.
    # All positions belonging to the same scale receive
    # the same block index.
    #
    # Example: sizes = [1, 2]
    # block_ids = [0, 1, 1, 1, 1]
    block_ids = torch.tensor(
        [
            k
            for k, h in enumerate(sizes)
            for _ in range(h * h)
        ],
        dtype=torch.long
    )

    # Construct the block-wise causal attention mask.
    #
    # mask[i, j] is True exactly when:
    # block(j) <= block(i).
    #
    # This allows attention to all earlier blocks and
    # every position within the current block.
    mask = block_ids[:, None] >= block_ids[None, :]

    return mask

# Step 7 - scale_inputs
def scale_inputs(R, Z, phis, sizes):
    """
    Construct continuous transformer inputs from previous scales.

    Args:
        R: List of token maps [r_1, r_2, ..., r_K], or a prefix.
           Each token map has shape (B, h_k, h_k).
        Z: Shared codebook of shape (V, C).
        phis: List of K scale-specific transformations.
        sizes: Increasing list of spatial resolutions, with sizes[0] = 1.

    Returns:
        Tensor of shape (B, n, C), where n is the total number
        of positions across the predicted scales.

        Each position contains the reconstructed feature vector
        obtained from all previously available coarser scales.
    """

    # Validate the scale configuration.
    if len(sizes) == 0:
        raise ValueError("At least one scale must be provided.")

    if sizes[0] != 1:
        raise ValueError("The first scale size must be 1.")

    if len(phis) != len(sizes):
        raise ValueError("The number of phis must match the number of scales.")

    if len(R) == 0:
        raise ValueError("At least one token map must be provided.")

    if len(R) > len(sizes):
        raise ValueError("The number of token maps cannot exceed the number of scales.")

    # Determine how many previous scales can contribute to
    # the inputs of subsequent prediction blocks.
    #
    # The final scale is excluded because there is no later
    # scale that needs its reconstructed representation.
    num_partial = min(len(R), len(sizes) - 1)

    # Handle the special case where there is no subsequent scale.
    if num_partial == 0:
        B = R[0].shape[0]
        C = Z.shape[1]
        return Z.new_empty((B, 0, C))

    # Decode the available token maps progressively.
    # partial[j - 1] contains the reconstruction after the
    # first j scales.
    _, partial = msvq_decode(
        R[:num_partial],
        Z,
        phis,
        sizes
    )

    # Store the continuous input sequence for each prediction scale.
    inputs = []

    # Build inputs for scales 2 through num_partial + 1.
    for j, f_hat in enumerate(partial, start=1):

        # Resize the partial reconstruction to the resolution
        # of the next scale.
        # Shape: (B, C, sizes[j], sizes[j]).
        resized = resize_map(f_hat, sizes[j])

        # Convert the feature map from (B, C, h, h) to
        # (B, h, h, C), then flatten the spatial dimensions.
        #
        # Row-major ordering is preserved.
        # Shape: (B, sizes[j] ** 2, C).
        flattened = resized.permute(0, 2, 3, 1).reshape(
            resized.shape[0],
            sizes[j] ** 2,
            resized.shape[1]
        )

        # Append the continuous inputs for this prediction block.
        inputs.append(flattened)

    # Concatenate all scale-wise inputs along the sequence dimension.
    # Final shape: (B, n, C).
    return torch.cat(inputs, dim=1)

# Step 8 - QKNormAttention
class QKNormAttention(nn.Module):
    """
    Multi-head self-attention with normalized queries and keys.

    Each attention head has a learnable temperature parameter
    that controls the magnitude of its attention scores.
    """

    def __init__(self, width, heads):
        super().__init__()

        # Validate the attention configuration.
        if heads <= 0:
            raise ValueError("heads must be a positive integer.")

        if width <= 0 or width % heads != 0:
            raise ValueError("width must be positive and divisible by heads.")

        # Store the attention configuration.
        self.heads = heads
        self.width = width
        self.head_dim = width // heads

        # Combined linear projection for queries, keys, and values.
        # Output dimension: 3 * width.
        self.qkv = nn.Linear(width, 3 * width)

        # Output projection after concatenating all attention heads.
        self.proj = nn.Linear(width, width)

        # Learnable log-scale parameter for each attention head.
        # Initialized so that exp(log_scale) = 4.0.
        self.log_scale = nn.Parameter(
            torch.full((heads, 1, 1), math.log(4.0))
        )

    def forward(self, x, mask=None):
        """
        Apply multi-head self-attention with QK normalization.

        Args:
            x: Input tensor of shape (B, L, width).
            mask: Optional boolean attention mask of shape (L, L).
                  True indicates that attention is permitted.

        Returns:
            Output tensor of shape (B, L, width).
        """

        # Validate the input tensor.
        if x.ndim != 3:
            raise ValueError("x must have shape (B, L, width).")

        B, L, width = x.shape

        if width != self.width:
            raise ValueError("Input width does not match the attention width.")

        # Step 1: Generate queries, keys, and values.
        # Each has shape (B, L, width).
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        # Step 2: Divide each projection into multiple attention heads.
        # Reshape: (B, L, heads, head_dim).
        # Transpose: (B, heads, L, head_dim).
        q = q.reshape(B, L, self.heads, self.head_dim).transpose(1, 2)
        k = k.reshape(B, L, self.heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, L, self.heads, self.head_dim).transpose(1, 2)

        # Step 3: Normalize queries and keys to unit-length vectors.
        # Normalization is performed along the head dimension.
        q = F.normalize(q, p=2, dim=-1)
        k = F.normalize(k, p=2, dim=-1)

        # Step 4: Calculate attention scores using cosine similarity.
        # Shape: (B, heads, L, L).
        scores = torch.matmul(q, k.transpose(-2, -1))

        # Apply the learnable temperature independently to each head.
        scores = scores * self.log_scale.exp()

        # Step 5: Apply the block-wise causal attention mask.
        if mask is not None:

            if mask.shape != (L, L):
                raise ValueError("mask must have shape (L, L).")

            if mask.dtype != torch.bool:
                raise ValueError("mask must be a boolean tensor.")

            # True means attention is allowed.
            # False positions receive negative infinity.
            mask = mask.to(device=scores.device)

            scores = scores.masked_fill(
                ~mask.unsqueeze(0).unsqueeze(0),
                float("-inf")
            )

        # Step 6: Normalize attention scores across key positions.
        # Shape: (B, heads, L, L).
        attn = torch.softmax(scores, dim=-1)

        # Step 7: Calculate the weighted sum of value vectors.
        # Shape: (B, heads, L, head_dim).
        out = torch.matmul(attn, v)

        # Step 8: Concatenate all attention heads.
        # Transpose back to (B, L, heads, head_dim).
        out = out.transpose(1, 2).contiguous()

        # Merge the attention heads into the original width.
        # Shape: (B, L, width).
        out = out.reshape(B, L, self.width)

        # Step 9: Apply the final output projection.
        return self.proj(out)

# Step 9 - AdaLNBlock
class AdaLNBlock(nn.Module):
    """
    Transformer block with Adaptive Layer Normalization (AdaLN).

    The conditioning vector generates six adaptive parameters:
        gamma1, scale1, bias1,
        gamma2, scale2, bias2.

    These parameters control the attention and MLP sublayers,
    including their residual connections.
    """

    def __init__(self, width, heads):
        super().__init__()

        # Multi-head self-attention with normalized queries and keys.
        self.attn = QKNormAttention(width, heads)

        # Feed-forward network (MLP).
        # Expands the feature dimension by a factor of four,
        # applies GELU activation, and projects back to width.
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * width, width)
        )

        # Adaptive conditioning layer.
        # Produces six vectors of dimension width:
        # gamma1, scale1, bias1, gamma2, scale2, bias2.
        self.ada = nn.Linear(width, 6 * width)

        # Layer normalization without learnable affine parameters.
        # Scale and shift are provided dynamically by the conditioning vector.
        self.ln1 = nn.LayerNorm(width, elementwise_affine=False)
        self.ln2 = nn.LayerNorm(width, elementwise_affine=False)

    def forward(self, x, cond, mask=None):
        """
        Apply an adaptive Transformer block.

        Args:
            x: Input tensor of shape (B, L, width).
            cond: Conditioning tensor of shape (B, width).
            mask: Optional boolean attention mask of shape (L, L).

        Returns:
            Updated tensor of shape (B, L, width).
        """

        # Validate input dimensions.
        if x.ndim != 3:
            raise ValueError("x must have shape (B, L, width).")

        if cond.ndim != 2:
            raise ValueError("cond must have shape (B, width).")

        if x.shape[0] != cond.shape[0]:
            raise ValueError("x and cond must have the same batch size.")

        if x.shape[-1] != cond.shape[-1]:
            raise ValueError("x and cond must have the same feature width.")

        # Step 1: Apply SiLU activation to the conditioning vector
        # and generate six adaptive parameter vectors.
        #
        # Each vector has shape (B, width).
        gamma1, scale1, bias1, gamma2, scale2, bias2 = (
            self.ada(F.silu(cond)).chunk(6, dim=-1)
        )

        # Add a sequence dimension so the conditioning parameters
        # are shared across all L positions.
        gamma1 = gamma1.unsqueeze(1)
        scale1 = scale1.unsqueeze(1)
        bias1 = bias1.unsqueeze(1)

        gamma2 = gamma2.unsqueeze(1)
        scale2 = scale2.unsqueeze(1)
        bias2 = bias2.unsqueeze(1)

        # --------------------------------------------------
        # Step 2: Adaptive LayerNorm followed by attention.
        # --------------------------------------------------

        # Normalize the input without learnable affine parameters.
        x_norm = self.ln1(x)

        # Apply condition-dependent scaling and shifting.
        x_norm = x_norm * (1.0 + scale1) + bias1

        # Apply normalized multi-head self-attention.
        attn_out = self.attn(x_norm, mask=mask)

        # Apply condition-dependent residual gating.
        x = x + gamma1 * attn_out

        # --------------------------------------------------
        # Step 3: Adaptive LayerNorm followed by the MLP.
        # --------------------------------------------------

        # Normalize the updated representation.
        x_norm = self.ln2(x)

        # Apply condition-dependent scaling and shifting.
        x_norm = x_norm * (1.0 + scale2) + bias2

        # Apply the feed-forward network.
        mlp_out = self.mlp(x_norm)

        # Apply condition-dependent residual gating.
        x = x + gamma2 * mlp_out

        # Return the updated transformer representation.
        return x

# Step 10 - VARTransformer
class VARTransformer(nn.Module):
    """
    Class-conditional Visual Autoregressive Transformer.

    Uses:
        - Class embedding as the start token.
        - Continuous inputs from previously reconstructed scales.
        - Learned positional embeddings.
        - Adaptive LayerNorm Transformer blocks.
        - A vocabulary prediction head.

    The model predicts the next-scale tokens across all positions.
    """

    def __init__(self, depth, width, heads, C, V, L, n_classes=10):
        super().__init__()

        # Store the number of classes and maximum sequence length.
        self.n_classes = n_classes
        self.L = L

        # --------------------------------------------------
        # 1. Class embedding
        # --------------------------------------------------
        # The additional embedding represents the "no class" condition.
        # Valid class indices: 0, 1, ..., n_classes.
        self.cls = nn.Embedding(n_classes + 1, width)

        # --------------------------------------------------
        # 2. Input projection
        # --------------------------------------------------
        # Projects continuous multi-scale feature vectors from
        # dimension C to the Transformer dimension width.
        self.inp = nn.Linear(C, width)

        # --------------------------------------------------
        # 3. Learned positional embeddings
        # --------------------------------------------------
        # One learnable positional embedding for every sequence position.
        self.pos = nn.Parameter(
            torch.randn(1, L, width) * 0.02
        )

        # --------------------------------------------------
        # 4. Adaptive Transformer blocks
        # --------------------------------------------------
        # Every block is conditioned on the class embedding.
        self.blocks = nn.ModuleList([
            AdaLNBlock(width, heads)
            for _ in range(depth)
        ])

        # --------------------------------------------------
        # 5. Final LayerNorm
        # --------------------------------------------------
        # Adaptive scaling and shifting are provided separately
        # by the conditioning vector.
        self.ln = nn.LayerNorm(
            width,
            elementwise_affine=False
        )

        # --------------------------------------------------
        # 6. Adaptive output conditioning
        # --------------------------------------------------
        # Generates two vectors:
        # scale and bias, each of dimension width.
        self.ada_out = nn.Linear(width, 2 * width)

        # --------------------------------------------------
        # 7. Vocabulary prediction head
        # --------------------------------------------------
        # Predicts a probability distribution over V codebook tokens.
        self.head = nn.Linear(width, V)

    def forward(self, x_in, labels, mask):
        """
        Perform class-conditional next-scale prediction.

        Args:
            x_in:
                None, or a continuous input tensor of shape
                (B, n - 1, C), representing previously reconstructed
                coarser scales.

            labels:
                Integer class labels of shape (B,).
                The index n_classes represents the "no class" condition.

            mask:
                Boolean block-wise causal attention mask of shape
                (L, L), where True indicates allowed attention.

        Returns:
            Logits of shape (B, n, V), representing token predictions
            for every position in the current sequence.
        """

        # Validate the class labels.
        if labels.ndim != 1:
            raise ValueError("labels must have shape (B,).")

        if labels.dtype != torch.long:
            raise ValueError("labels must have dtype torch.int64.")

        # Step 1: Obtain the class-conditioned start token.
        # Shape: (B, width).
        c = self.cls(labels)

        # Add a sequence dimension.
        # Shape: (B, 1, width).
        start_token = c.unsqueeze(1)

        # Step 2: Construct the input sequence.
        if x_in is None:

            # During the first prediction scale, only the class
            # embedding is available as the start token.
            x = start_token

        else:

            # Validate the continuous input tensor.
            if x_in.ndim != 3:
                raise ValueError(
                    "x_in must have shape (B, n - 1, C)."
                )

            if x_in.shape[0] != labels.shape[0]:
                raise ValueError(
                    "x_in and labels must have the same batch size."
                )

            # Project continuous multi-scale inputs into Transformer width.
            # Shape: (B, n - 1, width).
            projected_input = self.inp(x_in)

            # Concatenate the class start token with the continuous inputs.
            # Final shape: (B, n, width).
            x = torch.cat(
                [start_token, projected_input],
                dim=1
            )

        # Determine the actual sequence length.
        n = x.shape[1]

        if n > self.L:
            raise ValueError(
                "Sequence length exceeds the configured maximum length L."
            )

        # Step 3: Add learned positional embeddings.
        # Only the first n positional embeddings are used.
        x = x + self.pos[:, :n]

        # Step 4: Run all adaptive Transformer blocks.
        # Each block receives the class embedding as its condition
        # and the corresponding portion of the causal attention mask.
        mask_n = mask[:n, :n]

        for block in self.blocks:
            x = block(x, c, mask_n)

        # Step 5: Generate adaptive output scale and bias.
        # The class embedding is passed through SiLU and the
        # adaptive output projection.
        s, b = self.ada_out(F.silu(c)).chunk(2, dim=-1)

        # Add a sequence dimension for broadcasting.
        s = s.unsqueeze(1)
        b = b.unsqueeze(1)

        # Step 6: Apply final adaptive LayerNorm.
        x = self.ln(x) * (1.0 + s) + b

        # Step 7: Predict logits over the shared codebook vocabulary.
        # Output shape: (B, n, V).
        logits = self.head(x)

        return logits

# Step 11 - next_scale_loss
def next_scale_loss(logits, R):
    """
    Calculate the next-scale prediction cross-entropy losses.

    Args:
        logits: Predicted token logits of shape (B, L, V),
                where L is the total number of token positions
                across all scales and V is the vocabulary size.

        R: List of target token maps [r_1, r_2, ..., r_K].
           Each token map has shape (B, h_k, h_k) and dtype int64.

    Returns:
        avg: Mean cross-entropy over all B * L token positions.
        last: Mean cross-entropy over the tokens of the final scale only.
    """

    # Validate the logits tensor.
    if logits.ndim != 3:
        raise ValueError("logits must have shape (B, L, V).")

    # Ensure that at least one target scale is provided.
    if len(R) == 0:
        raise ValueError("R must contain at least one token map.")

    B, L, V = logits.shape

    # Validate and flatten each token map in row-major order.
    flattened_targets = []

    for r in R:

        if r.ndim != 3:
            raise ValueError("Each token map must have shape (B, h, h).")

        if r.shape[0] != B:
            raise ValueError("All token maps must match the logits batch size.")

        if r.dtype != torch.long:
            raise ValueError("Target token maps must have dtype torch.int64.")

        # Flatten the spatial dimensions while preserving batch order.
        # Shape: (B, h_k * h_k).
        flattened_targets.append(r.reshape(B, -1))

    # Concatenate all scale-wise target maps in their original order.
    # Shape: (B, L).
    targets = torch.cat(flattened_targets, dim=1)

    # Verify that the target sequence matches the logits sequence.
    if targets.shape[1] != L:
        raise ValueError(
            f"Logits sequence length ({L}) does not match "
            f"the total number of target tokens ({targets.shape[1]})."
        )

    # Calculate the number of spatial positions in the final scale.
    last_scale_tokens = R[-1].shape[1] * R[-1].shape[2]

    # Compute cross-entropy independently for every token position.
    # Reshape the logits into (B * L, V) and targets into (B * L).
    token_losses = F.cross_entropy(
        logits.reshape(B * L, V),
        targets.reshape(B * L),
        reduction="none"
    ).reshape(B, L)

    # Loss 1: Mean over all batches, scales and token positions.
    avg = token_losses.mean()

    # Loss 2: Mean over the token positions of the final scale only.
    last = token_losses[:, -last_scale_tokens:].mean()

    return avg, last

# Step 12 - var_generate
def topk_sample(logits, k, generator):
    """
    Sample token indices from the top-k predictions.

    Args:
        logits: Tensor of shape (..., V), containing vocabulary logits.
        k: Number of highest-scoring vocabulary entries to retain.
        generator: PyTorch random number generator.

    Returns:
        Tensor of shape (...), containing one sampled vocabulary
        index for every row of logits.
    """

    # Validate the logits.
    if logits.ndim < 1:
        raise ValueError("logits must have at least one dimension.")

    # Obtain the vocabulary size.
    V = logits.shape[-1]

    # Validate the top-k parameter.
    if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= V:
        raise ValueError("k must be an integer between 1 and the vocabulary size.")

    # Step 1: Retain the k largest logits for every row.
    # top_logits and top_indices both have shape (..., k).
    top_logits, top_indices = logits.topk(k, dim=-1)

    # Step 2: Convert the retained logits into probabilities.
    # Softmax is applied only over the selected k entries.
    probs = torch.softmax(top_logits, dim=-1)

    # Step 3: Flatten all rows so that multinomial sampling
    # can sample one candidate from each row independently.
    # Shape: (number_of_rows, k).
    probs_flat = probs.reshape(-1, k)

    # Draw one candidate index for every row.
    # The sampled indices refer to positions within the top-k entries.
    sampled_positions = torch.multinomial(
        probs_flat,
        num_samples=1,
        generator=generator
    ).squeeze(-1)

    # Step 4: Recover the original vocabulary indices.
    # Flatten the top-k vocabulary indices.
    indices_flat = top_indices.reshape(-1, k)

    # Select the actual vocabulary index corresponding to
    # each sampled top-k position.
    sampled_tokens = indices_flat.gather(
        dim=1,
        index=sampled_positions.unsqueeze(1)
    ).squeeze(1)

    # Restore the original leading dimensions.
    # Output shape: logits.shape[:-1], dtype: torch.int64.
    return sampled_tokens.reshape(logits.shape[:-1])


def var_generate(model, vq, labels, top_k, generator, known=None, gen_masks=None):
    """
    Generate multi-scale token maps using Visual Autoregressive Modeling.

    Generation proceeds from coarse to fine, making exactly one
    Transformer call per scale.

    Supports teacher forcing for image editing:
        - Sampled tokens are retained where gen_masks[k] is True.
        - Known tokens are retained everywhere else.

    Args:
        model: Trained VARTransformer.
        vq: Trained MultiScaleVQVAE tokenizer.
        labels: Integer class labels of shape (B,).
        top_k: Number of vocabulary candidates used for sampling.
        generator: PyTorch random number generator.
        known: Optional list of K known token maps.
        gen_masks: Optional list of K boolean masks indicating
                   positions that should be generated.

    Returns:
        R: List of K generated token maps, where the k-th map
           has shape (B, sizes[k], sizes[k]).
    """

    # Obtain the tokenizer's multi-scale configuration.
    sizes = vq.sizes
    K = len(sizes)

    # Validate the scale configuration.
    if K == 0:
        raise ValueError("The tokenizer must contain at least one scale.")

    if sizes[0] != 1:
        raise ValueError("The first scale must have spatial size 1.")

    # Validate class labels.
    if labels.ndim != 1 or labels.dtype != torch.long:
        raise ValueError("labels must be an int64 tensor of shape (B,).")

    B = labels.shape[0]

    # Teacher forcing requires both known token maps and generation masks.
    if (known is None) != (gen_masks is None):
        raise ValueError("known and gen_masks must either both be provided or both be None.")

    if known is not None:
        if len(known) != K or len(gen_masks) != K:
            raise ValueError("known and gen_masks must each contain K maps.")

    # Construct the block-wise causal attention mask.
    # True means attention is allowed.
    mask = block_causal_mask(sizes)

    # Store the generated token maps.
    R = []

    # Generation does not require gradient computation.
    with torch.no_grad():

        # Generate one complete token map at each scale.
        for k, h_k in enumerate(sizes):

            # --------------------------------------------------
            # Step 1: Construct inputs from previously generated scales.
            # --------------------------------------------------
            if len(R) > 0:

                inputs = scale_inputs(
                    R,
                    vq.Z,
                    vq.phis,
                    sizes
                )

            else:
                # At the first scale, only the class start token is used.
                inputs = None

            # --------------------------------------------------
            # Step 2: Make exactly one Transformer call.
            # --------------------------------------------------
            logits = model(inputs, labels, mask)

            # The Transformer predicts the first scale using
            # its class start token at sequence position zero.
            #
            # For subsequent scales, prediction positions follow
            # the previously constructed continuous input blocks.
            #
            # Block k begins at:
            #   0                                  if k == 0
            #   1 + sum(sizes[1:k] ** 2)           otherwise
            if k == 0:
                start = 0
            else:
                start = 1 + sum(
                    s * s for s in sizes[1:k]
                )

            # Each scale contributes exactly h_k * h_k predictions.
            end = start + h_k * h_k

            # Retain only the logits belonging to the current scale.
            # Shape: (B, h_k * h_k, V).
            block_logits = logits[:, start:end, :]

            # Verify that the expected number of predictions exists.
            if block_logits.shape[1] != h_k * h_k:
                raise ValueError(
                    f"Incorrect logit slice at scale {k + 1}: "
                    f"expected {h_k * h_k} positions, "
                    f"received {block_logits.shape[1]}."
                )

            # --------------------------------------------------
            # Step 3: Sample tokens for the current scale.
            # --------------------------------------------------
            sampled = topk_sample(
                block_logits,
                top_k,
                generator
            )

            # Restore the two-dimensional spatial arrangement.
            # Shape: (B, h_k, h_k).
            r = sampled.reshape(B, h_k, h_k)

            # --------------------------------------------------
            # Step 4: Apply teacher forcing when requested.
            # --------------------------------------------------
            if known is not None:

                # Verify the known token map dimensions.
                if known[k].shape != r.shape:
                    raise ValueError(
                        f"known[{k}] must have shape {tuple(r.shape)}."
                    )

                # Verify the generation mask dimensions and dtype.
                if gen_masks[k].shape != r.shape:
                    raise ValueError(
                        f"gen_masks[{k}] must have shape {tuple(r.shape)}."
                    )

                if gen_masks[k].dtype != torch.bool:
                    raise ValueError(
                        f"gen_masks[{k}] must have boolean dtype."
                    )

                # Move the known values and mask to the sampled tensor's
                # device, maintaining the integer token representation.
                known_k = known[k].to(
                    device=r.device,
                    dtype=torch.long
                )

                gen_mask_k = gen_masks[k].to(device=r.device)

                # Keep sampled tokens where generation is permitted.
                # Preserve the known tokens at every other position.
                r = torch.where(
                    gen_mask_k,
                    r,
                    known_k
                )

            # --------------------------------------------------
            # Step 5: Append the current token map.
            # --------------------------------------------------
            R.append(r)

    # Return all generated multi-scale token maps.
    return R

# Step 13 - edit_masks
def edit_masks(pixel_mask, sizes, image_size=16):
    """
    Convert a pixel-level generation mask into multi-scale token masks.

    Args:
        pixel_mask: Boolean tensor of shape (B, S, S).
                    True indicates pixels that should be generated.
        sizes: List of K increasing spatial resolutions.
               The final size represents the latent resolution H.
        image_size: Original image side length (default: 16).

    Returns:
        A list of K boolean tensors.

        Each mask has shape (B, h_k, h_k), where a token is True
        if any pixel covered by that token is True in pixel_mask.
        Otherwise, the token is False and should be teacher-forced.
    """

    # Validate the pixel mask dimensions.
    if pixel_mask.ndim != 3:
        raise ValueError(
            "pixel_mask must have shape (B, image_size, image_size)."
        )

    # Ensure the input mask contains boolean values.
    if pixel_mask.dtype != torch.bool:
        raise ValueError("pixel_mask must have boolean dtype.")

    # Validate the image size.
    if not isinstance(image_size, int) or isinstance(image_size, bool):
        raise TypeError("image_size must be a positive integer.")

    if image_size <= 0:
        raise ValueError("image_size must be a positive integer.")

    # Ensure the pixel mask matches the specified image dimensions.
    B, S, W = pixel_mask.shape

    if S != image_size or W != image_size:
        raise ValueError(
            "pixel_mask dimensions must match image_size."
        )

    # Validate the scale configuration.
    sizes = list(sizes)

    if len(sizes) == 0:
        raise ValueError("At least one scale must be provided.")

    if any(not isinstance(h, int) or isinstance(h, bool) or h <= 0
           for h in sizes):
        raise ValueError("All scale sizes must be positive integers.")

    if any(sizes[k] >= sizes[k + 1] for k in range(len(sizes) - 1)):
        raise ValueError("Scale sizes must be strictly increasing.")

    # The final scale represents the latent feature-map resolution.
    H = sizes[-1]

    # The image must divide evenly into latent cells.
    if image_size % H != 0:
        raise ValueError(
            "image_size must be divisible by the latent resolution H."
        )

    # Store the generated token masks for all scales.
    masks = []

    # Process each scale independently.
    for h_k in sizes:

        # Ensure that the current scale divides the latent resolution.
        if H % h_k != 0:
            raise ValueError(
                f"Scale size {h_k} must divide latent resolution {H}."
            )

        # Calculate the number of original image pixels covered
        # by each token along one spatial dimension.
        factor = image_size // h_k

        # Divide the pixel mask into non-overlapping blocks.
        #
        # Original shape: (B, image_size, image_size)
        # Reshaped shape: (B, h_k, factor, h_k, factor)
        blocks = pixel_mask.reshape(
            B,
            h_k,
            factor,
            h_k,
            factor
        )

        # A token is marked True if ANY pixel in its block is True.
        # Reduce the two block dimensions (factor, factor).
        #
        # Resulting shape: (B, h_k, h_k).
        scale_mask = blocks.any(dim=(2, 4))

        # Store the mask corresponding to the current scale.
        masks.append(scale_mask)

    # Return all multi-scale boolean generation masks.
    return masks

# Step 14 - raster_generate
def raster_generate(model, Z, labels, L, top_k, generator):
    """
    Generate tokens sequentially using raster-scan autoregressive
    generation.

    At every step, the model receives the codebook embeddings of
    all previously generated tokens and predicts the next token.

    Args:
        model: Trained VARTransformer used with an ordinary
               causal attention mask.
        Z: Shared codebook of shape (V, C).
        labels: Integer class labels of shape (B,).
        L: Total number of tokens to generate.
        top_k: Number of highest-scoring vocabulary entries
               retained during sampling.
        generator: PyTorch random number generator.

    Returns:
        Generated token sequence of shape (B, L),
        with dtype torch.int64.
    """

    # Validate the codebook.
    if Z.ndim != 2:
        raise ValueError("Z must have shape (V, C).")

    # Validate the class labels.
    if labels.ndim != 1:
        raise ValueError("labels must have shape (B,).")

    if labels.dtype != torch.long:
        raise ValueError("labels must have dtype torch.int64.")

    # Validate the sequence length.
    if not isinstance(L, int) or isinstance(L, bool) or L <= 0:
        raise ValueError("L must be a positive integer.")

    # Validate the top-k parameter.
    if not isinstance(top_k, int) or isinstance(top_k, bool):
        raise TypeError("top_k must be an integer.")

    if not 1 <= top_k <= Z.shape[0]:
        raise ValueError("top_k must be between 1 and the vocabulary size.")

    # Determine the batch size.
    B = labels.shape[0]

    # Initialize an empty token sequence.
    # Tokens will be appended one at a time.
    # Shape: (B, 0), dtype: torch.int64.
    x = torch.empty(
        (B, 0),
        dtype=torch.long,
        device=Z.device
    )

    # Construct the standard lower-triangular causal attention mask.
    #
    # Each position can attend to itself and all earlier positions,
    # but cannot attend to future positions.
    #
    # Shape: (L, L).
    mask = torch.ones(
        (L, L),
        dtype=torch.bool,
        device=Z.device
    ).tril()

    # Autoregressive generation does not require gradient computation.
    with torch.no_grad():

        # Generate exactly L tokens, one token per iteration.
        for t in range(L):

            # Step 1: Construct the input from previously generated tokens.
            if t == 0:

                # The first prediction uses only the class start token.
                inputs = None

            else:

                # Look up the codebook vectors of all previous tokens.
                #
                # Shape: (B, t, C).
                inputs = Z[x]

            # Step 2: Perform one Transformer forward call.
            #
            # The output contains predictions for the start token
            # and all previous-token input positions.
            #
            # Shape: (B, t + 1, V).
            logits = model(
                inputs,
                labels,
                mask
            )

            # Step 3: Keep only the logits of the final position.
            # These logits predict the next token.
            #
            # Shape: (B, V).
            next_logits = logits[:, -1, :]

            # Step 4: Sample one token per batch item using top-k sampling.
            #
            # Shape: (B,).
            next_token = topk_sample(
                next_logits,
                top_k,
                generator
            )

            # Step 5: Append the newly generated token.
            #
            # Shape changes from (B, t) to (B, t + 1).
            x = torch.cat(
                [x, next_token.unsqueeze(1)],
                dim=1
            )

    # Return the complete raster-scan token sequence.
    # Shape: (B, L), dtype: torch.int64.
    return x

