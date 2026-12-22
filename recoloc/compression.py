"""Shared-subspace map compression, Tiny-ReCoLoc (Section 3.4).

A tiny map replaces ``identity`` and ``decoder`` with
    projection [D, R]     shared orthonormal basis P
    identity   [N, R]     projected identity descriptors
    slope      [N, R, 3]  projected decoder in 8 bits
    scale      [N, 1, 3]  quantization step of the slope
    bias       [N, 3]     intercept
"""
import torch


@torch.no_grad()
def compress(landmark_map, mean_descriptor, dim):
    identity = landmark_map["identity"].cuda()
    decoder = landmark_map["decoder"].cuda().float()
    bias, slope = decoder[:, 0], decoder[:, 1:]
    rows = slope.permute(0, 2, 1).reshape(-1, slope.shape[1])

    # Leading eigenvectors of the joint scatter matrix (Eq. 9).
    gram = identity.T @ identity / identity.square().sum() + rows.T @ rows / rows.square().sum()
    projection = torch.linalg.eigh(gram)[1].flip(1)[:, :dim].half().float().contiguous()
    projected = torch.einsum("dr,ndk->nrk", projection, slope)
    scale = (projected.abs().amax(1, keepdim=True) / 127).half().float()
    quantized = torch.where(scale > 0, projected / scale, 0.0).round().clamp(-127, 127)

    # Keep the prediction at the mean descriptor of each region unchanged.
    target = bias + torch.einsum("nd,ndk->nk", mean_descriptor, slope)
    bias = target - torch.einsum("nr,nrk->nk", mean_descriptor @ projection, quantized * scale)
    return dict(
        indices=landmark_map["indices"], means=landmark_map["means"], bases=landmark_map["bases"],
        valid=landmark_map["valid"],
        projection=projection.half().cpu(), identity=(identity @ projection).half().cpu(),
        slope=quantized.to(torch.int8).cpu(), scale=scale.half().cpu(), bias=bias.half().cpu())


def storage(landmark_map):
    """Size of a map in MiB."""
    return sum(tensor.numel() * tensor.element_size() for tensor in landmark_map.values()) / 2**20
