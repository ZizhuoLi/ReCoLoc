"""Localization map construction from regional observations (Sections 3.2 and 3.3).

A map is a dictionary with one row per landmark:
    indices   [N]            index of the Gaussian in the 3DGS scene
    means     [N, 3]         Gaussian center mu
    bases     [N, 3, 3]      scaled principal axes H
    identity  [N, D]         unit identity descriptor c, used for retrieval
    valid     [N]            whether the landmark has observations
    decoder   [N, D + 1, 3]  coordinate function, first row b and remaining rows L^T
"""
from collections import namedtuple

import faiss
import numpy as np
import torch
import torch.nn.functional as F

# Associations of a set of landmarks; ``landmark`` indexes rows of the map.
Associations = namedtuple("Associations", ["landmark", "keypoint", "coordinate", "weight"])

CHUNK = 32768


def is_scoring_view(view):
    """The first 20 of every 100 consecutive mapping views score candidates."""
    return (view // 20) % 5 == 0


def associations_of(observations, indices, num_gaussians, fitting_only=False):
    """Collect the observations of the Gaussians in ``indices``."""
    row = torch.full((num_gaussians,), -1, dtype=torch.long)
    row[indices] = torch.arange(len(indices))
    landmark = row[observations.region]
    keep = landmark >= 0
    if fitting_only:
        keep &= ~is_scoring_view(observations.view[observations.keypoint])
    return Associations(landmark[keep], observations.keypoint[keep],
                        observations.coordinate[keep], observations.weight[keep])


@torch.no_grad()
def fit_identity(observations, associations, num_landmarks):
    """Contribution-weighted mean descriptor of each landmark (Eq. 4), before normalization."""
    total = torch.zeros(num_landmarks, device="cuda")
    summed = torch.zeros(num_landmarks, observations.descriptors.shape[1], device="cuda")
    for start in range(0, len(associations.landmark), CHUNK):
        chunk = slice(start, start + CHUNK)
        landmark, weight = associations.landmark[chunk].cuda(), associations.weight[chunk].cuda()
        descriptor = observations.descriptors[associations.keypoint[chunk]].cuda()
        summed.index_add_(0, landmark, descriptor * weight[:, None])
        total.index_add_(0, landmark, weight)
    return summed / total[:, None]


def weighted_ridge(descriptors, coordinates, weights, ridge):
    """Batched weighted ridge regression with a free intercept (Eq. 5).

    Inputs are [B, T, D], [B, T, 3] and [B, T]; padded observations have zero weight.
    The dual system is solved when a landmark has fewer observations than dimensions.
    """
    weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
    mean_descriptor = (weights[..., None] * descriptors).sum(-2)
    mean_coordinate = (weights[..., None] * coordinates).sum(-2)
    root = weights.sqrt()[..., None]
    x = (descriptors - mean_descriptor[:, None]) * root
    y = (coordinates - mean_coordinate[:, None]) * root
    if x.shape[1] < x.shape[2]:
        system = x @ x.mT + ridge * torch.eye(x.shape[1], device=x.device)
        slope = x.mT @ torch.linalg.solve(system, y)
    else:
        system = x.mT @ x + ridge * torch.eye(x.shape[2], device=x.device)
        slope = torch.linalg.solve(system, x.mT @ y)
    intercept = mean_coordinate - torch.einsum("bd,bdk->bk", mean_descriptor, slope)
    return torch.cat([intercept[:, None], slope], dim=1)


@torch.no_grad()
def fit_decoders(observations, associations, num_landmarks, ridge):
    """Fit the coordinate function of each landmark, batching similar track lengths."""
    counts = torch.bincount(associations.landmark, minlength=num_landmarks)
    order = torch.argsort(associations.landmark, stable=True)
    offsets = counts.cumsum(0) - counts
    decoders = torch.zeros(num_landmarks, observations.descriptors.shape[1] + 1, 3, device="cuda")
    shorter, longest = 0, 8
    while shorter < int(counts.max()):
        members = torch.where((counts > shorter) & (counts <= longest))[0]
        for batch in members.split(min(128, max(1, CHUNK // longest))):
            slots = torch.arange(longest)[None]
            valid = slots < counts[batch, None]
            take = order[(offsets[batch, None] + slots).clamp_max(len(order) - 1)]
            decoders[batch.cuda()] = weighted_ridge(
                observations.descriptors[associations.keypoint[take]].cuda(),
                associations.coordinate[take].cuda(),
                (associations.weight[take] * valid).cuda(), ridge)
        shorter, longest = longest, 2 * longest
    return decoders


def fit_map(observations, gaussians, indices, ridge, fitting_only=False):
    """Fit identities and decoders of the given Gaussians.

    Also returns the unnormalized mean descriptors, which the map compression needs.
    """
    associations = associations_of(observations, indices, len(gaussians), fitting_only)
    mean_descriptor = fit_identity(observations, associations, len(indices))
    decoders = fit_decoders(observations, associations, len(indices), ridge)
    landmark_map = dict(
        indices=indices, means=gaussians.means[indices.cuda()].cpu(), bases=gaussians.bases[indices.cuda()].cpu(),
        identity=F.normalize(mean_descriptor, dim=-1).cpu(), valid=(mean_descriptor.norm(dim=-1) > 0).cpu(),
        decoder=decoders.half().cpu())
    return landmark_map, mean_descriptor


def decode(landmark_map, landmark, descriptors, radius):
    """Predict the 3D point of each descriptor inside its retrieved region (Eq. 6)."""
    decoder = landmark_map["decoder"][landmark]
    local = decoder[:, 0] + torch.einsum("nd,ndk->nk", descriptors, decoder[:, 1:])
    local = local * (radius / local.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp(max=1.0)
    return landmark_map["means"][landmark] + torch.einsum("nij,nj->ni", landmark_map["bases"][landmark], local)


def spatial_sample(points, scores, count, num_neighbors, seed):
    """Pick the best remaining neighbor around random anchors (Algorithm 2).

    Derived from the landmark sampling of STDLoc and its faiss variant in ULF-Loc.
    """
    count = min(count, len(points))
    if count == len(points):
        return torch.arange(count)
    points = points.numpy()
    index = faiss.IndexFlatL2(points.shape[1])
    index.add(points)
    anchors = np.random.default_rng(seed).choice(len(points), count, replace=False)
    neighbors = torch.from_numpy(index.search(points[anchors], num_neighbors)[1])
    ranking = torch.argsort(scores[neighbors], dim=-1, descending=True, stable=True)

    selected = set()
    for candidates in neighbors.gather(1, ranking).tolist():
        best = next((candidate for candidate in candidates if candidate not in selected), None)
        if best is not None:
            selected.add(best)
    selected = torch.tensor(sorted(selected))
    remaining = scores.index_fill(0, selected, -torch.inf)
    return torch.cat([selected, remaining.topk(count - len(selected)).indices])


@torch.no_grad()
def candidate_pool(observations, gaussians, config, seed):
    """Spatially sample Gaussians that are well observed in the fitting views.

    Returns Gaussian indices and their effective observation counts (Eq. 12).
    """
    view = observations.view[observations.keypoint]
    fitting = ~is_scoring_view(view)
    region, view = observations.region[fitting].cuda(), view[fitting].cuda()
    weight = observations.weight[fitting].cuda()

    def count(ids, values):
        return torch.zeros(len(gaussians), dtype=values.dtype, device="cuda").index_add_(0, ids, values)

    num_observations = count(region, torch.ones_like(region))
    pairs = torch.unique(region * observations.num_views + view)
    num_views = count(torch.div(pairs, observations.num_views, rounding_mode="floor"), torch.ones_like(pairs))
    effective = count(region, weight).square() / count(region, weight.square()).clamp_min(1e-8)
    eligible = torch.where((num_observations >= config.min_observations) & (num_views >= config.min_views)
                           & (effective > config.min_effective_observations))[0]
    if len(eligible) == 0:
        raise ValueError(f"No Gaussian is observed in {config.min_views} fitting views. The first 20 of every "
                         f"100 mapping views are held out, so at least {20 + config.min_views} are needed")
    if len(eligible) < config.num_landmarks:
        print(f"Warning: only {len(eligible)} Gaussians are sufficiently observed")
    support = effective[eligible].cpu()
    chosen = spatial_sample(gaussians.means[eligible].cpu(), support, config.num_candidates,
                            config.num_neighbors, seed)
    return eligible.cpu()[chosen], support[chosen]


@torch.no_grad()
def correspondence_quality(observations, candidates, num_gaussians, config, min_similarity):
    """Score retrieval and coordinate prediction jointly on the scoring views (Eqs. 7 and 8)."""
    bank = {k: v.cuda().float() if v.is_floating_point() else v.cuda() for k, v in candidates.items()}
    num_candidates, num_views = len(bank["indices"]), observations.num_views

    # Keypoints associated with each candidate, encoded as sorted (keypoint, candidate) pairs.
    associations = associations_of(observations, candidates["indices"], num_gaussians)
    scoring = is_scoring_view(observations.view[associations.keypoint])
    pairs = torch.unique((associations.keypoint[scoring] * num_candidates + associations.landmark[scoring]).cuda())
    keypoint, candidate = torch.div(pairs, num_candidates, rounding_mode="floor"), pairs % num_candidates
    view = observations.view.cuda()
    associated = torch.bincount(candidate * num_views + view[keypoint],
                                minlength=num_candidates * num_views).float()
    retrieved, agreement = torch.zeros_like(associated), torch.zeros_like(associated)

    w2c, intrinsics = observations.w2c.cuda(), observations.intrinsics.cuda()
    for keypoint in torch.where(is_scoring_view(observations.view))[0].split(2048):
        descriptors = observations.descriptors[keypoint].cuda()
        pixels, keypoint = observations.pixels[keypoint].cuda(), keypoint.cuda()
        similarity, match = (descriptors @ bank["identity"].T).max(-1)
        points = decode(bank, match, descriptors, config.radius)

        pose, camera = w2c[view[keypoint]], intrinsics[view[keypoint]]
        points = torch.einsum("nij,nj->ni", pose[:, :3, :3], points) + pose[:, :3, 3]
        projected = points[:, :2] / points[:, 2:].clamp_min(1e-8)
        projected = projected * camera[:, [0, 1], [0, 1]] + camera[:, :2, 2]
        error = (projected - pixels).norm(dim=-1)

        pair = keypoint * num_candidates + match
        position = torch.searchsorted(pairs, pair).clamp_max(len(pairs) - 1)
        accepted = similarity > min_similarity
        correct = accepted & (pairs[position] == pair) & (points[:, 2] > 0) & torch.isfinite(error)
        quality = torch.where(correct, torch.exp(-0.5 * (error / config.score_sigma).square()), 0.0)
        cell = match * num_views + view[keypoint]
        retrieved.index_add_(0, cell, accepted.float())
        agreement.index_add_(0, cell, quality)

    # Soft Dice overlap per region and view, averaged over views with a shared prior.
    total = (associated + retrieved).view(num_candidates, num_views)
    observed = total > 0
    overlap = torch.where(observed, 2 * agreement.view_as(total) / total.clamp_min(1.0), 0.0)
    prior = overlap.sum() / observed.sum().clamp_min(1)
    strength = observed.sum(1) + config.score_prior
    score = (overlap.sum(1) + config.score_prior * prior) / strength
    return torch.where(strength > 0, score, prior).cpu()


def build_map(observations, gaussians, config, min_similarity, seed):
    """Correspondence-aware landmark selection and final fitting (Algorithm 1)."""
    indices, support = candidate_pool(observations, gaussians, config, seed)
    print(f"Fitting {len(indices)} candidates")
    candidates, _ = fit_map(observations, gaussians, indices, config.ridge, fitting_only=True)
    print("Scoring correspondences on held-out mapping views")
    quality = correspondence_quality(observations, candidates, len(gaussians), config, min_similarity)

    # Rank by quality, then by effective observation count.
    order = torch.argsort(support, stable=True)
    order = order[torch.argsort(quality[order], stable=True)]
    rank = torch.empty(len(order))
    rank[order] = torch.arange(len(order), dtype=torch.float32)
    chosen = spatial_sample(candidates["means"], rank, config.num_landmarks, config.num_neighbors, seed)
    print(f"Fitting {len(chosen)} landmarks on all mapping views")
    return fit_map(observations, gaussians, indices[chosen], config.ridge)
