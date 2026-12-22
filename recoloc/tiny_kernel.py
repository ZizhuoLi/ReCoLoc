"""Fused top-1 retrieval and coordinate decoding for tiny maps, written in Triton."""
import torch
import triton
import triton.language as tl


@triton.jit
def _retrieve(QUERY, KEYS, SCORE, INDEX, num_queries: tl.constexpr, num_keys: tl.constexpr,
              dim: tl.constexpr, num_blocks: tl.constexpr, BLOCK_Q: tl.constexpr,
              BLOCK_K: tl.constexpr, BLOCK_D: tl.constexpr):
    """Best key of each query within one block of keys."""
    q = tl.program_id(0) * BLOCK_Q + tl.arange(0, BLOCK_Q)
    k = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    d = tl.arange(0, BLOCK_D)
    query = tl.load(QUERY + q[:, None] * dim + d[None, :], (q[:, None] < num_queries) & (d[None, :] < dim), other=0)
    keys = tl.load(KEYS + d[:, None] * num_keys + k[None, :], (d[:, None] < dim) & (k[None, :] < num_keys), other=0)
    scores = tl.dot(query.to(tl.float16), keys.to(tl.float16))
    scores = tl.where(k[None, :] < num_keys, scores, float("-inf"))
    index = tl.argmax(scores, 1, tie_break_left=True) + tl.program_id(1) * BLOCK_K
    tl.store(SCORE + q * num_blocks + tl.program_id(1), tl.max(scores, 1), q < num_queries)
    tl.store(INDEX + q * num_blocks + tl.program_id(1), index, q < num_queries)


@triton.jit
def _merge_and_decode(QUERY, SCORE, INDEX, SLOPE, SCALE, BIAS, MEANS, BASES, MATCH, KEEP, POINTS,
                      min_similarity, radius, num_queries: tl.constexpr, dim: tl.constexpr,
                      num_blocks: tl.constexpr, BLOCK_Q: tl.constexpr, BLOCK_D: tl.constexpr,
                      BLOCK_B: tl.constexpr):
    """Reduce over the key blocks and evaluate the decoder of the best key."""
    q = tl.program_id(0) * BLOCK_Q + tl.arange(0, BLOCK_Q)
    b = tl.arange(0, BLOCK_B)
    d = tl.arange(0, BLOCK_D)
    in_blocks = (q[:, None] < num_queries) & (b[None, :] < num_blocks)
    scores = tl.load(SCORE + q[:, None] * num_blocks + b[None, :], in_blocks, other=float("-inf"))
    indices = tl.load(INDEX + q[:, None] * num_blocks + b[None, :], in_blocks, other=0)
    best = tl.argmax(scores, 1, tie_break_left=True)
    match = tl.sum(tl.where(b[None, :] == best[:, None], indices, 0), 1)
    keep = tl.max(scores, 1) > min_similarity

    in_query = (q[:, None] < num_queries) & (d[None, :] < dim)
    query = tl.load(QUERY + q[:, None] * dim + d[None, :], in_query, other=0)
    slope = SLOPE + match[:, None] * dim * 3 + d[None, :] * 3
    w0 = tl.load(slope, in_query, other=0).to(tl.float32)
    w1 = tl.load(slope + 1, in_query, other=0).to(tl.float32)
    w2 = tl.load(slope + 2, in_query, other=0).to(tl.float32)
    w0 = w0 * tl.load(SCALE + match * 3, q < num_queries, other=0).to(tl.float32)[:, None]
    w1 = w1 * tl.load(SCALE + match * 3 + 1, q < num_queries, other=0).to(tl.float32)[:, None]
    w2 = w2 * tl.load(SCALE + match * 3 + 2, q < num_queries, other=0).to(tl.float32)[:, None]
    y0 = tl.sum(query * w0, 1) + tl.load(BIAS + match * 3, q < num_queries, other=0).to(tl.float32)
    y1 = tl.sum(query * w1, 1) + tl.load(BIAS + match * 3 + 1, q < num_queries, other=0).to(tl.float32)
    y2 = tl.sum(query * w2, 1) + tl.load(BIAS + match * 3 + 2, q < num_queries, other=0).to(tl.float32)
    shrink = tl.minimum(1.0, radius / tl.maximum(tl.sqrt(y0 * y0 + y1 * y1 + y2 * y2), 1e-8))
    y0 *= shrink
    y1 *= shrink
    y2 *= shrink
    for axis in tl.static_range(3):
        point = tl.load(MEANS + match * 3 + axis, q < num_queries, other=0)
        point += tl.load(BASES + match * 9 + axis * 3, q < num_queries, other=0) * y0
        point += tl.load(BASES + match * 9 + axis * 3 + 1, q < num_queries, other=0) * y1
        point += tl.load(BASES + match * 9 + axis * 3 + 2, q < num_queries, other=0) * y2
        tl.store(POINTS + q * 3 + axis, point, q < num_queries)
    tl.store(MATCH + q, match, q < num_queries)
    tl.store(KEEP + q, keep, q < num_queries)


class TinyKernel:
    def __init__(self, landmark_map, min_similarity, radius):
        self.map = {name: tensor.contiguous() for name, tensor in landmark_map.items()}
        self.keys = self.map["identity"].T.contiguous()
        self.min_similarity, self.radius = float(min_similarity), float(radius)

    def __call__(self, query):
        """Match projected descriptors [Q, R]; return landmark rows, a validity mask and 3D points."""
        query = query.contiguous()
        num_queries, dim = query.shape
        num_keys = self.keys.shape[1]
        num_blocks = triton.cdiv(num_keys, 128)
        score = torch.empty((num_queries, num_blocks), device=query.device)
        index = torch.empty((num_queries, num_blocks), device=query.device, dtype=torch.int32)
        match = torch.empty(num_queries, device=query.device, dtype=torch.int64)
        keep = torch.empty(num_queries, device=query.device, dtype=torch.bool)
        points = torch.empty((num_queries, 3), device=query.device)
        block_dim = triton.next_power_of_2(dim)
        _retrieve[(triton.cdiv(num_queries, 16), num_blocks)](
            query, self.keys, score, index, num_queries, num_keys, dim, num_blocks,
            BLOCK_Q=16, BLOCK_K=128, BLOCK_D=block_dim, num_warps=4, num_stages=1)
        _merge_and_decode[(triton.cdiv(num_queries, 16),)](
            query, score, index, self.map["slope"], self.map["scale"], self.map["bias"],
            self.map["means"], self.map["bases"], match, keep, points, self.min_similarity, self.radius,
            num_queries, dim, num_blocks, BLOCK_Q=16, BLOCK_D=block_dim,
            BLOCK_B=triton.next_power_of_2(num_blocks), num_warps=4, enable_fp_fusion=False)
        return match, keep, points
