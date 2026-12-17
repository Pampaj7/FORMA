"""Replay the eval seed-0 CUDA Philox draws on CPU (2048 samples).

ATen CUDA multinomial uses Philox subsequence=sample and offset=0, first
component only; the following rand(2048,2) uses offset=4, first component
per thread. This shape has 4096 threads on the original GPUs. Float32
prefix-sum and geometry arithmetic can still differ across devices.
Reference: pytorch v2.5.0 MultinomialKernel.cu and DistributionTemplates.h.
"""
import numpy as np


def philox4x32(subsequence, block=0, seed=0):
    mask = np.uint64(0xffffffff)
    sub = np.asarray(subsequence, dtype=np.uint64)
    c0 = np.full(sub.shape, block, dtype=np.uint64)
    c1 = np.zeros_like(sub)
    c2, c3 = sub & mask, sub >> np.uint64(32)
    k0, k1 = seed & 0xffffffff, seed >> 32
    for _ in range(10):
        p0 = c0 * np.uint64(0xD2511F53)
        p1 = c2 * np.uint64(0xCD9E8D57)
        c0, c1, c2, c3 = ((p1 >> np.uint64(32)) ^ c1 ^ np.uint64(k0)) & mask, p1 & mask, ((p0 >> np.uint64(32)) ^ c3 ^ np.uint64(k1)) & mask, p0 & mask
        k0, k1 = (k0 + 0x9E3779B9) & 0xffffffff, (k1 + 0xBB67AE85) & 0xffffffff
    return np.stack([c0, c1, c2, c3], axis=-1).astype(np.uint32)


def curand_uniform(x):
    return x.astype(np.float32) * np.float32(2**-32) + np.float32(2**-33)


def install(seed=0):
    import torch
    import point_v3
    assert philox4x32([0]).tolist() == [[1713891541,3781805453,3159862348,2600524760]]
    n = point_v3.N_POINTS
    assert n == 2048
    point_v3.EVAL_SEED = seed
    u_tri = torch.from_numpy(curand_uniform(philox4x32(np.arange(n), seed=seed)[:, 0]))
    r = curand_uniform(philox4x32(np.arange(2*n), block=1, seed=seed)[:, 0])
    r[r == 1] = 0
    bary = torch.from_numpy(r.reshape(n, 2))
    def surface_sample(V, F, Vw, n, generator=None):
        assert V.device.type == 'cpu' and not torch.is_grad_enabled()
        assert n == 2048 and V.dtype == torch.float32
        F = F.long()
        e1, e2 = Vw[F[:, 1]] - Vw[F[:, 0]], Vw[F[:, 2]] - Vw[F[:, 0]]
        a = 0.5 * torch.linalg.cross(e1, e2, dim=-1).norm(dim=-1)
        if not torch.isfinite(a).all() or float(a.sum()) <= 0:
            raise ValueError('invalid surface probabilities')
        prefix = torch.cumsum(a / a.sum(), 0)
        t = torch.searchsorted(prefix, u_tri).clamp(max=len(a)-1)
        r = bary
        s = r[:, 0].sqrt()
        tri = V[F[t]]
        return (1-s)[:,None]*tri[:,0] + (s*(1-r[:,1]))[:,None]*tri[:,1] + (s*r[:,1])[:,None]*tri[:,2]
    point_v3.surface_sample = surface_sample
