"""Rotation-aware near-duplicate search with pHash.

FER2025 contains the creator's rotated augmentation copies (black corners), which plain pHash
does not link. For each query image we hash rotated versions (every 3 degrees in +-45) and take
the minimum Hamming distance to a reference set's plain and mirrored hashes.
Visual check (2026-12-05): rotated distance <= 4 is almost always the same photo; 5-6 mostly not.
"""
import cv2
import numpy as np
import torch

ANGLES = np.arange(-45, 46, 3)


def _bits(gray):
    s = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(s)[:8, :8].flatten()
    return (d > np.median(d[1:])).astype(np.float32) * 2 - 1


def rotated_hashes(X):
    """X: (N,H,W,3) uint8 -> (N, len(ANGLES), 64) +-1 float32."""
    out = np.empty((len(X), len(ANGLES), 64), np.float32)
    for i in range(len(X)):
        g = cv2.cvtColor(np.ascontiguousarray(X[i]), cv2.COLOR_RGB2GRAY)
        c = (g.shape[1] / 2, g.shape[0] / 2)
        for k, a in enumerate(ANGLES):
            M = cv2.getRotationMatrix2D(c, float(a), 1.0)
            out[i, k] = _bits(cv2.warpAffine(g, M, g.shape[::-1], borderMode=cv2.BORDER_CONSTANT, borderValue=0))
    return out


def min_distance(Q, R, Rf, chunk=32):
    """Q: (N,A,64) query rotated hashes; R, Rf: (M,64) reference plain/mirrored +-1 hashes.
    Returns (dist (N,), argmin (N,)): min over angles and mirroring."""
    Q = torch.from_numpy(Q.reshape(-1, 64)); n_a = len(ANGLES)
    R, Rf = torch.as_tensor(R), torch.as_tensor(Rf)
    dist, arg = [], []
    for s in range(0, len(Q), chunk * n_a):
        q = Q[s:s + chunk * n_a]
        d = (64 - torch.maximum(q @ R.T, q @ Rf.T)) / 2
        v, j = d.min(1)
        v, j = v.view(-1, n_a), j.view(-1, n_a)
        k = v.argmin(1)
        dist.append(v.gather(1, k[:, None])[:, 0]); arg.append(j.gather(1, k[:, None])[:, 0])
    return torch.cat(dist).numpy(), torch.cat(arg).numpy()


def matches(Q, R, Rf, thr_rot=4, thr_plain=8, chunk=16):
    """Boolean mask over the reference set: True where a reference image is a copy of some query,
    i.e. within thr_rot of any rotated query hash, or within thr_plain of the unrotated one."""
    k0 = int(np.flatnonzero(ANGLES == 0)[0])
    R, Rf = torch.as_tensor(R), torch.as_tensor(Rf)
    hit = torch.zeros(len(R), dtype=torch.bool)
    for s in range(0, len(Q), chunk):
        q = torch.from_numpy(Q[s:s + chunk])
        n = q.shape[0]
        d = (64 - torch.maximum(q.reshape(-1, 64) @ R.T, q.reshape(-1, 64) @ Rf.T)) / 2
        d = d.view(n, len(ANGLES), -1)
        hit |= (d.min(1).values <= thr_rot).any(0) | (d[:, k0] <= thr_plain).any(0)
    return hit.numpy()
