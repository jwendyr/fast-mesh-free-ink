"""Quicker mathematics for the mesh-free ink method, with the same results up to rounding.

- largest_eig: the largest eigenvalue, its gap and its direction for a field of symmetric 3x3 matrices in closed form, on the GPU,
  instead of an iterative solver on the CPU;
- structure_tensor: blur and halving in one strided pass per axis instead of a blur at full resolution, which is the same sum of voxels;
- directions: every tensor is computed once and kept as its six different entries;
- Reader: the ink network compiled by PyTorch, in the half precision that the hardware has natively."""
import math

import torch
import torch.nn.functional as F

PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))                 # order of the six entries: zz, yy, xx, zy, zx, yx


def gauss(s, dev):
    r = max(1, int(3 * s + 0.5)); x = torch.arange(-r, r + 1, device=dev, dtype=torch.float32); k = torch.exp(-0.5 * (x / s) ** 2); return k / k.sum()


def along(v, k, ax, stride=1, pad=None):
    """one-dimensional filter k along axis ax (2, 3, 4) of v (N,1,D,H,W); the border voxel is repeated, or zeros with pad="zeros" """
    r = (len(k) - 1) // 2; shape = [1, 1, 1, 1, 1]; shape[ax] = len(k); st = [1, 1, 1]; st[ax - 2] = stride
    p = [0] * 6; p[2 * (4 - ax)] = p[2 * (4 - ax) + 1] = r
    return F.conv3d(F.pad(v, p) if pad == "zeros" else F.pad(v, p, mode="replicate"), k.view(shape), stride=st)


def structure_tensor(x, sig_grad, sig_int, inside):
    """the six entries (6,D/4,H/4,W/4) of the smoothed structure tensor of x (D,H,W)"""
    k = gauss(sig_grad, x.device); k = 0.5 * (F.pad(k, (0, 1)) + F.pad(k, (1, 0)))       # Gaussian, then mean of two voxels
    v = x[None, None]
    for ax in (2, 3, 4): v = along(v, k, ax, 2)
    g = []
    for ax in (2, 3, 4):
        p = [0] * 6; p[2 * (4 - ax)] = p[2 * (4 - ax) + 1] = 1; q = F.pad(v, p, mode="replicate"); n = q.shape[ax]
        g.append((q.narrow(ax, 2, n - 2) - q.narrow(ax, 0, n - 2)) * inside)
    J = torch.cat([F.avg_pool3d(g[a] * g[b], 2) for a, b in PAIRS]); k = gauss(sig_int / 4, x.device)
    for ax in (2, 3, 4): J = along(J, k, ax)
    return J[:, 0]


def largest_eig(J):
    """J (6,...) entries of symmetric 3x3 matrices. Returns the unit eigenvector (3,...) of the largest eigenvalue and the gap to the
    second one. Trigonometric solution in double precision; the vector is the longest cross product of two rows of A - l1*I. Where
    the two largest eigenvalues coincide the direction is undefined for any solver, and the gap, which is its weight, is zero."""
    a, b, c, d, e, f = J.double(); q = (a + b + c) / 3; a0, b0, c0 = a - q, b - q, c - q
    p = torch.sqrt((a0 * a0 + b0 * b0 + c0 * c0 + 2 * (d * d + e * e + f * f)) / 6); s = p.clamp_min(1e-100)
    det = a0 * (b0 * c0 - f * f) - d * (d * c0 - f * e) + e * (d * f - b0 * e)
    phi = torch.acos((det / (2 * s ** 3)).clamp(-1, 1)) / 3; l1 = 2 * p * torch.cos(phi); l3 = 2 * p * torch.cos(phi + 2 * math.pi / 3)
    a1, b1, c1 = a0 - l1, b0 - l1, c0 - l1
    V = torch.stack([torch.stack([d * f - e * b1, e * d - a1 * f, a1 * b1 - d * d]),            # rows 1 x 2, 1 x 3, 2 x 3
                     torch.stack([d * c1 - e * f, e * e - a1 * c1, a1 * f - d * e]),
                     torch.stack([b1 * c1 - f * f, f * e - d * c1, d * f - b1 * e])])
    m = (V * V).sum(1); i = m.argmax(0); v = V.gather(0, i[None, None].expand(1, 3, *i.shape))[0]; m = m.amax(0)
    v = v / torch.sqrt(m).clamp_min(1e-300); v[0] = torch.where(m > 0, v[0], 1.0)
    return v.float(), (2 * l1 + l3).clamp_min(0).float()                 # l1 - l2 with l2 = -l1 - l3


def eig_lapack(J):
    """the same with the iterative solver on the CPU (the reference)"""
    M = torch.stack([J[0], J[3], J[4], J[3], J[1], J[5], J[4], J[5], J[2]], -1).reshape(*J.shape[1:], 3, 3)
    ev, vec = torch.linalg.eigh(M.double().cpu()); return vec[..., 2].float().to(J.device).movedim(-1, 0), (ev[..., 2] - ev[..., 1]).float().to(J.device)


def directions(x, steady=True, tensor=None, eig=largest_eig, sigma=4.0):
    """x (256,256,256) CT. Returns (normals, confidence) as in the original method, which orient the crop, and those along which the
    layers are unrolled: the same pair, or with steady=True the steadier ones. For these the structure tensor is taken at twice the
    scale, normalised to trace one, made traceless, and smoothed with a Gaussian of `sigma` cells (one cell = 4 voxels)."""
    if tensor is None:
        inside = (F.avg_pool3d((x[None, None] > 0).float(), 2) > 0.99).float(); inside = -F.max_pool3d(-inside, 5, 1, 2)   # no gradients at the masked border
        field = lambda a, b: structure_tensor(x, a, b, inside)
    else:
        def field(a, b): M = tensor(x, a, b); return torch.stack([M[..., i, j] for i, j in PAIRS])
    A = field(1.0, 4.0); t1 = A[:3].sum(0); inner = t1 > 0.02 * t1[t1 > 0].median() if (t1 > 0).any() else t1 > 0
    n0, c0 = eig(A / (t1 + 1e-6)); c0 = c0 * inner
    if not steady: return (n0, c0), (n0, c0)
    B = field(2.0, 8.0); t2 = B[:3].sum(0); known = t2 > 0.02 * t2[t2 > 0].median() if (t2 > 0).any() else t2 > 0; B = B / (t2 + 1e-6) * known
    B[:3] -= B[:3].sum(0) * inner / 3
    r = int(3 * sigma) + 1; g = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device) / sigma) ** 2); g = g / g.sum(); y = B[:, None]
    for ax in (2, 3, 4): y = along(y, g, ax, pad="zeros")
    n, c = eig(y[:, 0]); c = c * known
    return (n0, c0), (n, c * (c0.median() / c.median().clamp_min(1e-6)))


def reader_dtype(device):
    """half precision that the device computes natively: bfloat16 on newer GPUs and some CPUs, float16 on older GPUs such as the T4"""
    if torch.device(device).type != "cuda":                              # None: full precision
        c = torch.backends.cpu.get_cpu_capability(); has = getattr(torch.cpu, "_is_avx512_bf16_supported", lambda: False)
        return torch.bfloat16 if "AVX512" in c and has() else None
    return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16


class Reader:
    """the ink network in channels-last layout, compiled at the first call; if the machine cannot compile it, it runs as it is"""

    def __init__(self, net, device):
        if torch.device(device).type == "cuda": torch.backends.cuda.matmul.fp32_precision = "high"; torch.backends.cudnn.benchmark = True
        net.depth_fusion.to(memory_format=torch.channels_last_3d); net.network.to(memory_format=torch.channels_last); self.net = net
        self.run = torch.compile(self.plain); self.tried = False

    def plain(self, x):
        o = self.net.network(self.net.depth_fusion(x).contiguous(memory_format=torch.channels_last)); o = o["ink"] if isinstance(o, dict) else o
        return o[0] if isinstance(o, (list, tuple)) else o

    def __call__(self, x):
        x = x.contiguous(memory_format=torch.channels_last_3d)
        if self.tried: return self.run(x)
        self.tried = True
        try: return self.run(x)
        except torch.OutOfMemoryError: raise
        except Exception as e:                                          # no compiler, for example
            print(f"torch.compile is not available here ({type(e).__name__}); the reader runs uncompiled", flush=True); self.run = self.plain; return self.run(x)
