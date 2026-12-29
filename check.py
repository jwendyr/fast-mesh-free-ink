"""Compare the faster mathematics with the reference on a synthetic crop of bent sheets: python check.py [cuda]"""
import sys, time
from pathlib import Path

import torch

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent / "tang")]
import fast_math
from ink3d_lift import tensor_field

dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"; torch.manual_seed(0); a = torch.arange(256, device=dev).float()
z, y, x = torch.meshgrid(a, a, a, indexing="ij"); r = torch.sqrt((x + 300) ** 2 + (y - 100) ** 2 + (0.2 * z) ** 2)
ct = (120 + 70 * torch.sin(r / 3) + 15 * torch.randn_like(r)).clamp(1, 255).round(); ct[:, :40] = 0                 # a masked border
sync = (lambda: torch.cuda.synchronize()) if dev.startswith("cuda") else (lambda: None); fast_math.directions(ct); sync()
t = time.time(); ref = fast_math.directions(ct, True, tensor_field, fast_math.eig_lapack); sync(); t1 = time.time(); new = fast_math.directions(ct); sync(); t2 = time.time()
for name, (n, c), (m, d) in zip(("crop direction", "steadier direction"), ref, new):
    angle = torch.rad2deg(torch.asin(torch.linalg.cross(n.double(), m.double(), dim=0).norm(dim=0).clamp(0, 1)))[c > 0.01].max().item(); gap = (c - d).abs().max().item()
    print(f"{name}: largest angle {angle:.1e} degrees, largest confidence difference {gap:.1e}")
    if not (angle <= 0.01 and gap <= 1e-4): raise SystemExit("FAILED")
print(f"reference {t1 - t:.2f} s, fast {t2 - t1:.2f} s\npassed")
