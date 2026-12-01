"""Feasibility prototype: torch B-spline control points, fixed regions, SVF (diffeomorphic),
radial push with anchor + radius, composition of warps (single label interpolation)."""
import torch, time, torch.nn.functional as F, nibabel as nib, numpy as np, sys
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(0)

def bspline_upsample(cp, shape):
    """cp: (1,3,gz,gy,gx) control-point displacements (voxels). Cubic B-spline tensor-product
    evaluation on the full grid (same model as sitk BSplineTransform)."""
    out = cp
    for d, n in enumerate(shape):
        g = out.shape[2+d]
        # sample positions in control-grid coords (control points span the volume with 1 point of padding)
        t = torch.linspace(1, g-2, n, device=cp.device)
        i = t.floor().long().clamp(1, g-3); u = t - i
        w = torch.stack([(1-u)**3/6, (3*u**3-6*u**2+4)/6, (-3*u**3+3*u**2+3*u+1)/6, u**3/6])  # (4,n)
        idx = torch.stack([i-1, i, i+1, i+2])  # (4,n)
        o = 0
        for k in range(4):
            sel = out.index_select(2+d, idx[k])
            sh = [1]*5; sh[2+d] = n
            o = o + sel * w[k].view(sh)
        out = o
    return out

def blur(x, s):
    if s <= 0: return x
    r = int(3*s); k = torch.exp(-torch.arange(-r, r+1, device=x.device).float()**2/(2*s*s)); k = k/k.sum()
    C = x.shape[1]
    for d in range(3):
        sh = [1,1,1,1,1]; sh[2+d] = -1
        pad = [0]*6; pad[2*(2-d)] = r; pad[2*(2-d)+1] = r
        x = F.conv3d(F.pad(x, pad, mode='replicate'), k.view(sh).repeat(C,1,1,1,1), groups=C)
    return x

def identity(shape, dev):
    zz, yy, xx = torch.meshgrid(*[torch.arange(s, device=dev, dtype=torch.float32) for s in shape], indexing='ij')
    return torch.stack([zz, yy, xx])[None]  # (1,3,D,H,W) voxel coords

def to_norm_grid(coords, shape):
    # voxel coords (1,3,D,H,W) z,y,x -> grid_sample grid (1,D,H,W,3) x,y,z in [-1,1], align_corners=True
    s = torch.tensor(shape, device=coords.device, dtype=torch.float32).view(1,3,1,1,1)
    n = 2*coords/(s-1) - 1
    return n.flip(1).permute(0,2,3,4,1)

def warp(img, disp, mode='bilinear'):
    """pull-back: out(x) = img(x + disp(x)); disp in voxels (1,3,...)"""
    shape = img.shape[2:]
    return F.grid_sample(img, to_norm_grid(identity(shape, img.device)+disp, shape), mode=mode, padding_mode='border', align_corners=True)

def compose(d1, d2):
    """displacement of 'apply d1 then d2' in pull-back convention: out = img(x + d2(x) + d1(x + d2(x)))"""
    return d2 + warp(d1, d2)

def svf_exp(v, steps=6):
    """scaling and squaring: exp of a stationary velocity field -> diffeomorphic displacement"""
    d = v / 2**steps
    for _ in range(steps): d = compose(d, d)
    return d

def jac_det(d):
    g = [torch.gradient(d[0, c], dim=(0,1,2)) for c in range(3)]
    J = torch.stack([torch.stack(gc) for gc in g])  # J[c][dim]
    J = J + torch.eye(3, device=d.device).view(3,3,1,1,1)
    return torch.det(J.permute(2,3,4,0,1))

lab = nib.load('/home/romain.valabregue/synthgen/tests_out/data_allen_1mm/SujAllen_1mm_label_full.nii.gz')
L = torch.from_numpy(np.asarray(lab.dataobj).astype(np.float32)).to(dev)[None, None]
shape = L.shape[2:]; print('label', tuple(shape), 'labels', int(L.max()), dev)

# 1) B-spline control points field (grid spacing 20 vox), amplitude 3 vox
t = time.time()
cp = torch.randn(1,3,*(s//20+3 for s in shape), device=dev)*3
d_cp = bspline_upsample(cp, shape); print('bspline field %.3fs  max|d| %.1f vox  minJ %.2f' % (time.time()-t, d_cp.abs().max(), jac_det(d_cp).min()))

# 2) fixed region: background(0)+ labels given on cmd line treated as fixed
fixed = (L == 0).float()
w = 1 - blur(fixed, 3).clamp(0, 1); w = w*(1-fixed)  # 0 inside fixed, smooth ramp outside
d_fix = d_cp * w
print('fixed region: max|d| inside fixed = %.2e' % (d_fix.abs()*fixed).max())

# 3) radial push: anchor c, radius R, amplitude A, as SVF -> diffeomorphic even at large A
c = torch.tensor([s/2 for s in shape], device=dev).view(1,3,1,1,1); R = 15.0
x = identity(shape, dev) - c; r = x.norm(dim=1, keepdim=True)+1e-6
for A in [5, 15, 30]:
    v = -A * torch.exp(-(r/R)**2) * x / R  # pull-back field pointing to centre => tissue pushed outwards
    t = time.time(); d_push = svf_exp(v); te = time.time()-t
    print('push A=%2d: direct minJ %.2f | SVF minJ %.2f (%.3fs)' % (A, jac_det(v).min(), jac_det(d_push).min(), te))

# 4) composition: 3 successive warps, sequential nearest vs composed single nearest; compare with linear-onehot reference
ds = [svf_exp(bspline_upsample(torch.randn(1,3,*(s//15+3 for s in shape), device=dev)*2, shape)) for _ in range(3)]
seq = L
for d in ds: seq = warp(seq, d, 'nearest')
dc = ds[0]
for d in ds[1:]: dc = compose(dc, d)
one = warp(L, dc, 'nearest')
print('sequential vs composed: %.2f%% voxels differ' % (100*(seq != one).float().mean()))
# thin structure survival: count voxels of each label before/after
def nvox(T): return torch.bincount(T.long().flatten(), minlength=int(L.max())+1).float()
n0, ns, nc = nvox(L), nvox(seq), nvox(one)
m = n0 > 0
print('mean |volume change| per label: sequential %.2f%%, composed %.2f%%' % (100*((ns-n0).abs()/n0)[m].mean(), 100*((nc-n0).abs()/n0)[m].mean()))
