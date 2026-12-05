"""Planche: RandomPerlinIntensity (torch noise) on the tumour labels of a LabTissue map.
Columns = settings (threshold, gradient); image = 0.5 + label-wise flat intensities.
  python prototypes/planche_perlin.py LabTissue.nii.gz out.png
"""
import sys, time
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, torch, torchio as tio
from transforms_class.RandomPerlinIntensity import RandomPerlinIntensity

lab = tio.LabelMap(sys.argv[1])
L = lab.data
tum = [27, 28, 29, 30, 31, 39]
rng = np.random.RandomState(0)
lut = torch.tensor(rng.uniform(0.2, 0.8, int(L.max()) + 1), dtype=torch.float32)
for v, m in zip(tum, [0.5, 0.2, 0.8, 0.6, 0.6, 0.1]):
    lut[v] = m
base = lut[L.long()]
idx = torch.nonzero(torch.isin(L[0], torch.tensor(tum)))
c = idx.float().mean(0).round().long().tolist()
sets = [("no Perlin", None), ("thr None, grad 0", dict(threshold=None, p_gradient=0.0)),
        ("thr None, grad 1", dict(threshold=None, p_gradient=1.0)), ("thr 0.25, grad 0", dict(threshold=0.25, p_gradient=0.0)),
        ("thr 0.5, grad 0", dict(threshold=0.5, p_gradient=0.0))]
fig, ax = plt.subplots(2, len(sets), figsize=(3.2 * len(sets), 6.6))
for j, (name, kw) in enumerate(sets):
    s = tio.Subject(synth_mri=tio.ScalarImage(tensor=base.clone(), affine=lab.affine), label_bin=lab)
    t0 = time.time()
    if kw:
        s = RandomPerlinIntensity(label_image_name="label_bin", labels_to_target=tum, scale=20, alpha=0.5,
                                  octaves=12, seed=1, **kw)(s)
    dt = time.time() - t0
    im = s.synth_mri.data[0].numpy()
    h = 45
    for r, sl in enumerate([im[:, :, c[2]], im[:, c[1], :]]):
        cc = (c[0], c[1]) if r == 0 else (c[0], c[2])
        crop = sl[max(0, cc[0] - h):cc[0] + h, max(0, cc[1] - h):cc[1] + h]
        ax[r, j].imshow(np.rot90(crop), cmap="gray", vmin=0, vmax=1)
        ax[r, j].axis("off")
    ax[0, j].set_title(f"{name}\n{dt:.2f} s", fontsize=10)
fig.suptitle("RandomPerlinIntensity (torch noise), alpha 0.5, scale 20, on the tumour labels", fontsize=11)
fig.savefig(sys.argv[2], dpi=100, bbox_inches="tight")
