"""Visual check of the step-1 deformation primitives on the Allen 1 mm labels.

Labels of SujAllen_1mm_label_full: 0 background, 1 CSF, 2 WM, 3 cerebellum,
6 lateral-ventricle part, 18 GM (no skull/head in this file).
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch

from torchio_transform.common import (
    DeferredState, Layer, WarpGrid, anchored_velocity, apply_to_labels, control_point_velocity, field_stats,
    finalize, fixed_region_weight, surface_velocity,
)

path = "test_data_synth/contrast_graph_2026-11-26/data_allen_1mm/SujAllen_1mm_label_full.nii.gz"
out_png = sys.argv[1] if len(sys.argv) > 1 else "test_data_synth/spatial/bench_step1/planche_step1.png"
img = nib.load(path)
lab = torch.from_numpy(np.asarray(img.dataobj).astype(np.int16))
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
g = WarpGrid(lab.shape, img.header.get_zooms()[:3], field_spacing_mm=2.0, device=dev)
fixed_w = fixed_region_weight(g, g.to_coarse(lab == 0), ramp_mm=3)
gen = torch.Generator().manual_seed(4)

anchor = (110, 116, 120)  # in the WM of one hemisphere, coronal slice 116
cases = {}
cases["Original"] = None
cases["Points de contrôle\n(20 mm, 3 mm)"] = finalize(control_point_velocity(g, 20, 3, generator=gen), g, fixed_w)
cases["Push ancré\n(R 12 mm, A 6 mm)"] = finalize(anchored_velocity(g, anchor, 12, 6, push=True), g, fixed_w)
cases["Pull ancré\n(R 12 mm, A 4 mm)"] = finalize(anchored_velocity(g, anchor, 12, 4, push=False), g, fixed_w)
from scipy.ndimage import distance_transform_edt
deep = torch.from_numpy(distance_transform_edt(lab.numpy() != 0) > 15)
vent = g.to_coarse(torch.isin(lab, torch.tensor([1, 6])) & deep)  # ventricles = deep CSF
cases["Surface push ventricules\n(A 3 mm, modulé GRF)"] = finalize(
    surface_velocity(g, vent, amplitude_mm=3, band_mm=4, push=True, modulation=0.6, generator=gen), g, fixed_w)
brain = g.to_coarse(~torch.isin(lab, torch.tensor([0, 1])))
cases["Surface pull cerveau\n(LCR élargi, fond fixe)"] = finalize(
    surface_velocity(g, brain, amplitude_mm=3, band_mm=5, push=False, modulation=0.5, generator=gen), g, fixed_w)
wm = g.to_coarse(lab == 2)
cases["Surface push WM\n(GM amincie)"] = finalize(
    surface_velocity(g, wm, amplitude_mm=1.5, band_mm=3, push=True), g, fixed_w)

warped = {k: (lab if d is None else apply_to_labels(lab, d, g)) for k, d in cases.items()}
stats = {k: field_stats(d, g) for k, d in cases.items() if d is not None}

# composition: elastic + ventricles + brain pull + tumour push, then lesion layer, one flush
st = DeferredState(base=lab, grid=g)
for k in ["Points de contrôle\n(20 mm, 3 mm)", "Surface push ventricules\n(A 3 mm, modulé GRF)",
          "Surface pull cerveau\n(LCR élargi, fond fixe)", "Push ancré\n(R 12 mm, A 6 mm)"]:
    st.add_deformation(cases[k])
r = 7
zz, yy, xx = np.indices((2 * r + 1,) * 3)
sphere = torch.from_numpy(((zz - r) ** 2 + (yy - r) ** 2 + (xx - r) ** 2 <= r * r).astype(np.float32))
st.add_layer(Layer(values=sphere, offset=tuple(a - r for a in anchor), soft=True, label=19, name="lesion"))
comp, healthy = st.flush()
warped["Composition des 4 + lésion\n(une seule interpolation)"] = comp
stats["Composition des 4 + lésion\n(une seule interpolation)"] = field_stats(st.displacement, g)

n = len(warped)
fig, axes = plt.subplots(2, n, figsize=(2.6 * n, 6.2))
for j, (k, v) in enumerate(warped.items()):
    a = v.numpy()
    for i, sl in enumerate([a[:, anchor[1], :], a[:, :, anchor[2]]]):
        ax = axes[i, j]
        ax.imshow(np.rot90(sl), cmap="tab20", vmin=0, vmax=19, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        if i == 0:
            title = k
            if k in stats:
                title += f"\nJmin {stats[k]['min_jacobian']:.2f}, max {stats[k]['max_displacement_mm']:.1f} mm"
            ax.set_title(title, fontsize=8)
plt.tight_layout()
plt.savefig(out_png, dpi=150)
print("saved", out_png)
for k, s in stats.items():
    print(k.replace("\n", " "), s)
