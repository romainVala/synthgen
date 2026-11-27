"""Coronal planche of the deformation primitives, 4 increasing levels each,
on a subject with skull (Skul_06 at 1 mm, CSF sub-labels: dura, ventricles).

Writes into OUT (default test_data_synth/spatial/step1_primitives_skul06):
  planche.png, one 4D NIfTI per deformation (original + 4 levels), params.txt.
"""
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import nibabel as nib
import numpy as np
import torch

from torchio_transform.common import (
    WarpGrid, anchored_velocity, apply_to_labels, control_point_velocity, field_stats, finalize,
    fixed_region_weight, surface_velocity,
)
from torchio_transform.common.labels import mask_of, near_contact

SUBJ = "test_data_synth/data/Skul_06_1mm_detail.nii.gz"
OUT = sys.argv[1] if len(sys.argv) > 1 else "test_data_synth/spatial/step1_primitives_skul06"
os.makedirs(OUT, exist_ok=True)

BG, HEAD, SKULL, WM = [0], [4], [19], [2]
DURA = [103, 104]
CSF = [1, 101, 102, 105, 106]
VENT = list(range(107, 129))
BRAIN = [2, 3] + list(range(5, 19))
INTRACRANIAL = BRAIN + CSF + VENT + DURA

img = nib.load(SUBJ)
lab = torch.from_numpy(np.asarray(img.dataobj).astype(np.int16))
spacing = tuple(float(s) for s in img.header.get_zooms()[:3])
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
g = WarpGrid(lab.shape, spacing, field_spacing_mm=2.0, device=dev)

dura_skull = near_contact(lab, DURA, SKULL, 5.0, spacing)  # dura within 5 mm of the skull: fixed
outer_fixed = mask_of(lab, BG + HEAD + SKULL) | dura_skull

vent_idx = torch.nonzero(mask_of(lab, VENT)).float()
y_cor = int(vent_idx[:, 1].median())  # coronal slice through the ventricles
wm_sl = torch.nonzero(mask_of(lab[:, y_cor, :], WM)).float()
left = wm_sl[wm_sl[:, 0] < wm_sl[:, 0].median()]
anchor = (float(left[:, 0].median()), float(y_cor), float(left[:, 1].quantile(0.7)))

ramp = 3.0
W_bg = fixed_region_weight(g, g.to_coarse(mask_of(lab, BG)), ramp_mm=ramp)
W_out = fixed_region_weight(g, g.to_coarse(outer_fixed), ramp_mm=ramp)
W_in = fixed_region_weight(g, g.to_coarse(mask_of(lab, INTRACRANIAL)), ramp_mm=ramp)  # background is free: it fills
W_notbrain = fixed_region_weight(g, g.to_coarse(~mask_of(lab, BRAIN)), ramp_mm=1.0)
m_vent = g.to_coarse(mask_of(lab, VENT))
m_head = g.to_coarse(~mask_of(lab, BG))
from torchio_transform.common.fields import closing
# envelope of the brain: ventricles and sulci filled (closing 6 mm), so only the outer surface moves
m_brain = closing(g.to_coarse(mask_of(lab, BRAIN + VENT)) >= 0.5, 6.0, g.spacing).float()
m_wm = g.to_coarse(mask_of(lab, WM))

W_wm = fixed_region_weight(g, g.to_coarse(mask_of(lab, WM)), ramp_mm=ramp)

# (name, levels, level label, fixed parameters (shown in the titles), builder(level, generator) -> (velocity, weight), description)
CASES = [
    ("control_points", [1, 2, 3, 4], "écart-type", "grille 20 mm",
     lambda a, gen: (control_point_velocity(g, 20, a, generator=gen), W_bg),
     "points de contrôle : grille tous les 20 mm (grid_20), déplacement de chaque point ~ N(0, écart-type), "
     "B-spline entre les points ; fixe : fond"),
    ("anchored_push", [2, 4, 6, 8], "A", "R 15 mm",
     lambda a, gen: (anchored_velocity(g, anchor, 15, a, push=True), W_out),
     "push radial depuis le point d'ancrage (WM gauche) ; R = 15 mm (rayon où le déplacement est max), "
     "A = déplacement max ; fixe : fond, peau, crâne, dure-mère à < 5 mm du crâne"),
    ("anchored_pull", [2, 4, 6, 8], "A", "R 15 mm",
     lambda a, gen: (anchored_velocity(g, anchor, 15, a, push=False), W_out),
     "pull radial vers le point d'ancrage ; R = 15 mm ; même région fixe"),
    ("surface_push_ventricles", [1, 2, 3, 4], "A", "bande 4 mm, modulation 0.5",
     lambda a, gen: (surface_velocity(g, m_vent, a, band_mm=4, push=True, modulation=0.5, generator=gen), W_out),
     "dilatation des ventricules le long de leur normale ; A = déplacement à la surface, bande = 4 mm "
     "(décroissance gaussienne de part et d'autre de la surface), modulation = 0.5 (A x (1 + 0.5 GRF), "
     "taille des variations 10 mm) ; même région fixe"),
    ("surface_pull_ventricles", [1, 2, 3, 4], "A", "bande 4 mm, modulation 0.5",
     lambda a, gen: (surface_velocity(g, m_vent, a, band_mm=4, push=False, modulation=0.5, generator=gen), W_out),
     "contraction des ventricules ; A, bande 4 mm, modulation 0.5 ; même région fixe"),
    ("surface_pull_head_band4", [2, 4, 6, 8], "A", "bande 4 mm, mod 0, fixe intracrânien",
     lambda a, gen: (surface_velocity(g, m_head, a, band_mm=4, push=False, generator=gen), W_in),
     "contour de la tête tiré vers l'intérieur ; A, bande 4 mm (version précédente : à 6-13 mm de profondeur, "
     "là où est le crâne, le facteur gaussien vaut ~0.1, donc le crâne bouge peu) ; fixe : tout l'intracrânien"),
    ("surface_pull_head_band12", [2, 4, 6, 8], "A", "bande 12 mm (intérieur), fixe intracrânien",
     lambda a, gen: (surface_velocity(g, m_head, a, band_mm=12, push=False, side="inside", generator=gen), W_in),
     "contour de la tête tiré vers l'intérieur ; A, bande 12 mm côté intérieur (couvre peau + crâne) ; "
     "fixe : tout l'intracrânien (LCR, dure-mère, cerveau)"),
    ("surface_pull_head_fixWM", [2, 4, 6, 8], "A", "bande 12 mm (intérieur), fixe WM seule",
     lambda a, gen: (surface_velocity(g, m_head, a, band_mm=12, push=False, side="inside", generator=gen), W_wm),
     "contour de la tête tiré vers l'intérieur ; A, bande 12 mm côté intérieur ; fixe : WM seulement "
     "(peau, crâne, dure-mère, LCR et GM peuvent se comprimer)"),
    ("surface_pull_brain", [1, 2, 3, 4], "A", "bande 5 mm, modulation 0.5",
     lambda a, gen: (surface_velocity(g, m_brain, a, band_mm=5, push=False, modulation=0.5, generator=gen), W_out),
     "enveloppe du cerveau (sillons et ventricules comblés, fermeture 6 mm) tirée vers l'intérieur "
     "(espace LCR élargi, préfigure ExpandCSF) ; A, bande 5 mm, modulation 0.5 ; fixe : fond, peau, crâne, "
     "dure-mère à < 5 mm du crâne (pas encore de recréation de LCR)"),
    ("surface_push_wm", [0.5, 1, 1.5, 2], "A", "bande 3 mm, modulation 0",
     lambda a, gen: (surface_velocity(g, m_wm, a, band_mm=3, push=True, generator=gen), W_notbrain),
     "WM dilatée le long de sa normale (GM amincie) ; A, bande 3 mm ; fixe : hors cerveau"),
]

# display palette
pal = {0: "#1f3b70", 4: "#2ca02c", 19: "#f5f5dc", 2: "#ff7f0e", 5: "#17becf", 3: "#d62728", 6: "#9467bd"}
for v in DURA:
    pal[v] = "#e377c2"
for v in CSF:
    pal[v] = "#aec7e8"
for v in VENT:
    pal[v] = "#4b6cd6"
disp_lut = np.full(256, 9, dtype=np.int16)
colors = ["#1f3b70", "#2ca02c", "#f5f5dc", "#ff7f0e", "#17becf", "#d62728", "#9467bd", "#e377c2", "#aec7e8", "#8c8c8c", "#4b6cd6"]
order = {"#1f3b70": 0, "#2ca02c": 1, "#f5f5dc": 2, "#ff7f0e": 3, "#17becf": 4, "#d62728": 5, "#9467bd": 6,
         "#e377c2": 7, "#aec7e8": 8, "#4b6cd6": 10}
for v, c in pal.items():
    disp_lut[v] = order[c]
cmap = ListedColormap(colors)


nz = torch.nonzero(lab[:, y_cor, :] != 0)
crop = (slice(max(0, int(nz[:, 0].min()) - 3), int(nz[:, 0].max()) + 4),
        slice(max(0, int(nz[:, 1].min()) - 3), int(nz[:, 1].max()) + 4))


def show(ax, vol, title):
    sl = disp_lut[vol[:, y_cor, :][crop].numpy().astype(np.int64)]
    ax.imshow(np.rot90(sl), cmap=cmap, vmin=0, vmax=len(colors) - 1, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=9)


lines = [
    f"Test : primitives de déformation torch, 4 niveaux croissants par déformation",
    f"Date : {time.strftime('%Y-%m-%d %H:%M')}",
    f"Sujet : {SUBJ} ({tuple(lab.shape)}, {spacing} mm ; LCR détaillé : dure-mère 103/104, ventricules 107-128)",
    f"Grille des champs : {g.field_spacing_mm} mm -> {g.shape} noeuds ; device {dev}",
    f"Intégration en champ de vitesse (scaling and squaring, 7 pas) ; rampe des régions fixes {ramp} mm",
    f"Coupe coronale affichée : index {y_cor} (axe 1) ; point d'ancrage (voxels) {tuple(round(a, 1) for a in anchor)}",
    "Interpolation des labels : nearest, une seule par volume",
    "",
    "Labels du sujet (table complète dans Skul_06_1mm_detail_labels.csv) : labels tissueRegion de "
    "Skul_06_r025s05_remap_tissueRegion_RL_All_label (0 fond, 2 WM, 4 Head, 5 GM, 6 Cereb, 7-18 noyaux, 19 Skull) ; "
    "les voxels LCR (label 1) sont remplacés par 100 + le sous-label de Skul_06_region/r025s00_crop_CSF : "
    "101 R_CSF, 102 L_CSF, 103 R_Dura, 104 L_Dura, 105/106 vasculaire, 107-122 ventricules, 123-128 plexus choroïdes",
    "Sujet à 1 mm obtenu par sous-échantillonnage (1 voxel sur 4) du 0,25 mm.",
    "",
    "Volumes 4D : <nom>.nii.gz, volume 0 = original, volumes 1-4 = niveaux ci-dessous",
    "",
]
fig, axes = plt.subplots(len(CASES), 5, figsize=(5 * 3.4, len(CASES) * 3.8))
for r, (name, levels, unit, fixed_txt, build, desc) in enumerate(CASES):
    vols = [lab]
    lines.append(f"[{name}] {desc}")
    show(axes[r, 0], lab, f"{name}\n{fixed_txt}\noriginal")
    for c, a in enumerate(levels):
        gen = torch.Generator().manual_seed(10 + r)  # same random draw across levels: only the intensity changes
        v, w = build(a, gen)
        d = finalize(v, g, w)
        st = field_stats(d, g)
        out = apply_to_labels(lab, d, g)
        vols.append(out)
        changed = 100 * float((out != lab).float().mean())
        show(axes[r, c + 1], out, f"{fixed_txt}\n{unit} = {a} mm\nJmin {st['min_jacobian']:.2f}, max {st['max_displacement_mm']:.1f} mm")
        lines.append(f"    niveau {c + 1}: {fixed_txt}, {unit} = {a} mm -> jacobien min {st['min_jacobian']:.3f}, "
                     f"déplacement max {st['max_displacement_mm']:.2f} mm, voxels changés {changed:.2f} %")
    nib.save(nib.Nifti1Image(torch.stack(vols, -1).numpy(), img.affine), os.path.join(OUT, f"{name}.nii.gz"))
    lines.append("")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "planche.png"), dpi=110)
lines.append("Couleurs de la planche : fond bleu foncé, peau vert, crâne beige, dure-mère rose, LCR bleu clair, "
             "ventricules bleu, WM orange, GM cyan, cervelet rouge/violet, autres gris")
import shutil
shutil.copy(os.path.abspath(__file__), os.path.join(OUT, os.path.basename(__file__)))
shutil.copy(SUBJ.replace(".nii.gz", "_labels.csv"), OUT)
lines.append(f"Script utilisé (copié ici) : {os.path.basename(__file__)} ; table des labels du sujet : "
             f"{os.path.basename(SUBJ.replace('.nii.gz', '_labels.csv'))}")
lines.append("Lancement : cd ~/synthgen && env -u PYTHONPATH PYTHONPATH=$PWD .venv/bin/python prototypes/planche_primitives.py [OUT]")
with open(os.path.join(OUT, "params.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
