"""Coronal planche of the deformation primitives, 4 increasing levels each,
on a subject with skull (Skul_06 at 1 mm, CSF sub-labels: dura, ventricles).

Writes into OUT (default test_data_synth/spatial/step1_primitives_skul06):
  planche_<group>.png, one 4D NIfTI per deformation (original + levels), params.txt.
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

import argparse
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("out", nargs="?", default="test_data_synth/spatial/step1_primitives_skul06_v3")
ap.add_argument("--subject", default="test_data_synth/data/labels_full_1mm/Skul_06_label_full_1mm.nii.gz")
ap.add_argument("--groups", default=None, help="comma separated subset of planche families to run")
ap.add_argument("--field-mm", type=float, default=2.0, help="node spacing of the deformation grid")
ap.add_argument("--labels-csv", default="labelAllen_v1/skull/RL_All_label_remap.csv",
                help="label table (columns label, Name, tissueRegion_Name) used to build the label groups")
args = ap.parse_args()
SUBJ, OUT, CSV = args.subject, args.out, args.labels_csv
os.makedirs(OUT, exist_ok=True)

# label groups from the label table (names, not hard-coded values)
tab = pd.read_csv(CSV)
reg = dict(zip(tab["label"], tab["tissueRegion_Name"]))
names = dict(zip(tab["label"], tab["Name"]))
def ids(cond):
    return sorted(int(k) for k in names if cond(int(k)))
BG = [0]
HEAD = ids(lambda k: reg[k] == "Head")
SKULL = ids(lambda k: reg[k] == "Skull")
DURA = ids(lambda k: names[k] in ("R_Dura", "L_Dura"))
VENT = ids(lambda k: reg[k] == "CSF" and ("ventricle" in names[k] or "aqueduct" in names[k]))
CSF = ids(lambda k: reg[k] == "CSF" and k not in DURA and k not in VENT)
WM = ids(lambda k: reg[k] == "WM")
GM = ids(lambda k: reg[k] == "GM")
CEREB = ids(lambda k: reg[k] in ("Cereb", "Cereb_nu"))
BRAIN = ids(lambda k: k != 0 and reg[k] not in ("Head", "Skull", "CSF", "Lesion", "background"))
INTRACRANIAL = BRAIN + CSF + VENT + DURA

img = nib.load(SUBJ)
lab = torch.from_numpy(np.asarray(img.dataobj).astype(np.int16))
spacing = tuple(float(s) for s in img.header.get_zooms()[:3])
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
g = WarpGrid(lab.shape, spacing, field_spacing_mm=args.field_mm, device=dev)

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
_cache = {}


def W_fixgm():
    """fixed: everything outside the brain + the GM within 1 mm of the CSF (minimum GM thickness)."""
    if "fixgm" not in _cache:
        gm_skin = near_contact(lab, GM, CSF + VENT + DURA, 1.0, spacing)
        _cache["fixgm"] = fixed_region_weight(g, g.to_coarse(~mask_of(lab, BRAIN) | gm_skin), ramp_mm=0.5)
    return _cache["fixgm"]
m_vent = g.to_coarse(mask_of(lab, VENT))
m_head = g.to_coarse(~mask_of(lab, BG))
from torchio_transform.common.fields import closing
# envelope of the brain: ventricles and sulci filled (closing 6 mm), so only the outer surface moves
m_brain = closing(g.to_coarse(mask_of(lab, BRAIN + VENT)) >= 0.5, 6.0, g.spacing).float()
m_wm = g.to_coarse(mask_of(lab, WM))

W_sh = fixed_region_weight(g, g.to_coarse(mask_of(lab, BG + HEAD + SKULL)), ramp_mm=ramp)

FIX_OUT = "fixe : fond, peau, crâne, dure-mère à < 5 mm du crâne"
# groups -> rows: (name, levels, level label, fixed parameters shown in titles, builder(level, gen) -> (velocity, weight), description)
GROUPS = {
    "control_points": [
        ("control_points_grid20", [1, 2, 3, 4], "écart-type", "grid_20 mm",
         lambda a, gen: (control_point_velocity(g, 20, a, generator=gen), W_bg),
         "déformation élastique aléatoire globale (équivalent torch de RandomElasticDeformation) : une grille de "
         "points de contrôle tous les 20 mm (grid_20), chaque point déplacé au hasard ~ N(0, écart-type) dans les "
         "3 directions, B-spline cubique entre les points ; fixe : fond"),
    ],
    "anchored_push": [
        (f"anchored_push_R{R}", [2, 4, 8, 16], "A", f"R {R} mm",
         (lambda R: lambda a, gen: (anchored_velocity(g, anchor, R, a, push=True), W_out))(R),
         f"push radial depuis le point d'ancrage (WM gauche) ; R = {R} mm (rayon où le déplacement est maximal), "
         f"A = déplacement maximal ; {FIX_OUT}")
        for R in (10, 20, 40)
    ],
    "ventricles": [
        (f"surface_push_ventricles_band{b}", [2, 4, 6, 8], "A", f"bande {b} mm, mod 0.5",
         (lambda b: lambda a, gen: (surface_velocity(g, m_vent, a, band_mm=b, push=True, modulation=0.5,
                                                     generator=gen), W_sh))(b),
         f"dilatation des ventricules le long de leur normale ; A = déplacement à la surface, bande = {b} mm "
         f"(décroissance gaussienne : les tissus voisins sont poussés de moins en moins avec la distance), "
         f"modulation 0.5 (A x (1 + 0.5 GRF), variations de 10 mm) ; fixe : fond, peau, crâne seulement")
        for b in (10, 20)
    ] + [
        ("surface_pull_ventricles_band4", [1, 2, 3, 4], "A", "bande 4 mm, mod 0.5",
         lambda a, gen: (surface_velocity(g, m_vent, a, band_mm=4, push=False, modulation=0.5, generator=gen), W_out),
         f"contraction des ventricules ; A, bande 4 mm, modulation 0.5 ; {FIX_OUT}"),
    ],
    "head": [
        (f"surface_pull_head_band{b}_mod0.5", [2, 4, 6, 8], "A", f"bande {b} mm (int.), mod 0.5 (15 mm)",
         (lambda b: lambda a, gen: (surface_velocity(g, m_head, a, band_mm=b, push=False, side="inside",
                                                     modulation=0.5, modulation_size_mm=15, generator=gen), W_in))(b),
         f"contour de la tête tiré vers l'intérieur (peau + crâne amincis) ; A, bande {b} mm côté intérieur, "
         f"modulation spatiale 0.5 (A x (1 + 0.5 GRF), variations de 15 mm : l'amincissement n'est pas homogène) ; "
         f"fixe : tout l'intracrânien")
        for b in (6, 12)
    ],
    "brain": [
        ("surface_pull_brain_band5", [1, 2, 3, 4], "A", "bande 5 mm, mod 0.5",
         lambda a, gen: (surface_velocity(g, m_brain, a, band_mm=5, push=False, modulation=0.5, generator=gen), W_out),
         "enveloppe du cerveau (sillons et ventricules comblés, fermeture 6 mm) tirée vers l'intérieur (espace LCR "
         f"élargi) ; A, bande 5 mm, modulation 0.5 ; {FIX_OUT} (pas encore de recréation de LCR)"),
    ],
    "wm": [
        (f"surface_{kind}_wm_band{b}", [0.5, 1, 2], "A", f"bande {b} mm, mod 0",
         (lambda b, push: lambda a, gen: (surface_velocity(g, m_wm, a, band_mm=b, push=push, generator=gen),
                                          W_notbrain))(b, kind == "push"),
         ("WM dilatée le long de sa normale (GM amincie)" if kind == "push" else
          "WM érodée le long de sa normale (GM, noyaux et cervelet grossissent)") +
         f" ; A, bande {b} mm ; fixe : hors cerveau")
        for kind in ("push", "pull") for b in (3, 6)
    ],
    "wm_fixgm": [
        (f"surface_{kind}_wm_band{b}_fixGM1mm", levels, "A", f"bande {b} mm, fixe LCR + GM 1 mm",
         (lambda b, push: lambda a, gen: (surface_velocity(g, m_wm, a, band_mm=b, push=push, generator=gen),
                                          W_fixgm()))(b, kind == "push"),
         ("WM dilatée (GM amincie)" if kind == "push" else "WM érodée (GM épaissie)") +
         f" le long de sa normale ; A, bande {b} mm, champ lissé ; fixe : hors cerveau (LCR, ventricules, dure-mère...) "
         "+ couche de GM à moins de 1 mm du LCR (épaisseur minimale de GM, interface GM/LCR immobile), rampe 0.5 mm")
        for kind, bands, levels in (("push", (2, 3), [0.5, 1, 1.5]), ("pull", (1.5, 2), [0.5, 1, 1.5])) for b in bands
    ],
    "wm_noreg": [
        (f"surface_{kind}_wm_band{b}_noreg", [0.5, 1, 2], "A", f"bande {b} mm, sans lissage",
         (lambda b, push: lambda a, gen: (surface_velocity(g, m_wm, a, band_mm=b, push=push, regularize_mm=0,
                                                           generator=gen), W_notbrain))(b, kind == "push"),
         ("WM dilatée" if kind == "push" else "WM érodée") +
         f" le long de sa normale, SANS lissage du champ de vitesse (regularize_mm = 0) ; A, bande {b} mm ; fixe : hors cerveau")
        for kind in ("push", "pull") for b in (3, 6)
    ],
}
if args.groups:
    GROUPS = {k: v for k, v in GROUPS.items() if k in args.groups.split(",")}

# display palette (by label group)
colors = ["#1f3b70", "#2ca02c", "#f5f5dc", "#ff7f0e", "#17becf", "#d62728", "#e377c2", "#aec7e8", "#8c8c8c", "#4b6cd6"]
disp_lut = np.full(int(max(names)) + 1, 8, dtype=np.int16)  # 8 = grey (deep nuclei, others)
for grp, col in [(BG, 0), (HEAD, 1), (SKULL, 2), (WM, 3), (GM, 4), (CEREB, 5), (DURA, 6), (CSF, 7), (VENT, 9)]:
    disp_lut[grp] = col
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
    f"Sujet : {SUBJ} ({tuple(lab.shape)}, {spacing} mm)",
    f"Grille des champs : {g.field_spacing_mm} mm -> {g.shape} noeuds ; device {dev}",
    f"Intégration en champ de vitesse (scaling and squaring, 7 pas) ; rampe des régions fixes {ramp} mm",
    f"Coupe coronale affichée : index {y_cor} (axe 1) ; point d'ancrage (voxels) {tuple(round(a, 1) for a in anchor)}",
    "Interpolation des labels : nearest, une seule par volume",
    "",
    f"Labels : table {CSV} (colonne label) ; groupes construits par nom / tissueRegion_Name : "
    f"tête {len(HEAD)} labels, crâne {len(SKULL)}, dure-mère {DURA}, ventricules {len(VENT)}, LCR {len(CSF)}, "
    f"WM {len(WM)}, GM {len(GM)}, cervelet {len(CEREB)}, cerveau {len(BRAIN)}",
    "Sujet : labels complets produits par generate.py --get_label_only (voir test_data_synth/data/labels_full_r025/params.txt), "
    "rééchantillonnés à 1 mm.",
    "",
    "Une planche par famille (planche_<famille>.png). Volumes 4D : <nom>.nii.gz, volume 0 = original, volumes suivants = niveaux ci-dessous",
    "",
]
row_seed = 0
for group, rows in GROUPS.items():
    ncol = 1 + max(len(r[1]) for r in rows)
    fig, axes = plt.subplots(len(rows), ncol, figsize=(ncol * 3.4, len(rows) * 3.9), squeeze=False)
    lines.append(f"===== planche_{group}.png =====")
    for r, (name, levels, unit, fixed_txt, build, desc) in enumerate(rows):
        row_seed += 1
        vols = [lab]
        lines.append(f"[{name}] {desc}")
        show(axes[r, 0], lab, f"{name}\n{fixed_txt}\noriginal")
        for c, a in enumerate(levels):
            gen = torch.Generator().manual_seed(10 + row_seed)  # same random draw across levels: only the intensity changes
            v, w = build(a, gen)
            d = finalize(v, g, w)
            st = field_stats(d, g)
            out = apply_to_labels(lab, d, g)
            vols.append(out)
            changed = 100 * float((out != lab).float().mean())
            show(axes[r, c + 1], out, f"{fixed_txt}\n{unit} = {a} mm\nJmin {st['min_jacobian']:.2f}, max {st['max_displacement_mm']:.1f} mm")
            lines.append(f"    niveau {c + 1}: {fixed_txt}, {unit} = {a} mm -> jacobien min {st['min_jacobian']:.3f}, "
                         f"déplacement max {st['max_displacement_mm']:.2f} mm, voxels changés {changed:.2f} %")
        for c in range(len(levels) + 1, ncol):
            axes[r, c].axis("off")
        nib.save(nib.Nifti1Image(torch.stack(vols, -1).numpy(), img.affine), os.path.join(OUT, f"{name}.nii.gz"))
        lines.append("")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, f"planche_{group}.png"), dpi=100)
    plt.close(fig)
lines.append("Couleurs de la planche : fond bleu foncé, peau vert, crâne beige, dure-mère rose, LCR bleu clair, "
             "ventricules bleu, WM orange, GM cyan, cervelet rouge, noyaux et autres gris")
import shutil
shutil.copy(os.path.abspath(__file__), os.path.join(OUT, os.path.basename(__file__)))
shutil.copy(CSV, OUT)
lines.append(f"Script utilisé (copié ici) : {os.path.basename(__file__)} ; table des labels : {os.path.basename(CSV)}")
lines.append(f"Lancement : cd ~/synthgen && env -u PYTHONPATH PYTHONPATH=$PWD .venv/bin/python prototypes/planche_primitives.py {OUT} --subject {SUBJ} --labels-csv {CSV}")
with open(os.path.join(OUT, "params.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
