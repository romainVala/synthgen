"""Migration ponctuelle : tables d'atlas des parcellations ajoutées en couches (27/12/2026).

- FS_DKT : cortex DKT de FastSurfer (aparc.DKTatlas+aseg, 1000-2999) + hippocampe et amygdale aseg ;
- CerebNet : lobules du cervelet (601-632) ;
- HypVINN : hypothalamus (961-984, seulement les labels qui touchent le tissu HypoThal) ;
- SIAM_GM_Allen : région GM_allen de SIAM (132 labels, mêmes noms que l'atlas Allen : on reprend ses structures) ;
- FS_WM (01/01/2027) : SB FastSurfer détaillée = wmparc (wm-lh/rh-<DKT> 3xxx/4xxx, non segmentée 5001/5002) + SB du
  cervelet, tronc, VentralDC, chiasma, corps calleux d'aseg + moelle (Spinal-Cord) et nerfs optiques (N.opticus de
  HypVINN), labels fixés sur WM_head et nerve_II_optic de l'AssN que FastSurfer ne voit pas.

Le côté et la relation suivent atlas_<atlas>.tsv (voir README). « part » quand le label n'est qu'une partie du
nœud (lobule CerebNet d'un seul hémisphère, gyrus DKT découpé autrement que l'arbre Allen).

    python layer_atlases.py --fs-lut .../FreeSurferColorLUT_names.tsv --siam .../siam_reg_GM_Allen.tsv --out ../tables
"""
import argparse
import csv
import re
from pathlib import Path

FIELDS = ["index", "name", "structure", "side", "relation", "note"]

# DKT (Klein & Tourville 2012) -> nœud de l'arbre
DKT = {
    "caudalanteriorcingulate": ("CgGr", "part", "partie caudale du cingulaire antérieur"),
    "caudalmiddlefrontal": ("MFG", "part", ""),
    "cuneus": ("Cun", "=", ""),
    "entorhinal": ("APH", "part", "cortex entorhinal"),
    "fusiform": ("FuG", "=", ""),
    "inferiorparietal": ("IPL", "part", "gyrus angulaire ; le supramarginal est à part"),
    "inferiortemporal": ("ITG", "=", ""),
    "isthmuscingulate": ("IsCPH", "=", ""),
    "lateraloccipital": ("OccL", "part", "gyrus occipitaux latéraux (IOG + SOG)"),
    "lateralorbitofrontal": ("FroL", "part", "orbitofrontal latéral"),
    "lingual": ("LiG", "=", ""),
    "medialorbitofrontal": ("FroL", "part", "orbitofrontal médian (MOrG + ReG)"),
    "middletemporal": ("MTG", "=", ""),
    "parahippocampal": ("PHG", "part", "sans l'entorhinal"),
    "paracentral": ("PCL", "=", ""),
    "parsopercularis": ("IFG", "part", ""),
    "parsorbitalis": ("IFG", "part", ""),
    "parstriangularis": ("IFG", "part", ""),
    "pericalcarine": ("OccL", "part", "berges de la scissure calcarine"),
    "postcentral": ("PoCG", "=", ""),
    "posteriorcingulate": ("CgGc", "part", ""),
    "precentral": ("PrCG", "=", ""),
    "precuneus": ("PrCun", "=", ""),
    "rostralanteriorcingulate": ("CgGr", "part", ""),
    "rostralmiddlefrontal": ("MFG", "part", ""),
    "superiorfrontal": ("SFG", "=", ""),
    "superiorparietal": ("SPL", "=", ""),
    "superiortemporal": ("STG", "part", "avec le planum temporale et polare"),
    "supramarginal": ("IPL", "part", "gyrus supramarginal"),
    "transversetemporal": ("TTG", "=", ""),
    "insula": ("InL", "=", ""),
}
ASEG_GM = {17: ("Left-Hippocampus", "HiF", "L"), 53: ("Right-Hippocampus", "HiF", "R"),
           18: ("Left-Amygdala", "AMY", "L"), 54: ("Right-Amygdala", "AMY", "R")}

# CerebNet : lobule -> nœud ; un hémisphère ou le vermis n'est qu'une partie du lobule Allen
CEREBNET = {"I_IV": "ACb", "V": "CbV", "VI": "CbVI", "CrusI": "CbVIIa1", "CrusII": "CbVIIa2", "VII": "PCb",
            "VIIb": "CbVIIb", "VIIIa": "CbVIIIa", "VIIIb": "CbVIIIb", "VIII": "PCb", "IX": "CbIX", "X": "CbX"}
CEREBNET_NOTE = {"I_IV": "lobules I-IV", "VII": "lobule VII (VIIA + VIIB)", "VIII": "lobule VIII (VIIIA + VIIIB)"}

HYPVINN = {
    "C.mammilare": ("MN", "=", "corps mamillaire"),
    "Epiphysis": ("Pin", "=", ""),
    "Tuberal-Region": ("HTHtub", "part", "région tubérale médiane (éminence médiane)"),
    "Med-Hypothalamus": ("HTH", "part", "hypothalamus médian (découpage HypVINN)"),
    "Lat-Hypothalamus": ("HTH", "part", "hypothalamus latéral (découpage HypVINN)"),
    "Ant-Hypothalamus": ("HTH", "part", "hypothalamus antérieur (découpage HypVINN)"),
    "Post-Hypothalamus": ("HTH", "part", "hypothalamus postérieur (découpage HypVINN)"),
}


FS_WM_ASEG = {
    7: ("HWM", "L", "part", "SB du cervelet (pas de nœud propre : SB du rhombencéphale)"),
    46: ("HWM", "R", "part", "SB du cervelet (pas de nœud propre : SB du rhombencéphale)"),
    16: ("BrStem", "M", "=", ""),
    28: ("Die", "L", "part", "diencéphale ventral FreeSurfer : hypothalamus, sous-thalamus, SN, pédoncule… ; "
                             "ici seulement sur le support WM + tronc"),
    60: ("Die", "R", "part", "diencéphale ventral FreeSurfer : hypothalamus, sous-thalamus, SN, pédoncule… ; "
                             "ici seulement sur le support WM + tronc"),
    85: ("ox", "M", "=", ""),
    126: ("Head", "M", "part", "moelle épinière = WM_head de l'AssN (pas de nœud moelle dans l'arbre)"),
    251: ("cc", "M", "part", "splénium"), 252: ("cc", "M", "part", ""), 253: ("cc", "M", "part", ""),
    254: ("cc", "M", "part", ""), 255: ("cc", "M", "part", "genou"),
    961: ("on", "R", "=", "N.opticus de HypVINN"), 962: ("on", "L", "=", "N.opticus de HypVINN"),
}


def read_tsv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def read_pairs(path):
    """tsv index<TAB>name sans en-tête (les lignes dont la 1re colonne n'est pas un entier sont ignorées)."""
    with open(path, encoding="utf-8") as f:
        rows = [l.rstrip("\n").split("\t") for l in f]
    return {int(r[0]): r[1] for r in rows if r[0].strip().isdigit()}


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(path, len(rows))


def row(index, name, structure, side, relation, note=""):
    return dict(index=index, name=name, structure=structure, side=side, relation=relation, note=note)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fs-lut", required=True, help="tsv index<TAB>name tiré de FreeSurferColorLUT.txt")
    p.add_argument("--siam", required=True, help="tsv index<TAB>name de la région GM_allen de SIAM")
    p.add_argument("--out", default=Path(__file__).parents[1] / "tables", type=Path)
    a = p.parse_args()
    lut = read_pairs(a.fs_lut)
    bg = row(0, "background", "", "M", "none")

    rows = [bg]
    for i, (name, s, side) in sorted(ASEG_GM.items()):
        assert lut[i] == name, (i, lut[i])
        rows.append(row(i, name, s, side, "="))
    for i in range(1000, 3000):
        m = re.fullmatch(r"ctx-([lr])h-(\w+)", lut.get(i, ""))
        if m and m.group(2) in DKT:
            s, rel, note = DKT[m.group(2)]
            rows.append(row(i, lut[i], s, m.group(1).upper(), rel, note))
    assert len(rows) == 1 + 4 + 2 * len(DKT), len(rows)
    write(a.out / "atlas_FS_DKT.tsv", rows)

    rows = [bg]
    for i in range(601, 633):
        m = re.fullmatch(r"Cbm_(Left|Right|Vermis)_(\w+)", lut.get(i, ""))
        if not m:
            continue
        side = {"Left": "L", "Right": "R", "Vermis": "M"}[m.group(1)]
        where = {"L": "hémisphère gauche", "R": "hémisphère droit", "M": "vermis"}[side]
        note = ", ".join(x for x in (CEREBNET_NOTE.get(m.group(2), ""), where) if x)
        rows.append(row(i, lut[i], CEREBNET[m.group(2)], side, "part", note))
    write(a.out / "atlas_CerebNet.tsv", rows)

    rows = [bg]
    for i in range(961, 985):
        m = re.fullmatch(r"(?:([LR])-)?(.+)", lut.get(i, ""))
        if m and m.group(2) in HYPVINN:
            s, rel, note = HYPVINN[m.group(2)]
            rows.append(row(i, lut[i], s, m.group(1) or "M", rel, note))
    write(a.out / "atlas_HypVINN.tsv", rows)

    rows = [bg]
    for i, (s, side, rel, note) in sorted(FS_WM_ASEG.items()):
        if i == 961:  # wmparc (3xxx/4xxx, 5001/5002) avant les nerfs optiques, dans l'ordre des index
            for j in range(3000, 5003):
                m = re.fullmatch(r"wm-([lr])h-(\w+)", lut.get(j, ""))
                if m and m.group(2) in DKT:
                    g = DKT[m.group(2)][0]
                    rows.append(row(j, lut[j], "FWM", m.group(1).upper(), "part",
                                    f"SB à moins de 5 mm du cortex {m.group(2)} (gyrus {g})"))
                elif j in (5001, 5002):
                    rows.append(row(j, lut[j], "FWM", "L" if j == 5001 else "R", "part",
                                    "SB à plus de 5 mm du cortex"))
        rows.append(row(i, lut[i], s, side, rel, note))
    assert len(rows) == 1 + len(FS_WM_ASEG) + 2 * len(DKT) + 2, len(rows)
    write(a.out / "atlas_FS_WM.tsv", rows)

    allen = {r["name"]: r for r in read_tsv(a.out / "atlas_Allen.tsv")}
    rows = [bg]
    for i, name in sorted(read_pairs(a.siam).items()):
        if i == 0:
            continue
        x = allen[name]
        rows.append(row(i, name, x["structure"], x["side"], x["relation"], x["note"]))
    write(a.out / "atlas_SIAM_GM_Allen.tsv", rows)


if __name__ == "__main__":
    main()
