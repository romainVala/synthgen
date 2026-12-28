"""Migration ponctuelle : construit tables/structures.tsv et tables/atlas_<atlas>.tsv à partir
- de l'ontologie Allen (structure graph 16, json),
- d'UBERON (obo) pour les tissus hors cerveau,
- des CSV larges actuels (labels_AssN.csv, labels_Allen.csv).

Après la migration, les tables de ontology/tables/ sont la source ; ce script ne sert qu'à refaire la migration.

    python build_tables.py --allen-json .../structure_graph_16.json --uberon-obo .../uberon-basic.obo \
        --legacy AssN=.../labels_AssN.csv --legacy Allen=.../labels_Allen.csv --out ../tables
"""
import argparse
import csv
import json
import re
from pathlib import Path

# ---------------------------------------------------------------- tissus hors cerveau (UBERON)
# acronyme, id UBERON, nom attendu, parent (acronyme)
UBERON_NODES = [
    ("CCR", "UBERON:0007811", "craniocervical region", ""),
    ("Head", "UBERON:0000033", "head", "CCR"),
    ("Neck", "UBERON:0000974", "neck", "CCR"),
    ("Fat", "UBERON:0001013", "adipose tissue", "CCR"),
    ("CSF", "UBERON:0001359", "cerebrospinal fluid", "Head"),
    ("Men", "UBERON:0002360", "meninx", "Head"),
    ("Dura", "UBERON:0002363", "dura mater", "Men"),
    ("BDura", "UBERON:0002092", "brain dura mater", "Dura"),
    ("Skull", "UBERON:0003129", "skull", "Head"),
    ("Mand", "UBERON:0001684", "mandible", "Skull"),
    ("FacSk", "UBERON:0011156", "facial skeleton", "Skull"),
    ("PetT", "UBERON:0001694", "petrous part of temporal bone", "Skull"),
    ("SkinH", "UBERON:0001084", "skin of head", "Head"),
    ("SubcF", "UBERON:0002190", "subcutaneous adipose tissue", "Head"),
    ("CrMu", "UBERON:0002376", "cranial muscle", "Head"),
    ("HVes", "UBERON:0003496", "head blood vessel", "Head"),
    ("BVes", "UBERON:0003499", "brain blood vessel", "Br"),
    ("Orb", "UBERON:0004088", "orbital region", "Head"),
    ("Eye", "UBERON:0010230", "eyeball of camera-type eye", "Orb"),
    ("EOM", "UBERON:0001601", "extra-ocular muscle", "Orb"),
    ("OrbF", "UBERON:0006671", "orbital fat pad", "Orb"),
    ("Nose", "UBERON:0000004", "nose", "Head"),
    ("NasC", "UBERON:0001707", "nasal cavity", "Nose"),
    ("NasM", "UBERON:0001826", "nasal cavity mucosa", "NasC"),
    ("Ear", "UBERON:0001690", "ear", "Head"),
    ("MEar", "UBERON:0001756", "middle ear", "Ear"),
    ("Tymp", "UBERON:0004114", "tympanic cavity", "MEar"),
    ("SalG", "UBERON:0001829", "major salivary gland", "Head"),
    ("CVert", "UBERON:0002413", "cervical vertebra", "Neck"),
]
BRAIN_PARENT = "Head"  # le nœud Allen Br est rattaché à la tête

# ---------------------------------------------------------------- pathologies (hors anatomie)
PATHOLOGY_NODES = [
    ("Patho", "pathology", ""),
    ("MS", "multiple sclerosis lesion", "Patho"),
    ("Tumor", "tumor", "Patho"),
    ("TumCore", "tumor core", "Tumor"),
    ("TumNec", "tumor necrosis", "Tumor"),
    ("TumEnh", "tumor enhancing rim", "Tumor"),
    ("TumCalc", "tumor calcification", "Tumor"),
    ("Edema", "peritumoral edema", "Tumor"),
    ("Stroke", "stroke", "Patho"),
    ("StrCore", "stroke core", "Stroke"),
    ("StrGlio", "stroke gliosis", "Stroke"),
    ("StrCav", "stroke cavity", "Stroke"),
    ("WMhypo", "white matter hypointensity (FreeSurfer)", "Patho"),
    ("nonWMhypo", "non-white-matter hypointensity (FreeSurfer)", "Patho"),
]
PATHOLOGY_LABELS = [  # motif du nom de label -> nœud
    (r"Lesion_MS", "MS"), (r"Tumor_core|Lesion_Tumor_core", "TumCore"),
    (r"Tumor_necrosis", "TumNec"), (r"Tumor_enhancing", "TumEnh"), (r"Tumor_calcification", "TumCalc"),
    (r"Tumor_Edema|edema_", "Edema"), (r"Stroke_core", "StrCore"), (r"Stroke_gliosis", "StrGlio"),
    (r"Stroke_cavity", "StrCav"),
]

# ---------------------------------------------------------------- labels sans nom Allen
# nom de base -> (acronyme du nœud, relation, remarque)
#   relation : "=" même structure ; "part" le label est une partie du nœud ; "rest" le label = le nœud moins
#   ses descendants étiquetés (calculé automatiquement pour les noms Allen)
MANUAL = {
    # cortex Neuromorphometrics (AssemblyNet) sans nœud Allen de même nom
    "basal_Forebrain": ("BF", "=", ""),
    "anterior_cingulate_gyrus": ("CgG", "part", "NMM ACgG ; Allen coupe le cingulum en 2 (CgGr, CgGc)"),
    "middle_cingulate_gyrus": ("CgG", "part", "NMM MCgG"),
    "posterior_cingulate_gyrus": ("CgG", "part", "NMM PCgG"),
    "anterior_insula": ("InL", "part", "NMM AIns ; Allen : gyrus courts / longs"),
    "posterior_insula": ("InL", "part", "NMM PIns"),
    "anterior_orbital_gyrus": ("AOrG", "=", "NMM AOrG ; Allen « anterior intermediate orbital gyrus »"),
    "posterior_orbital_gyrus": ("POrG", "=", "NMM POrG ; Allen « posterior intermediate orbital gyrus »"),
    "calcarine_cortex": ("OccL", "part", "NMM Calc ; pas de nœud Allen"),
    "central_operculum": ("CeG", "part", "NMM CO, à cheval frontal / pariétal"),
    "entorhinal_area": ("APH", "part", "NMM Ent"),
    "fusiform_gyrus": ("FuGt", "=", "NMM FuG = partie temporale"),
    "occipital_fusiform_gyrus": ("FuGo", "=", "NMM OFuG"),
    "gyrus_rectus": ("ReG", "=", ""),
    "inf_occipital_gyrus": ("IOG", "=", ""),
    "inf_temporal_gyrus": ("ITG", "=", ""),
    "middle_occipital_gyrus": ("OccL", "part", "NMM MOG ; pas de nœud Allen"),
    "medial_frontal_cortex": ("FroL", "part", "NMM MFC"),
    "postcentral_gyrus_medial_segment": ("PCLc", "=", "NMM MPoG ≈ lobule paracentral caudal"),
    "precentral_gyrus_medial_segment": ("PCLr", "=", "NMM MPrG ≈ lobule paracentral rostral"),
    "sup_frontal_gyrus_medial_segment": ("SFG", "part", "NMM MSFG"),
    "sup_frontal_gyrus": ("SFG", "part", "NMM SFG (partie latérale)"),
    "supplementary_motor_cortex": ("FroL", "part", "NMM SMC"),
    "opercular_inf_frontal_gyrus": ("IFGop", "=", ""),
    "orbital_inf_frontal_gyrus": ("IFGor", "=", ""),
    "triangular_inf_frontal_gyrus": ("IFGtr", "=", ""),
    "parahippocampal_gyrus": ("PHG", "part", "NMM PHG (sans l'entorhinal)"),
    "subcallosal_area": ("SCG", "=", ""),
    "sup_occipital_gyrus": ("SOG", "=", ""),
    "sup_parietal_lobule": ("SPL", "=", "Allen « supraparietal lobule »"),
    "sup_temporal_gyrus": ("STG", "=", ""),
    "transverse_temporal_gyrus": ("TTG", "=", ""),
    # cervelet (lobules SUIT)
    "Lobules_I-II": ("ACb", "part", "= CbI + CbII"),
    "Lobule_III": ("CbIII", "=", ""), "Lobule_IV": ("CbIV", "=", ""), "Lobule_V": ("CbV", "=", ""),
    "Lobule_VI": ("CbVI", "=", ""), "Crus_I": ("CbVIIa1", "=", ""), "Crus_II": ("CbVIIa2", "=", ""),
    "Lobule_VIIB": ("CbVIIb", "=", ""), "Lobule_VIIIA": ("CbVIIIa", "=", ""),
    "Lobule_VIIIB": ("CbVIIIb", "=", ""), "Lobule_IX": ("CbIX", "=", ""), "Lobule_X": ("CbX", "=", ""),
    # tronc, ventricules, nerfs
    "RU": ("RN", "=", ""), "SN": ("SN", "=", ""), "STN": ("STH", "=", ""),
    "choroid_anterior_horn_of_lateral_ventricle": ("ChoLV", "part", ""),
    "choroid_body_of_lateral_ventricle": ("ChoLV", "part", ""),
    "choroid_atrium_of_lateral_ventricle": ("ChoLV", "part", ""),
    "nerve_II_optic": ("on", "=", ""),
    "Brain_optical_track": ("ot", "part", "à confirmer : doublon de optic_tract ?"),
    "WM_head": ("Head", "part", "à confirmer : que contient WM_head ?"),
    # hors cerveau
    "CSF": ("CSF", "part", "LCR intracrânien"),
    "CSF_head": ("CSF", "part", "à confirmer : LCR hors du cerveau (canal rachidien ?)"),
    "hypophysis": ("Pit", "=", ""),
    "Dura": ("BDura", "=", ""),
    "Dura_head": ("Dura", "part", "à confirmer"),
    "vascular_brain": ("BVes", "=", ""),
    "vascular_head": ("HVes", "=", ""),
    "Muscles_Superior": ("CrMu", "part", "à confirmer"),
    "Eye_muscle": ("EOM", "=", ""),
    "FAT_SKIN": ("SubcF", "=", ""),
    "skin_epidermis": ("SkinH", "=", "à confirmer : peau entière ?"),
    "Eye_Fat": ("OrbF", "=", ""),
    "Eye_ball": ("Eye", "=", ""),
    "head_gland": ("SalG", "part", "à confirmer : glandes salivaires ?"),
    "BodyOther": ("Neck", "part", "à confirmer"),
    "BodyFat": ("Fat", "part", ""),
    "Skull": ("Skull", "part", "table interne et externe"),
    "Skull_diploe": ("Skull", "part", "diploé (FMA:76630, absent d'UBERON)"),
    "maxilar_inf": ("Mand", "part", "corticale"),
    "maxilar_inf_diploe": ("Mand", "part", "diploé"),
    "nose_Air": ("NasC", "part", "à confirmer : + sinus ?"),
    "nose_Skull": ("FacSk", "part", "à confirmer"),
    "nose_Skull_diploe": ("FacSk", "part", "diploé"),
    "nose_mucose": ("NasM", "=", ""),
    "ears_air": ("Tymp", "part", "à confirmer : + cellules mastoïdiennes (FMA)"),
    "ears_skull": ("PetT", "part", ""),
    "Vertebra": ("CVert", "part", "corticale"),
    "Vertebra_diploe": ("CVert", "part", "os spongieux"),
}
UNMAPPED = {"background", "not_there", "not_there2", "Unknown"}

# ---------------------------------------------------------------- nœuds-groupes : concepts courants absents de
# l'arbre Allen (qui sépare substance grise et blanche), définis comme union de nœuds
# acronyme, id, nom, parent (pour l'affichage), membres
GROUP_NODES = [
    ("BrStem", "UBERON:0002298", "brainstem", "Br", "M;Pn;Mo;HWM"),
    ("FuG", "UBERON:0002766", "fusiform gyrus", "CeG", "FuGt;FuGo"),
    ("PCL", "UBERON:0035933", "paracentral lobule", "CeG", "PCLr;PCLc"),
]

# ---------------------------------------------------------------- FreeSurfer aseg : nom sans Left-/Right- -> nœud
ASEG = {
    "Cerebral-White-Matter": ("FWM", "part", "inclut la SB sous-corticale entière"),
    "Cerebral-Cortex": ("Cx", "part", ""),
    "Lateral-Ventricle": ("LV", "part", "sans la corne temporale"),
    "Inf-Lat-Vent": ("iLV", "=", ""),
    "Cerebellum-White-Matter": ("CB", "part", "pas de nœud SB du cervelet chez Allen"),
    "Cerebellum-Cortex": ("CBC", "=", ""),
    "Thalamus": ("THM", "=", ""), "Thalamus-Proper": ("THM", "=", ""),
    "Caudate": ("Ca", "=", ""), "Putamen": ("Pu", "=", ""), "Pallidum": ("GP", "=", ""),
    "3rd-Ventricle": ("3V", "=", ""), "4th-Ventricle": ("4V", "=", ""), "5th-Ventricle": ("cpell", "=", ""),
    "Brain-Stem": ("BrStem", "=", ""),
    "Hippocampus": ("HIP", "=", ""), "Amygdala": ("AMY", "=", ""), "Accumbens-area": ("NAC", "=", ""),
    "CSF": ("CSF", "part", ""),
    "VentralDC": ("Die", "part", "hypothalamus, sous-thalamus, SN… : pas de nœud unique"),
    "vessel": ("BVes", "part", ""), "choroid-plexus": ("ChoLV", "=", ""),
    "WM-hypointensities": ("WMhypo", "=", ""), "non-WM-hypointensities": ("nonWMhypo", "=", ""),
    "Optic-Chiasm": ("ox", "=", ""),
    "CC_Posterior": ("cc", "part", ""), "CC_Mid_Posterior": ("cc", "part", ""), "CC_Central": ("cc", "part", ""),
    "CC_Mid_Anterior": ("cc", "part", ""), "CC_Anterior": ("cc", "part", ""),
}
ASEG_INDICES = [2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 24, 26, 28, 30, 31, 41, 42, 43, 44, 46, 47, 49,
                50, 51, 52, 53, 54, 58, 60, 62, 63, 72, 77, 78, 79, 80, 81, 82, 85, 251, 252, 253, 254, 255]

# ---------------------------------------------------------------- NextBrain : noms non Allen
# cortex Desikan-Killiany (ctx-lh-*, aussi utilisable pour aparc) -> nœud Allen
DESIKAN = {
    "bankssts": ("TemL", "part"), "caudalanteriorcingulate": ("CgG", "part"), "caudalmiddlefrontal": ("MFG", "part"),
    "cuneus": ("Cun", "="), "entorhinal": ("APH", "part"), "fusiform": ("CeG", "part"),
    "inferiorparietal": ("IPL", "part"), "inferiortemporal": ("ITG", "="), "isthmuscingulate": ("IsCPH", "="),
    "lateraloccipital": ("OccL", "part"), "lateralorbitofrontal": ("FroL", "part"), "lingual": ("LiG", "="),
    "medialorbitofrontal": ("FroL", "part"), "middletemporal": ("MTG", "="), "parahippocampal": ("PHG", "part"),
    "paracentral": ("CeG", "part"), "parsopercularis": ("IFGop", "="), "parsorbitalis": ("IFGor", "="),
    "parstriangularis": ("IFGtr", "="), "pericalcarine": ("OccL", "part"), "postcentral": ("PoCG", "="),
    "posteriorcingulate": ("CgG", "part"), "precentral": ("PrCG", "="), "precuneus": ("PrCun", "="),
    "rostralanteriorcingulate": ("CgG", "part"), "rostralmiddlefrontal": ("MFG", "part"),
    "superiorfrontal": ("SFG", "="), "superiorparietal": ("SPL", "="), "superiortemporal": ("STG", "="),
    "supramarginal": ("SMG", "="), "frontalpole": ("FP", "="), "temporalpole": ("TP", "="),
    "transversetemporal": ("TTG", "="), "insula": ("InL", "="),
}
NEXTBRAIN_MANUAL = {
    "superficial_pulvinar_nucleus": ("Pul", "part", ""), "diffuse_pulvinar_nucleus": ("Pul", "part", ""),
    "parietotemporopontine_tract": ("MWM", "part", "à vérifier"), "frontopontine_tract": ("MWM", "part", "à vérifier"),
    "corticonuclear_tract": ("MWM", "part", "à vérifier"),
    "decussation_of_trochlear_nerve_fibres": ("MWM", "part", ""),
    "reticular_formation_/_cuneiform_area": ("MTg", "part", ""),
    "white_matter_of_the_cerebellum": ("CB", "part", "pas de nœud SB du cervelet chez Allen"),
}


def norm(x):
    return re.sub(r"[^a-z0-9]", "", x.lower())


def read_lut(path):
    out = []
    for line in open(path):
        p = line.split()
        if len(p) >= 2 and p[0].isdigit():
            out.append((int(p[0]), p[1]))
    return out


def nextbrain_rows(path, allen):
    byname = {}
    for acr, n in allen.items():
        byname.setdefault(norm(n["name"]), acr)
    rows, missing = [], []
    for idx, name in read_lut(path):
        if idx == 0:
            rows.append(dict(index=0, name=name, structure="", side="M", relation="none", note=""))
            continue
        m = re.match(r"^(Left|Right)-(.*)$", name)
        side, base = ("L" if m.group(1) == "Left" else "R", m.group(2)) if m else ("M", name)
        note = ""
        if base.startswith("ctx-"):
            node, rel = DESIKAN[base.split("-", 2)[2]]
            note = "cortex Desikan (vestigial dans NextBrain)"
        elif base in NEXTBRAIN_MANUAL:
            node, rel, note = NEXTBRAIN_MANUAL[base]
        elif norm(base) in byname:
            node, rel = byname[norm(base)], "="
        else:
            missing.append(name)
            continue
        rows.append(dict(index=idx, name=name, structure=node, side=side, relation=rel, note=note))
    if missing:
        raise SystemExit(f"NextBrain : {len(missing)} labels sans correspondance : {sorted(set(missing))}")
    return rows


def aseg_rows(path):
    lut = dict(read_lut(path))
    rows = [dict(index=0, name="Unknown", structure="", side="M", relation="none", note="")]
    for idx in ASEG_INDICES:
        name = lut[idx]
        m = re.match(r"^(Left|Right)-(.*)$", name)
        side, base = ("L" if m.group(1) == "Left" else "R", m.group(2)) if m else ("M", name)
        node, rel, note = ASEG[base]
        rows.append(dict(index=idx, name=name, structure=node, side=side, relation=rel, note=note))
    return rows


def read_allen(path):
    nodes, order = {}, 0

    def walk(n, parent):
        nonlocal order
        nodes[n["acronym"]] = dict(id=f"ALLEN:{n['id']}", acronym=n["acronym"], name=n["name"],
                                   parent=parent, color=n.get("color_hex_triplet", ""), order=order)
        order += 1
        for c in n["children"]:
            walk(c, n["acronym"])

    for r in json.load(open(path))["msg"]:
        walk(r, "")
    return nodes


def read_obo_names_xrefs(path):
    names, dhba = {}, {}
    for b in open(path, encoding="utf-8").read().split("\n["):
        i = re.search(r"^id: (UBERON:\d+)", b, re.M)
        if not i:
            continue
        names[i.group(1)] = re.search(r"^name: (.*)", b, re.M).group(1)
        for x in re.findall(r"^xref: DHBA:(\d+)", b, re.M):
            dhba.setdefault(f"ALLEN:{x}", []).append(i.group(1))
    return names, dhba


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allen-json", required=True)
    ap.add_argument("--uberon-obo", required=True)
    ap.add_argument("--legacy", action="append", required=True, help="Atlas=chemin du CSV large")
    ap.add_argument("--allen-structures", required=True, help="structures_allen.tsv (colonne synthgen_name)")
    ap.add_argument("--nextbrain-lut", help="nextbrain-lut.txt (les deux hémisphères, droite = +10000)")
    ap.add_argument("--freesurfer-lut", help="FreeSurferColorLUT.txt (pour l'atlas aseg)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)

    allen = read_allen(a.allen_json)
    uber_names, dhba = read_obo_names_xrefs(a.uberon_obo)
    syn = {}
    for r in csv.DictReader(open(a.allen_structures), delimiter="\t"):
        if r["synthgen_name"]:
            syn[r["synthgen_name"]] = r["acronym"]

    # ------------------------------------------------ labels des atlas
    import pandas as pd
    atlases = {}
    used = set()
    for spec in a.legacy:
        atlas, path = spec.split("=", 1)
        d = pd.read_csv(path)
        rows = []
        for _, r in d.iterrows():
            name = str(r["Name"])
            m = re.match(r"^([RL])_(.*)$", name)
            side, base = (m.group(1), m.group(2)) if m else ("M", name)
            node, rel, note = "", "", ""
            if base in UNMAPPED:
                rel = "none"
            elif any(re.search(p, base) for p, _ in PATHOLOGY_LABELS):
                node = next(n for p, n in PATHOLOGY_LABELS if re.search(p, base))
                rel = "="
            elif base in syn and base not in MANUAL:
                node, rel = syn[base], "="
            elif base in MANUAL:
                node, rel, note = MANUAL[base]
            else:
                raise SystemExit(f"{atlas}: label sans correspondance : {name}")
            used.add(node)
            rows.append(dict(index=int(r["label"]), name=name, structure=node, side=side, relation=rel, note=note))
        atlases[atlas] = rows
    if a.nextbrain_lut:
        atlases["NextBrain"] = nextbrain_rows(a.nextbrain_lut, allen)
    if a.freesurfer_lut:
        atlases["aseg"] = aseg_rows(a.freesurfer_lut)
    group_members = {g[0]: g[4].split(";") for g in GROUP_NODES}
    for rows in atlases.values():
        used.update(r["structure"] for r in rows)
    for members in group_members.values():
        used.update(members)

    # ------------------------------------------------ arbre : nœuds Allen utilisés + ancêtres jusqu'à Br
    keep = set()
    for acr in used:
        while acr in allen and acr not in keep:
            keep.add(acr)
            if acr == "Br":
                break
            acr = allen[acr]["parent"]
    # relation "rest" : label posé sur un nœud qui a des descendants étiquetés dans le même atlas
    for atlas, rows in atlases.items():
        nodes = {r["structure"] for r in rows}
        for r in rows:
            n = r["structure"]
            if r["relation"] == "=" and n in allen:
                kids = [x for x in nodes if x in allen and x != n and is_desc(allen, x, n)]
                if kids:
                    r["relation"] = "rest"

    struct = []
    for acr in sorted(keep, key=lambda x: allen[x]["order"]):
        n = allen[acr]
        struct.append(dict(acronym=acr, id=n["id"], name=n["name"],
                           parent=BRAIN_PARENT if acr == "Br" else n["parent"], source="Allen",
                           uberon=";".join(dhba.get(n["id"], [])), color=n["color"]))
    for acr, uid, name, parent in UBERON_NODES:
        assert uber_names.get(uid) == name, (uid, uber_names.get(uid), name)
        assert acr not in allen, f"acronyme {acr} déjà pris par Allen"
        struct.append(dict(acronym=acr, id=uid, name=name, parent=parent, source="UBERON", uberon=uid, color=""))
    for acr, uid, name, parent, members in GROUP_NODES:
        uberon = uid if uid.startswith("UBERON:") else ""
        assert not uberon or uber_names.get(uid) == name, (uid, uber_names.get(uid), name)
        struct.append(dict(acronym=acr, id=uid, name=name, parent=parent, source="group", uberon=uberon, color="",
                           members=members))
    for acr, name, parent in PATHOLOGY_NODES:
        assert acr not in allen
        struct.append(dict(acronym=acr, id=f"SG:{acr}", name=name, parent=parent, source="synthgen", uberon="", color=""))
    acrs = {s["acronym"] for s in struct}
    assert len(acrs) == len(struct)
    for s in struct:
        assert not s["parent"] or s["parent"] in acrs, s
    for rows in atlases.values():
        for r in rows:
            assert r["relation"] == "none" or r["structure"] in acrs, r

    out.mkdir(parents=True, exist_ok=True)
    for s_ in struct:
        for m in s_.get("members", "").split(";") if s_.get("members") else []:
            assert m in acrs, (s_["acronym"], m)
    write(out / "structures.tsv", struct, ["acronym", "id", "name", "parent", "source", "uberon", "color", "members"])
    for atlas, rows in atlases.items():
        write(out / f"atlas_{atlas}.tsv", rows, ["index", "name", "structure", "side", "relation", "note"])
    print(f"{len(struct)} structures ; " + ", ".join(f"{k}: {len(v)} labels" for k, v in atlases.items()))


def is_desc(allen, x, anc):
    while x:
        x = allen[x]["parent"]
        if x == anc:
            return True
    return False


def write(path, rows, cols):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
