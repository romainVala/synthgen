"""Migration ponctuelle : dérive views/<vue>.tsv et .classes.tsv des colonnes des CSV larges actuels, puis vérifie
que la résolution des vues redonne exactement ces colonnes.

    python derive_views.py --legacy AssN=.../labels_AssN.csv --legacy Allen=.../labels_Allen.csv
"""
import argparse
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ontology import Atlas, Ontology, View, derive_view  # noqa: E402

# vue -> (colonne numéro, colonne nom) ; numéro None = colonne de noms seule
COLUMNS = {
    "tissueSynth": ("tissueSynth", "tissueSynth_Name"),
    "tissueRegDil": ("tissueRegDil", "tissueRegDil_Name"),
    "targetReg": ("targetReg", "targetReg_Name"),
    "targetReg_NameWithLes": (None, "targetReg_NameWithLes"),
    "tissueRegion": ("tissueRegion", "tissueRegion_Name"),
    "Lobes": ("Lobes", "Lobes_Name"),
    "Brain": ("Brain", "Brain_Name"),
    "BrainRL": ("BrainRL", "BrainRL_Name"),
    "Stratified_Tissue": ("Stratified_Tissue", "Stratified_Tissue_Name"),
    "Stratified_Tissue_Region": (None, "Stratified_Tissue_Region"),
    "Region": (None, "Region"),
}


def isnan(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--legacy", action="append", required=True)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "views"))
    a = ap.parse_args()
    onto = Ontology()
    legacy = {}
    for spec in a.legacy:
        n, p = spec.split("=", 1)
        legacy[n] = pd.read_csv(p)
    atlases = {n: Atlas(n, onto) for n in legacy}
    report = []
    for view, (num, name) in COLUMNS.items():
        have = [n for n, d in legacy.items() if name in d.columns]
        if not have:
            continue
        cls_by_atlas, idx_by_atlas = {}, {}
        for n in have:
            d = legacy[n]
            cls, idx = {}, {}
            for _, r in d.iterrows():
                if isnan(r[name]):
                    continue
                cls[int(r["label"])] = str(r[name])
                if num and not isnan(r[num]):
                    idx[str(r[name])] = int(r[num])
            cls_by_atlas[n], idx_by_atlas[n] = cls, idx
        v = derive_view(view, {n: atlases[n] for n in have}, cls_by_atlas)
        if num:
            names = []
            for n in have:
                names += [c for c in sorted(idx_by_atlas[n], key=idx_by_atlas[n].get) if c not in names]
            ref = have[0]
            classes = []
            for c in names:
                row = {"class": c, "index": idx_by_atlas[ref].get(c, "")}
                for n in have[1:]:
                    if c in idx_by_atlas[n] and idx_by_atlas[n][c] != row["index"]:
                        row[f"index_{n}"] = idx_by_atlas[n][c]
                if row["index"] == "":
                    row["index"] = next(idx_by_atlas[n][c] for n in have if c in idx_by_atlas[n])
                classes.append(row)
            v.classes = classes
        v.save(Path(a.out))
        # vérification
        v2 = View.load(view, Path(a.out))
        for n in have:
            res = v2.resolve(atlases[n])
            bad = [(atlases[n].by_index[i].name, c, res[i]) for i, c in cls_by_atlas[n].items() if res[i] != c]
            extra = [atlases[n].by_index[i].name for i, c in res.items() if c is not None and i not in cls_by_atlas[n]]
            nbad_idx = 0
            if num:
                ci = v2.class_index(n)
                nbad_idx = sum(ci[c] != idx_by_atlas[n][c] for c in idx_by_atlas[n])
            report.append((view, n, len(cls_by_atlas[n]), len(bad), nbad_idx, len(extra),
                           sum(r.atlas in ("*", n) for r in v2.rules), bad[:3]))
    print(f"{'vue':26s} {'atlas':6s} {'labels':>6s} {'erreurs':>7s} {'err_num':>7s} {'en_trop':>7s} {'règles':>6s}")
    for r in report:
        print(f"{r[0]:26s} {r[1]:6s} {r[2]:6d} {r[3]:7d} {r[4]:7d} {r[5]:7d} {r[6]:6d} {r[7] if r[7] else ''}")


if __name__ == "__main__":
    main()
