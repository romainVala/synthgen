"""Vue « aseg » : la segmentation FreeSurfer comme regroupement des labels AssN (28/12/2026).

FreeSurfer n'est pas une parcellation à part (une couche) mais une vue de la référence : chaque label AssN prend
la classe aseg dont la structure le contient (même côté) ; sinon celle que FreeSurfer donne à son tissu (cortex,
substance blanche, cervelet...). Conventions FreeSurfer : claustrum, noyaux septaux, BNST et prosencéphale basal
-> substance blanche ; hypothalamus, noyau rouge, substance noire -> VentralDC ; noyaux profonds du cervelet ->
substance blanche du cervelet. Hors cerveau : pas de classe (0).

L'affectation est ensuite compressée en règles sur l'arbre par derive_view (views/aseg.tsv, aseg.classes.tsv).

    python aseg_view.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from ontology import NO_CLASS, Atlas, Ontology, View, derive_view  # noqa: E402

# labels aseg non utilisés comme classes : vaisseaux, hypointensités, 5e ventricule, segments du corps calleux
SKIP = {0, 30, 62, 72, 77, 78, 79, 80, 81, 82, 251, 252, 253, 254, 255}
# tissu (tissueSynth) -> classe aseg (sans le côté) quand aucune structure aseg ne contient le label
BY_TISSUE = {
    "GM": "Cerebral-Cortex", "WM": "Cerebral-White-Matter", "Cereb": "Cerebellum-Cortex",
    "cerebellar_deep_nuclei": "Cerebellum-White-Matter", "Brainstem": "Brain-Stem", "CSF": "CSF",
    "Striatum": "Cerebral-White-Matter", "HypoThal": "VentralDC", "RUs": "VentralDC", "Thal": "Thalamus-Proper",
    "Pal": "Pallidum",
}
# structures à part : l'hippocampe AssN est rangé sous le gyrus hippocampique (HiF), pas sous le nœud HIP
BY_STRUCTURE = {"HiF": "Hippocampus"}
UNSIDED = {"Brain-Stem", "CSF", "3rd-Ventricle", "4th-Ventricle", "Optic-Chiasm"}


def sided(cls, side):
    return cls if cls in UNSIDED or cls.startswith(("Left-", "Right-")) else \
        f"{'Left' if side == 'L' else 'Right'}-{cls}"


def main():
    o = Ontology()
    aseg, assn = Atlas("aseg", o), Atlas("AssN", o)
    tissue = View.load("tissueSynth").resolve(assn)
    by_struct = {}
    for l in aseg.labels:
        if l.index not in SKIP:
            by_struct.setdefault(l.structure, {})[l.side] = l.name
    assign = {}
    for l in assn.labels:
        if l.index == 0 or not l.structure:
            continue
        cls = None
        for s in [l.structure] + o.ancestors(l.structure):
            if s in BY_STRUCTURE:
                cls = sided(BY_STRUCTURE[s], l.side)
                break
            if s in by_struct:
                d = by_struct[s]
                cls = d.get(l.side) or d.get("M")
                break
        if cls is None and tissue.get(l.index) in BY_TISSUE and l.side in ("R", "L"):
            cls = sided(BY_TISSUE[tissue[l.index]], l.side)
        assign[l.index] = cls or NO_CLASS
    view = derive_view("aseg", {"AssN": assn}, {"AssN": assign})
    view.classes = [{"class": l.name, "index": str(l.index)} for l in aseg.labels
                    if l.index not in SKIP and l.name in set(assign.values())]
    view.save()
    res = view.resolve(assn)
    assert all(res[i] == (None if c == NO_CLASS else c) for i, c in assign.items()), "vue != affectation"
    print(f"{len(view.rules)} règles, {len(view.classes)} classes")
    for c in sorted(set(assign.values())):
        names = [assn.by_index[i].name for i, x in assign.items() if x == c]
        print(f"{c:32s} {len(names):3d}  {', '.join(names[:8])}{' ...' if len(names) > 8 else ''}")


if __name__ == "__main__":
    main()
