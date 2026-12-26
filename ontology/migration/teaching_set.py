"""Le « TeachingSet » de planumatlas (config/learning-anatomy.yaml) : des unités définies comme unions explicites de
labels NextBrain et aseg. On le traduit en vue (views/TeachingSet.tsv) et on vérifie qu'elle redonne les unions.

    python teaching_set.py .../learning-anatomy.yaml
"""
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ontology import NO_CLASS, Atlas, Ontology, View, derive_view  # noqa: E402

RIGHT_OFFSET = 10000  # NextBrain : droite = gauche + 10000


def main(path):
    y = yaml.safe_load(open(path))
    onto = Ontology()
    atlases = {"NextBrain": Atlas("NextBrain", onto), "aseg": Atlas("aseg", onto)}
    cls = {n: {} for n in atlases}
    for u in y["nextbrain"]:
        for i in u["labels"]:
            for idx in (i, i + RIGHT_OFFSET):
                if idx in atlases["NextBrain"].by_index:
                    cls["NextBrain"][idx] = u["id"]
    for u in y["aseg"]:
        for i in u["labels"]:
            cls["aseg"][i] = u["id"]
    missing = sorted({i for u in y["nextbrain"] for i in u["labels"] if i not in atlases["NextBrain"].by_index})
    for n, a in atlases.items():  # labels hors des unités : exclus de la vue
        for l in a.labels:
            cls[n].setdefault(l.index, NO_CLASS)
    v = derive_view("TeachingSet", atlases, cls)
    v.classes = [{"class": u["id"], "index": k + 1, "name": u["name"], "system": u.get("system", "")}
                 for k, u in enumerate(y["nextbrain"] + y["aseg"])]
    v.save()
    v = View.load("TeachingSet")
    for n, a in atlases.items():
        res = v.resolve(a)
        bad = [(a.by_index[i].name, c, res[i]) for i, c in cls[n].items() if (None if c == NO_CLASS else c) != res[i]]
        print(f"{n}: {sum(c != NO_CLASS for c in cls[n].values())} labels dans des unités, {len(bad)} erreurs", bad[:3])
    print(f"{len(v.rules)} règles ; labels absents de la LUT NextBrain : {missing}")


if __name__ == "__main__":
    main(sys.argv[1])
