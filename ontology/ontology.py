"""Ontologie des labels de synthgen : arbre des structures, atlas (valeurs de voxel), vues (regroupements).

Fichiers (dossier ontology/) :
- tables/structures.tsv : une ligne par structure (acronym, id, name, parent, source, uberon, color).
  Arbre unique : craniocervical region > head > brain (Allen) ..., plus une racine « pathology ».
- tables/atlas_<atlas>.tsv : une ligne par valeur de voxel (index, name, structure, side R/L/M, relation, note).
  relation : "=" le label est la structure ; "part" une partie ; "rest" la structure moins ses descendants
  étiquetés ; "none" pas de structure (fond).
- views/<vue>.tsv : règles (target, side, atlas, class). target = acronyme d'une structure (vaut pour tout
  son sous-arbre) ou "label:<nom>" (un label précis). Un label prend la règle la plus proche en remontant l'arbre.
- views/<vue>.classes.tsv : ordre et numéros des classes (class, index, et index_<atlas> si un atlas diffère).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
SIDES = ("R", "L", "M")
NO_CLASS = "-"  # classe d'une règle qui exclut les labels de la vue


def _read_tsv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def _as_index(volume):
    """Volume utilisable comme indice d'une table, sans copie si c'est déjà un entier."""
    v = np.asarray(volume)
    return v if v.dtype.kind in "iu" else v.astype(np.int32)


# --------------------------------------------------------------------------- structures
class Ontology:
    def __init__(self, path=ROOT / "tables" / "structures.tsv"):
        self.nodes = {r["acronym"]: r for r in _read_tsv(path)}
        self.children = {a: [] for a in self.nodes}
        for a, r in self.nodes.items():
            if r["parent"]:
                self.children[r["parent"]].append(a)
        self._by_id = {r["id"]: a for a, r in self.nodes.items()}
        self._by_name = {r["name"].lower(): a for a, r in self.nodes.items()}

    def find(self, key):
        """Acronyme, id (ALLEN:…, UBERON:…) ou nom complet -> acronyme."""
        if key in self.nodes:
            return key
        if key in self._by_id:
            return self._by_id[key]
        if key.lower() in self._by_name:
            return self._by_name[key.lower()]
        for a, r in self.nodes.items():
            if key in r["uberon"].split(";"):
                return a
        raise KeyError(key)

    def ancestors(self, key):
        """Du parent jusqu'à la racine."""
        a, out = self.find(key), []
        while self.nodes[a]["parent"]:
            a = self.nodes[a]["parent"]
            out.append(a)
        return out

    def path(self, key):
        a = self.find(key)
        return "/".join(reversed([a] + self.ancestors(a)))

    def members(self, key):
        """Nœud-groupe (colonne members) : les nœuds dont il est l'union ; sinon []."""
        m = self.nodes[self.find(key)].get("members") or ""
        return m.split(";") if m else []

    def descendants(self, key, include_self=True):
        """Sous-arbre ; pour un nœud-groupe : le groupe plus les sous-arbres de ses membres."""
        a = self.find(key)
        if self.members(a):
            out = [a] if include_self else []
            for m in self.members(a):
                out += self.descendants(m)
            return out
        out, stack = [], [a]
        while stack:
            x = stack.pop()
            out.append(x)
            stack.extend(self.children[x])
        return out if include_self else out[1:]

    def is_under(self, a, anc):
        return a == anc or anc in self.ancestors(a)

    def lowest_common_ancestor(self, keys):
        paths = [[k] + self.ancestors(k) for k in map(self.find, keys)]
        common = set(paths[0]).intersection(*paths[1:])
        return next(x for x in paths[0] if x in common)


# --------------------------------------------------------------------------- atlas
@dataclass
class Label:
    index: int
    name: str
    structure: str
    side: str
    relation: str
    note: str = ""


class Atlas:
    """Les labels d'un volume : valeur de voxel -> structure + côté."""

    def __init__(self, name, ontology: Ontology | None = None, path=None):
        self.name = name
        self.onto = ontology or Ontology()
        path = path or ROOT / "tables" / f"atlas_{name}.tsv"
        self.labels = [Label(int(r["index"]), r["name"], r["structure"], r["side"], r["relation"], r["note"])
                       for r in _read_tsv(path)]
        self.by_index = {l.index: l for l in self.labels}
        self.by_name = {l.name: l for l in self.labels}

    @classmethod
    def from_labels(cls, name, labels: list[Label], ontology: Ontology | None = None):
        """Atlas construit en mémoire (volume assemblé à partir de couches...)."""
        self = cls.__new__(cls)
        self.name, self.onto, self.labels = name, ontology or Ontology(), list(labels)
        self.by_index = {l.index: l for l in self.labels}
        self.by_name = {l.name: l for l in self.labels}
        return self

    def select(self, *keys, side=None, exclude=()):
        """Indices des labels dont la structure est sous l'un des nœuds (sous-arbre entier)."""
        nodes = {d for k in keys for d in self.onto.descendants(k)}
        excl = {d for k in exclude for d in self.onto.descendants(k)}
        sides = None if side is None else set(side) if not isinstance(side, str) else {side}
        return sorted(l.index for l in self.labels
                      if l.structure in nodes and l.structure not in excl and (sides is None or l.side in sides))

    def mask(self, volume, *keys, side=None, exclude=()):
        """Masque booléen (table de correspondance : bien plus rapide que np.isin sur un gros volume)."""
        lut = np.zeros(max(self.by_index) + 1, dtype=bool)
        lut[self.select(*keys, side=side, exclude=exclude)] = True
        return lut[_as_index(volume)]


# --------------------------------------------------------------------------- vues
@dataclass
class Rule:
    target: str  # acronyme ou "label:<nom>"
    side: str  # R, L, M ou *
    atlas: str  # nom d'atlas ou *
    cls: str


@dataclass
class View:
    name: str
    rules: list[Rule]
    classes: list[dict] = field(default_factory=list)  # class, index, index_<atlas>...

    @classmethod
    def load(cls, name, folder=ROOT / "views"):
        rules = [Rule(r["target"], r["side"] or "*", r["atlas"] or "*", r["class"])
                 for r in _read_tsv(folder / f"{name}.tsv")]
        cpath = folder / f"{name}.classes.tsv"
        classes = _read_tsv(cpath) if cpath.exists() else []
        return cls(name, rules, classes)

    def save(self, folder=ROOT / "views"):
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / f"{self.name}.tsv", "w", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(["target", "side", "atlas", "class"])
            for r in self.rules:
                w.writerow([r.target, r.side, r.atlas, r.cls])
        if self.classes:
            cols = list(self.classes[0].keys())
            for c in self.classes:
                cols += [k for k in c if k not in cols]
            with open(folder / f"{self.name}.classes.tsv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cols, delimiter="\t", restval="")
                w.writeheader()
                w.writerows(self.classes)

    # ---- résolution
    def _index(self, atlas_name):
        """(target, side) -> classe, en gardant la règle la plus spécifique (atlas, puis côté)."""
        best = {}
        for r in self.rules:
            if r.atlas not in ("*", atlas_name):
                continue
            score = (r.atlas != "*") * 2 + (r.side != "*")
            for s in (SIDES if r.side == "*" else (r.side,)):
                k = (r.target, s)
                if k not in best or score > best[k][0]:
                    best[k] = (score, r.cls)
        return {k: v[1] for k, v in best.items()}

    def resolve(self, atlas: Atlas, strict=False, rules_of=None):
        """index de label -> nom de classe (None si aucune règle ne s'applique ; erreur si strict).

        rules_of : nom d'atlas dont on applique les règles propres (par défaut atlas.name) ; sert à classer un
        atlas que la vue ne connaît pas (une couche) avec les règles de l'atlas du socle."""
        idx, onto, out = self._index(rules_of or atlas.name), atlas.onto, {}
        for l in atlas.labels:
            c = idx.get((f"label:{l.name}", l.side))
            if c is None and l.structure:
                for a in [l.structure] + onto.ancestors(l.structure):
                    if (a, l.side) in idx:
                        c = idx[(a, l.side)]
                        break
            if c is None and strict:
                raise KeyError(f"vue {self.name}, atlas {atlas.name} : pas de classe pour {l.name}")
            out[l.index] = None if c == NO_CLASS else c
        return out

    def class_index(self, atlas_name=None):
        key = f"index_{atlas_name}"
        return {c["class"]: int(c.get(key) or c["index"]) for c in self.classes}

    def lut(self, atlas: Atlas):
        """Table de correspondance numpy : lut[valeur de voxel] = numéro de classe."""
        res, ci = self.resolve(atlas), self.class_index(atlas.name)
        lut = np.zeros(max(res) + 1, dtype=np.int32)
        for i, c in res.items():
            lut[i] = 0 if c is None else ci[c]
        return lut

    def apply(self, volume, atlas: Atlas):
        return self.lut(atlas)[_as_index(volume)]


def derive_view(name, atlases: dict[str, Atlas], classes_by_atlas: dict[str, dict[int, str]], purity=0.75):
    """Construit une vue compacte reproduisant exactement des affectations existantes (label -> classe).

    Par atlas et par côté : en descendant l'arbre, on pose une règle à un nœud quand la classe majoritaire de son
    sous-arbre diffère de celle héritée et couvre au moins `purity` de ses labels ; les labels qui diffèrent encore ont une règle « label: ». Les règles
    identiques pour R, L (et M) sont fusionnées en side=*, puis celles identiques pour tous les atlas en atlas=*.
    """
    per = {}  # (atlas, side) -> set of (target, cls)
    for an, atlas in atlases.items():
        cls = classes_by_atlas[an]
        onto = atlas.onto
        for side in SIDES:
            labels = [l for l in atlas.labels if l.side == side and l.index in cls]
            at_node = {}
            for l in labels:
                at_node.setdefault(l.structure or "", []).append(l)
            sub_cls = {}

            def collect(a):
                c = [cls[l.index] for l in at_node.get(a, [])]
                for ch in onto.children[a]:
                    c += collect(ch)
                sub_cls[a] = c
                return c

            roots = [a for a, r in onto.nodes.items() if not r["parent"]]
            for r in roots:
                collect(r)
            rules = set()

            def walk(a, inherited):
                c = sub_cls[a]
                if not c:
                    return
                maj = max(sorted(set(c)), key=c.count)
                # une règle sur un nœud seulement si son sous-arbre est assez homogène (lisibilité)
                if maj != inherited and c.count(maj) >= purity * len(c):
                    rules.add((a, maj))
                    inherited = maj
                for l in at_node.get(a, []):
                    if cls[l.index] != inherited:
                        rules.add((f"label:{l.name}", cls[l.index]))
                for ch in onto.children[a]:
                    walk(ch, inherited)

            for r in roots:
                walk(r, None)
            for l in at_node.get("", []):  # labels sans structure
                rules.add((f"label:{l.name}", cls[l.index]))
            per[(an, side)] = rules

    # fusion des côtés : une règle présente pour R et L (et M, ou M sans label concerné) -> side *
    merged = {}
    for an, atlas in atlases.items():
        sides_present = {s for s in SIDES if any(l.side == s for l in atlas.labels)}
        R, L, M = (per[(an, s)] for s in SIDES)
        out = set()
        for rule in R | L | M:
            target = rule[0]
            in_sides = {s for s, rs in zip(SIDES, (R, L, M)) if rule in rs}
            # sides qui ont des labels sous ce nœud
            if target.startswith("label:"):
                concerned = {atlas.by_name[target[6:]].side}
            else:
                sub = set(atlas.onto.descendants(target))
                concerned = {l.side for l in atlas.labels if l.structure in sub}
            if concerned <= in_sides and len(concerned) > 1:
                out.add((target, "*", rule[1]))
            for s in in_sides - (concerned if concerned <= in_sides and len(concerned) > 1 else set()):
                out.add((target, s, rule[1]))
        merged[an] = out
    common = set.intersection(*merged.values()) if len(merged) > 1 else set()
    rules = [Rule(t, s, "*", c) for t, s, c in sorted(common)]
    for an, rs in merged.items():
        rules += [Rule(t, s, an, c) for t, s, c in sorted(rs - common)]
    return View(name, rules)


# --------------------------------------------------------------------------- comparaison d'atlas
def compare(a: Atlas, b: Atlas):
    """Pour chaque structure étiquetée dans a ou b : ce que fait chaque atlas à ce nœud.

    "=" un label est ce nœud (relation = ou rest) ; "parties" des labels « part » posés sur ce nœud (découpage
    sans nœud propre, comparable seulement au niveau du nœud) ; "subdivise" seulement des labels plus bas ;
    "regroupe" un label plus haut ; "absent". Deux atlas se comparent directement là où les deux ont « = »,
    sinon au plus proche ancêtre commun."""
    onto = a.onto

    def sets(atlas):
        eq = {l.structure for l in atlas.labels if l.relation in ("=", "rest") and l.structure}
        part = {l.structure for l in atlas.labels if l.relation == "part" and l.structure}
        return eq, part, eq | part

    ea, pa, sa = sets(a)
    eb, pb, sb = sets(b)

    def kind(n, eq, part, s):
        if n in eq:
            return "="
        if n in part:
            return "parties"
        if any(x in s for x in onto.descendants(n, include_self=False)):
            return "subdivise"
        if any(x in s for x in onto.ancestors(n)):
            return "regroupe"
        return "absent"

    rows = []
    for n in sorted(sa | sb, key=onto.path):
        rows.append(dict(structure=n, path=onto.path(n), **{a.name: kind(n, ea, pa, sa), b.name: kind(n, eb, pb, sb)}))
    return rows


# --------------------------------------------------------------------------- export vers l'ancien CSV large
def to_legacy(atlas: Atlas, views: list[View]):
    rows = []
    res = {v.name: v.resolve(atlas) for v in views}
    for l in atlas.labels:
        r = {"label": l.index, "Name": l.name}
        for v in views:
            c = res[v.name][l.index]
            if c is None:
                continue
            if v.classes:
                r[v.name] = v.class_index(atlas.name)[c]
            r[f"{v.name}_Name"] = c
        rows.append(r)
    return rows
