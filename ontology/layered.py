"""Socle + domaines + couches : plusieurs parcellations d'un même tissu (prototype, 28/12/2026).

- socle : la carte de labels complète (un label par voxel, atlas AssN) ; elle seule décide du tissu.
- domaine : les voxels du socle d'un seul tissu (classe d'une vue, ex. tissueSynth=GM), éventuellement restreints à
  un sous-arbre (CC = WM sous le nœud cc). Définitions dans domains.tsv ; deux domaines ne se recouvrent jamais.
- couche : une parcellation d'un domaine (DKT, Allen par SIAM, lobules CerebNet...). Elle ne change pas la frontière
  du tissu : elle donne un label à chaque voxel du domaine, et à aucun autre.

Stockage : pour chaque domaine, une table « une ligne par voxel du domaine (ordre C du volume), une colonne par
couche ». Le vecteur d'un voxel = sa ligne : sa dimension ne dépend que du nombre de couches de son domaine.
Ajouter une parcellation ajoute une colonne, sans toucher au reste.

Transformations spatiales : on transforme le socle et un volume « numéro de ligne » (0 hors domaine) avec la même
interpolation au plus proche voisin, puis chaque couche est relue dans sa table (regather). Le volume des lignes
passe dans TorchIO en deux canaux de 12 bits (rows_to_channels) : TorchIO interpole en float32, exact jusqu'à 2^24
seulement, et le domaine GM dépasse 27 M voxels à 0,25 mm.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ontology import ROOT, Atlas, Label, Ontology, View, _as_index, _read_tsv

FORMAT = "synthgen-layered/0.1"
ROW_BITS = 12  # bits par canal du volume des lignes dans TorchIO


# --------------------------------------------------------------------------- domaines
@dataclass
class DomainDef:
    name: str
    view: str
    cls: str
    within: list[str] = field(default_factory=list)
    note: str = ""


def load_domain_defs(path=ROOT / "domains.tsv") -> dict[str, DomainDef]:
    return {r["domain"]: DomainDef(r["domain"], r["view"], r["class"],
                                   [w for w in (r.get("within") or "").split(";") if w], r.get("note", ""))
            for r in _read_tsv(path)}


def domain_lut(defs: dict[str, DomainDef], atlas: Atlas):
    """lut[valeur du socle] = numéro du domaine (1..k dans l'ordre de defs), 0 hors domaine."""
    lut = np.zeros(max(atlas.by_index) + 1, dtype=np.uint8)
    owner = {}
    views = {}
    for k, d in enumerate(defs.values(), start=1):
        v = views.setdefault(d.view, View.load(d.view))
        res = v.resolve(atlas)
        within = {x for w in d.within for x in atlas.onto.descendants(w)} if d.within else None
        for l in atlas.labels:
            if res.get(l.index) != d.cls or (within is not None and l.structure not in within):
                continue
            if l.index in owner:
                raise ValueError(f"{l.name} est dans deux domaines : {owner[l.index]} et {d.name}")
            owner[l.index] = d.name
            lut[l.index] = k
    return lut


def label_tissue(atlas: Atlas, view: View, prefer=()):
    """Classe de chaque label d'un atlas dans une vue : règles propres à l'atlas, sinon celles des atlas `prefer`
    (le socle d'abord), sinon celles des autres atlas de la vue. None = aucune règle (tissu inconnu)."""
    others = sorted({r.atlas for r in view.rules if r.atlas != "*"})
    order = [atlas.name, *prefer, *[o for o in others if o not in prefer]]
    out = {}
    for name in order:
        for i, c in view.resolve(atlas, rules_of=name).items():
            if out.get(i) is None and c is not None:
                out[i] = c
    return {l.index: out.get(l.index) for l in atlas.labels}


# --------------------------------------------------------------------------- couches
@dataclass
class Layer:
    name: str
    atlas: str
    values: np.ndarray  # une valeur par voxel du domaine (ordre C du socle)
    provenance: dict = field(default_factory=dict)


@dataclass
class Domain:
    name: str
    definition: DomainDef
    number: int  # valeur dans domain_lut
    n_voxels: int
    layers: dict[str, Layer] = field(default_factory=dict)


class LayeredLabels:
    """Socle 3D + tables par domaine. Volumes en numpy, ordre C."""

    def __init__(self, socle, affine, atlas: Atlas | str = "AssN", defs: dict[str, DomainDef] | None = None,
                 ontology: Ontology | None = None):
        self.onto = ontology or (atlas.onto if isinstance(atlas, Atlas) else Ontology())
        self.atlas = atlas if isinstance(atlas, Atlas) else Atlas(atlas, self.onto)
        # ordre C obligatoire : les tables suivent l'ordre C et on écrit par vol.ravel()[...] (vue seulement si C)
        self.socle = np.ascontiguousarray(_as_index(socle))
        self.affine = np.asarray(affine, dtype=float)
        self.defs = defs or load_domain_defs()
        self.lut = domain_lut(self.defs, self.atlas)
        counts = np.bincount(self.lut[self.socle].ravel(), minlength=len(self.defs) + 1)
        self.domains = {d.name: Domain(d.name, d, k, int(counts[k]))
                        for k, d in enumerate(self.defs.values(), start=1)}
        self._index = {}
        self.report = {}

    # ---- voxels d'un domaine
    def domain_mask(self, name):
        return self.lut[self.socle] == self.domains[name].number

    def domain_index(self, name):
        """Indices plats (ordre C) des voxels du domaine : la ligne i de la table est le voxel index[i]."""
        if name not in self._index:
            self._index[name] = np.flatnonzero(self.domain_mask(name))
        return self._index[name]

    # ---- couches
    def add_layer(self, domain, name, data, atlas: str, provenance=None, strict=True):
        """data : volume 3D sur la grille du socle (non nul exactement sur le domaine) ou vecteur (n_voxels,)."""
        d = self.domains[domain]
        data = np.asarray(data)
        if data.ndim == 1:
            values = data
        else:
            if data.shape != self.socle.shape:
                raise ValueError(f"couche {name} : forme {data.shape} != socle {self.socle.shape}")
            values = data.ravel()[self.domain_index(domain)]
            outside = int(np.count_nonzero(data)) - int(np.count_nonzero(values))
            if outside and strict:
                raise ValueError(f"couche {name} : {outside} voxels étiquetés hors du domaine {domain}")
        if len(values) != d.n_voxels:
            raise ValueError(f"couche {name} : {len(values)} valeurs pour {d.n_voxels} voxels")
        known = set(Atlas(atlas, self.onto).by_index)
        unknown = sorted(set(np.unique(values).tolist()) - known)
        if unknown:
            raise ValueError(f"couche {name} : valeurs absentes de l'atlas {atlas} : {unknown[:10]}")
        if strict and np.any(values == 0):
            raise ValueError(f"couche {name} : {int(np.sum(values == 0))} voxels du domaine sans label")
        dtype = np.int16 if values.max(initial=0) < 2 ** 15 else np.int32
        d.layers[name] = Layer(name, atlas, values.astype(dtype, copy=False), dict(provenance or {}))
        return d.layers[name]

    def values(self, domain, layer):
        return self.domains[domain].layers[layer].values

    def table(self, domain, layers=None):
        """(n_voxels, n_couches) : le vecteur de labels de chaque voxel du domaine, et les noms des colonnes."""
        layers = list(layers or self.domains[domain].layers)
        return np.stack([self.values(domain, l) for l in layers], axis=1), layers

    def layer_volume(self, domain, layer, fill=0):
        out = np.full(self.socle.shape, fill, dtype=self.values(domain, layer).dtype)
        out.ravel()[self.domain_index(domain)] = self.values(domain, layer)
        return out

    def combined_atlas(self):
        """Numérotation commune à toutes les versions assemblées : les labels du socle gardent leur valeur, puis
        chaque label de chaque couche (domaines puis couches dans l'ordre) prend la suivante. Rend (Atlas, remap)
        avec remap[(domaine, couche)] = table valeur de la couche -> valeur commune."""
        labels = list(self.atlas.labels)
        nxt = max(self.atlas.by_index) + 1
        remaps = {}
        for dom, d in self.domains.items():
            for lay, L in d.layers.items():
                a = Atlas(L.atlas, self.onto)
                remap = np.zeros(max(a.by_index) + 1, dtype=np.int32)
                for l in a.labels:
                    if l.relation == "none":
                        continue
                    remap[l.index] = nxt
                    labels.append(Label(nxt, f"{lay}:{l.name}", l.structure, l.side, l.relation,
                                        f"{dom} ; {L.atlas} {l.index}" + (f" ; {l.note}" if l.note else "")))
                    nxt += 1
                remaps[(dom, lay)] = remap
        return Atlas.from_labels(f"{self.atlas.name}+couches", labels, self.onto), remaps

    def assemble(self, choice: dict[str, str]):
        """Un seul volume 3D : le socle, où chaque domaine choisi prend les labels d'une de ses couches.
        Numérotation de combined_atlas (la même pour toutes les versions) ; rend (volume, Atlas combiné)."""
        atlas, remaps = self.combined_atlas()
        vol = self.socle.astype(np.int32, order="C", copy=True)
        for dom, lay in choice.items():
            vol.ravel()[self.domain_index(dom)] = remaps[(dom, lay)][self.values(dom, lay)]
        return vol, atlas

    # ---- contrôles par l'ontologie
    def tissue_check(self, domain, layer):
        """Tissu (classe de la vue du domaine) de chaque label de la couche ; conflits = autre tissu ou inconnu."""
        d = self.domains[domain]
        a = Atlas(d.layers[layer].atlas, self.onto)
        tissue = label_tissue(a, View.load(d.definition.view), prefer=(self.atlas.name,))
        used = np.unique(d.layers[layer].values)
        conflicts = {a.by_index[int(i)].name: tissue[int(i)] for i in used if tissue[int(i)] != d.definition.cls}
        return {"tissue": d.definition.cls, "conflicts": conflicts}

    def concordance(self, domain, layer, top=10):
        """Part des voxels où la structure du label de la couche et celle du label du socle sont l'une sous
        l'autre (ou la même) ; les paires de labels incompatibles les plus grosses."""
        idx = self.domain_index(domain)
        s = self.socle.ravel()[idx].astype(np.int64)
        v = self.values(domain, layer).astype(np.int64)
        a = Atlas(self.domains[domain].layers[layer].atlas, self.onto)
        pairs, counts = np.unique(s * (max(a.by_index) + 1) + v, return_counts=True)
        desc = {}

        def under(x, y):  # x dans le sous-arbre de y (nœuds-groupes compris)
            if y not in desc:
                desc[y] = set(self.onto.descendants(y))
            return x in desc[y]

        ok, bad = 0, []
        for p, c in zip(pairs.tolist(), counts.tolist()):
            ls, lv = self.atlas.by_index[p // (max(a.by_index) + 1)], a.by_index[p % (max(a.by_index) + 1)]
            if ls.structure and lv.structure and (under(ls.structure, lv.structure)
                                                   or under(lv.structure, ls.structure)):
                ok += c
            else:
                bad.append((c, ls.name, lv.name))
        bad.sort(reverse=True)
        return {"compatible": ok / len(idx), "incompatible_pairs": [(n1, n2, c) for c, n1, n2 in bad[:top]]}

    # ---- transformations spatiales
    def _offsets(self):
        off, o = {}, 0
        for name, d in self.domains.items():
            off[name] = o
            o += d.n_voxels
        return off, o

    def row_index(self):
        """Volume int32 : 0 hors domaine, sinon 1 + numéro de ligne global (domaines mis bout à bout)."""
        off, total = self._offsets()
        if total >= 2 ** 31 - 1:
            raise OverflowError(total)
        rows = np.zeros(self.socle.shape, dtype=np.int32)
        for name in self.domains:
            idx = self.domain_index(name)
            rows.ravel()[idx] = np.arange(off[name] + 1, off[name] + 1 + len(idx), dtype=np.int32)
        return rows

    def regather(self, socle, rows, affine=None, strict=True):
        """Nouveau LayeredLabels après une transformation : socle et lignes transformés de la même façon (plus
        proche voisin). Chaque voxel d'un domaine du nouveau socle relit sa ligne dans les tables."""
        off, _ = self._offsets()
        new = LayeredLabels(socle, self.affine if affine is None else affine, self.atlas, self.defs, self.onto)
        rows = np.asarray(rows).ravel()
        report = {}
        for name, d in self.domains.items():
            idx = new.domain_index(name)
            r = rows[idx].astype(np.int64) - 1 - off[name]
            bad = (r < 0) | (r >= d.n_voxels)
            report[name] = {"n_voxels": len(idx), "rows_lost": int(d.n_voxels - len(np.unique(r[~bad]))),
                            "mismatch": int(bad.sum())}
            if bad.any() and strict:
                raise ValueError(f"domaine {name} : {int(bad.sum())} voxels dont la ligne n'est pas du domaine "
                                 "(socle et lignes pas transformés pareil ?)")
            r[bad] = 0
            for L in d.layers.values():
                vals = L.values[r]
                vals[bad] = 0
                new.domains[name].layers[L.name] = Layer(L.name, L.atlas, vals, dict(L.provenance))
        new.report = report
        return new

    def warp(self, fn, affine=None, strict=True):
        """fn : volume 3D entier -> volume 3D transformé, au plus proche voisin, même tirage pour les deux appels."""
        return self.regather(fn(self.socle), fn(self.row_index()), affine, strict)

    # ---- TorchIO
    @staticmethod
    def rows_to_channels(rows):
        rows = np.asarray(rows)
        return np.stack([rows >> ROW_BITS, rows & (2 ** ROW_BITS - 1)]).astype(np.int32)

    @staticmethod
    def channels_to_rows(ch):
        ch = np.asarray(ch).astype(np.int64)
        return ((ch[0] << ROW_BITS) | ch[1]).astype(np.int32)

    def to_tio(self, socle_key="label", rows_key="layer_rows"):
        """Deux LabelMap pour un tio.Subject. Ne pas appliquer à rows_key de transformation qui change les valeurs
        (OneHot, RemapLabels, SequentialLabels...) ni de rééchantillonnage autre qu'au plus proche voisin."""
        import torch
        import torchio as tio
        return {socle_key: tio.LabelMap(torch.as_tensor(self.socle[None].astype(np.int32)), affine=self.affine),
                rows_key: tio.LabelMap(torch.as_tensor(self.rows_to_channels(self.row_index())),
                                       affine=self.affine)}

    def from_tio(self, subject, socle_key="label", rows_key="layer_rows", strict=True):
        socle = subject[socle_key].data[0].cpu().numpy()
        rows = self.channels_to_rows(subject[rows_key].data.cpu().numpy())
        return self.regather(socle, rows, np.asarray(subject[socle_key].affine), strict)

    # ---- disque
    def save(self, folder, socle_path=None):
        """manifest.json + <domaine>.npz (une colonne par couche). Le socle n'est pas recopié : chemin seulement
        (sinon socle.nii.gz est écrit)."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        if socle_path is None:
            import nibabel as nib
            socle_path = folder / "socle.nii.gz"
            nib.save(nib.Nifti1Image(self.socle.astype(np.int16), self.affine), socle_path)
        man = {"format": FORMAT, "socle": {"path": str(socle_path), "atlas": self.atlas.name,
                                           "shape": list(self.socle.shape), "affine": self.affine.tolist()},
               "domains": {}}
        for name, d in self.domains.items():
            man["domains"][name] = {"definition": {"view": d.definition.view, "class": d.definition.cls,
                                                   "within": d.definition.within, "note": d.definition.note},
                                    "n_voxels": d.n_voxels,
                                    "layers": {l.name: {"atlas": l.atlas, "provenance": l.provenance}
                                               for l in d.layers.values()}}
            if d.layers:
                np.savez_compressed(folder / f"{name}.npz", **{l.name: l.values for l in d.layers.values()})
        (folder / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False))

    @classmethod
    def load(cls, folder, ontology=None):
        import nibabel as nib
        folder = Path(folder)
        man = json.loads((folder / "manifest.json").read_text())
        assert man["format"] == FORMAT, man["format"]
        img = nib.load(man["socle"]["path"])
        socle = np.asarray(img.dataobj).astype(np.int16)
        if list(socle.shape) != man["socle"]["shape"]:
            raise ValueError("le socle a changé de forme")
        defs = {n: DomainDef(n, x["definition"]["view"], x["definition"]["class"], x["definition"]["within"],
                             x["definition"]["note"]) for n, x in man["domains"].items()}
        self = cls(socle, img.affine, man["socle"]["atlas"], defs, ontology)
        for name, x in man["domains"].items():
            if self.domains[name].n_voxels != x["n_voxels"]:
                raise ValueError(f"domaine {name} : {self.domains[name].n_voxels} voxels, {x['n_voxels']} attendus")
            if x["layers"]:
                with np.load(folder / f"{name}.npz") as z:
                    for lname, meta in x["layers"].items():
                        self.domains[name].layers[lname] = Layer(lname, meta["atlas"], z[lname], meta["provenance"])
        return self

    # ---- 100 % NIfTI (visualisation, échange)
    def to_nifti(self, folder, versions: dict[str, dict[str, str]] | None = None):
        """Dossier lisible par n'importe quel visualiseur :
        socle.nii.gz ; layers/<domaine>__<couche>.nii.gz (0 hors domaine, numérotation de l'atlas de la couche) ;
        versions/<nom>.nii.gz (volumes assemblés, numérotation commune) ; une LUT FreeSurfer (.txt) et une table
        d'atlas (.tsv) à côté de chaque volume ; manifest.json (définitions, provenance)."""
        import nibabel as nib
        folder = Path(folder)
        (folder / "layers").mkdir(parents=True, exist_ok=True)
        (folder / "versions").mkdir(exist_ok=True)

        def save(vol, path, atlas):
            img = nib.Nifti1Image(np.asarray(vol, dtype=np.int16), self.affine)
            img.set_data_dtype(np.int16)
            img.header.set_xyzt_units("mm")
            nib.save(img, path)
            stem = str(path)[:-len(".nii.gz")]
            write_lut(atlas, stem + ".lut.txt", self.onto)
            write_atlas(atlas, stem + ".tsv")

        man = {"format": FORMAT + "+nifti", "socle": {"file": "socle.nii.gz", "atlas": self.atlas.name},
               "domains": {}, "versions": {}}
        save(self.socle, folder / "socle.nii.gz", self.atlas)
        for name, d in self.domains.items():
            man["domains"][name] = {"definition": {"view": d.definition.view, "class": d.definition.cls,
                                                   "within": d.definition.within, "note": d.definition.note},
                                    "n_voxels": d.n_voxels, "layers": {}}
            for lay, L in d.layers.items():
                f = f"layers/{name}__{lay}.nii.gz"
                save(self.layer_volume(name, lay), folder / f, Atlas(L.atlas, self.onto))
                man["domains"][name]["layers"][lay] = {"file": f, "atlas": L.atlas, "provenance": L.provenance}
        for vname, choice in (versions or {}).items():
            vol, atlas = self.assemble(choice)
            f = f"versions/{vname}.nii.gz"
            save(vol, folder / f, atlas)
            man["versions"][vname] = {"file": f, "choice": choice}
        (folder / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False))

    @classmethod
    def from_nifti(cls, folder, ontology=None):
        """Relit un dossier écrit par to_nifti (socle + une couche par fichier ; les versions se recalculent)."""
        import nibabel as nib
        folder = Path(folder)
        man = json.loads((folder / "manifest.json").read_text())
        img = nib.load(folder / man["socle"]["file"])
        defs = {n: DomainDef(n, x["definition"]["view"], x["definition"]["class"], x["definition"]["within"],
                             x["definition"]["note"]) for n, x in man["domains"].items()}
        self = cls(np.asarray(img.dataobj).astype(np.int16), img.affine, man["socle"]["atlas"], defs, ontology)
        for name, x in man["domains"].items():
            for lay, meta in x["layers"].items():
                vol = np.asarray(nib.load(folder / meta["file"]).dataobj)
                self.add_layer(name, lay, vol, meta["atlas"], meta["provenance"])
        return self

    def summary(self):
        rows = []
        for name, d in self.domains.items():
            rows.append({"domain": name, "tissue": d.definition.cls, "n_voxels": d.n_voxels,
                         "layers": ";".join(d.layers)})
        return rows


# --------------------------------------------------------------------------- tables pour les visualiseurs
def _colors(atlas: Atlas, onto: Ontology):
    """Couleur de la structure (arbre Allen) ; légèrement décalée quand plusieurs labels ont la même structure,
    aléatoire (graine fixe) sans couleur."""
    rng = np.random.default_rng(0)
    seen, out = {}, {}
    for l in atlas.labels:
        if l.relation == "none":
            out[l.index] = (0, 0, 0)
            continue
        hexa = onto.nodes.get(l.structure, {}).get("color") if l.structure else ""
        base = tuple(int(hexa[i:i + 2], 16) for i in (0, 2, 4)) if hexa else tuple(rng.integers(40, 256, 3))
        k = seen.get(base, 0)
        seen[base] = k + 1
        if k:
            jit = np.random.default_rng(k * 7919 + sum(base)).integers(-60, 61, 3)
            base = tuple(int(np.clip(c + j, 0, 255)) for c, j in zip(base, jit))
        out[l.index] = tuple(int(c) for c in base)
    return out


def write_lut(atlas: Atlas, path, onto: Ontology):
    """LUT au format FreeSurferColorLUT (freeview, mrview, fsleyes) : index nom R G B A."""
    col = _colors(atlas, onto)
    with open(path, "w") as f:
        for l in atlas.labels:
            r, g, b = col[l.index]
            f.write(f"{l.index:<6d} {l.name.replace(' ', '_'):<60s} {r:3d} {g:3d} {b:3d} 0\n")


def write_atlas(atlas: Atlas, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["index", "name", "structure", "side", "relation", "note"])
        for l in atlas.labels:
            w.writerow([l.index, l.name, l.structure, l.side, l.relation, l.note])
