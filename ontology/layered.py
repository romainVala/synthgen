"""Socle tissu + domaines + couches : plusieurs parcellations d'un même tissu (prototype, 28/12/2026, v0.2).

- socle : un tissu par voxel (classes d'une vue, tissueSynth par défaut). Lui seul décide du tissu.
- domaine : les voxels d'un tissu du socle (un domaine par tissu).
- couche : une parcellation d'un domaine. La couche de référence (AssN) existe dans tous les domaines et étiquette
  chaque voxel ; les autres (Allen par SIAM, DKT, lobules CerebNet...) aussi, sauf les couches partielles, qui ne
  subdivisent qu'une partie du domaine (0 ailleurs : on retombe sur la référence ; ex. les 5 segments FastSurfer du
  corps calleux dans la WM). Une couche ne déborde jamais de son domaine et tous ses labels sont du tissu du
  domaine (vérifié) : la frontière des tissus ne dépend d'aucun atlas.
- Une parcellation qui ne fait que regrouper les labels de la référence (aseg de FreeSurfer : thalamus, putamen,
  pallidum...) n'est pas une couche mais une vue (views/aseg.tsv) : elle se calcule.

Stockage : par domaine, une table « une ligne par voxel du domaine (ordre C), une colonne par couche » (<domaine>.npz)
+ socle.nii.gz + manifest.json. Le vecteur d'un voxel = sa ligne.

Transformations spatiales : on transforme un volume « numéro de ligne » (0 hors domaine) au plus proche voisin,
puis chaque couche est relue dans sa table (regather). Le domaine, donc le socle, se déduit du numéro de ligne : il
n'y a qu'un volume à transformer. Dans TorchIO, ce volume passe en deux canaux de 12 bits (rows_to_channels) :
TorchIO interpole en float32, exact jusqu'à 2^24 seulement. Pas d'interpolation possible : c'est aussi ce qui garde
toutes les couches d'un voxel dans le même tissu.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ontology import Atlas, Label, Ontology, View, _as_index

FORMAT = "synthgen-layered/0.2"
ROW_BITS = 12  # bits par canal du volume des lignes dans TorchIO


# --------------------------------------------------------------------------- tissus
def tissue_atlas(view: View, ref: Atlas) -> Atlas:
    """Atlas du socle : une valeur par classe de la vue (numéros de la vue pour l'atlas de référence). Structure =
    ancêtre commun le plus proche des structures de ses labels de référence."""
    res, ci = view.resolve(ref), view.class_index(ref.name)
    members = {}
    for l in ref.labels:
        c = res.get(l.index)
        if c is not None and l.index != 0:
            members.setdefault(c, []).append(l)
    labels = [Label(0, "background", "", "M", "none")]
    for c, ls in sorted(members.items(), key=lambda x: ci[x[0]]):
        structs = sorted({l.structure for l in ls if l.structure})
        s = ref.onto.lowest_common_ancestor(structs) if structs else ""
        labels.append(Label(ci[c], c, s, "M", "=" if len(ls) == 1 else "part", f"{len(ls)} labels {ref.name}"))
    return Atlas.from_labels(view.name, labels, ref.onto)


def label_tissue(atlas: Atlas, view: View, prefer=()):
    """Classe de chaque label d'un atlas dans une vue : règles propres à l'atlas, sinon celles des atlas `prefer`
    (la référence d'abord), sinon celles des autres atlas de la vue. None = aucune règle (tissu inconnu)."""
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
    values: np.ndarray  # une valeur par voxel du domaine (ordre C du socle) ; 0 = non subdivisé (couche partielle)
    partial: bool = False
    provenance: dict = field(default_factory=dict)


@dataclass
class Domain:
    name: str  # = nom du tissu
    number: int  # valeur du tissu dans le socle
    n_voxels: int
    layers: dict[str, Layer] = field(default_factory=dict)


def _as_rows(rows):
    """Volume des lignes en int32 ordre C (sans copie si c'est déjà le cas)."""
    rows = np.asarray(rows)
    if rows.dtype != np.int32:
        if rows.size and (rows.min() < 0 or rows.max() >= 2 ** 31):
            raise ValueError("numéros de ligne hors de int32")
        rows = rows.astype(np.int32)
    return np.ascontiguousarray(rows)


class LayeredLabels:
    """Socle tissu 3D + tables par domaine. Volumes en numpy, ordre C."""

    def __init__(self, socle, affine, view="tissueSynth", ref="AssN", ontology: Ontology | None = None):
        self.onto = ontology or Ontology()
        self.view = view if isinstance(view, View) else View.load(view)
        self.ref = ref  # nom de la couche de référence = nom de son atlas
        self.tissue = tissue_atlas(self.view, Atlas(ref, self.onto))
        # ordre C obligatoire : les tables suivent l'ordre C et on écrit par vol.ravel()[...] (vue seulement si C)
        self.socle = np.ascontiguousarray(_as_index(socle))
        self.affine = np.asarray(affine, dtype=float)
        counts = np.bincount(self.socle.ravel().astype(np.int64), minlength=max(self.tissue.by_index) + 1)
        unknown = set(np.flatnonzero(counts).tolist()) - set(self.tissue.by_index)
        if unknown:
            raise ValueError(f"valeurs du socle hors des tissus de {self.view.name} : {sorted(unknown)}")
        self.domains = {l.name: Domain(l.name, l.index, int(counts[l.index]))
                        for l in self.tissue.labels if l.index != 0}
        self._index = {}
        self._atlases = {}
        self.report = {}

    @classmethod
    def from_detailed(cls, full, affine, ref="AssN", view="tissueSynth", provenance=None, ontology=None):
        """Depuis une carte détaillée (atlas ref) : socle = sa vue tissu, couche ref = ses labels dans chaque domaine."""
        onto = ontology or Ontology()
        v = View.load(view) if isinstance(view, str) else view
        full = np.ascontiguousarray(_as_index(full))
        a = Atlas(ref, onto)
        res = v.resolve(a)
        present = np.flatnonzero(np.bincount(full.ravel().astype(np.int64)))
        lost = [a.by_index[int(i)].name for i in present if i != 0 and res.get(int(i)) is None]
        if lost:
            raise ValueError(f"labels {ref} sans tissu dans {v.name} : {lost}")
        self = cls(v.apply(full, a), affine, v, ref, onto)
        flat = full.ravel()
        for name in self.domains:
            self.add_layer(name, ref, flat[self.domain_index(name)], ref, provenance=provenance)
        return self

    def atlas(self, name) -> Atlas:
        if name not in self._atlases:
            self._atlases[name] = Atlas(name, self.onto)
        return self._atlases[name]

    # ---- voxels d'un domaine
    def domain_mask(self, name):
        return self.socle == self.domains[name].number

    def domain_index(self, name):
        """Indices plats (ordre C) des voxels du domaine : la ligne i de la table est le voxel index[i]."""
        if name not in self._index:
            self._index[name] = np.flatnonzero(self.domain_mask(name))
        return self._index[name]

    # ---- couches
    def add_layer(self, domain, name, data, atlas: str, provenance=None, partial=False):
        """data : volume 3D sur la grille du socle (rien hors du domaine) ou vecteur (n_voxels,). Couche complète :
        chaque voxel du domaine a un label ; partielle : 0 = non subdivisé. Tous les labels doivent être du tissu du
        domaine."""
        d = self.domains[domain]
        data = np.asarray(data)
        if data.ndim == 1:
            values = data
        else:
            if data.shape != self.socle.shape:
                raise ValueError(f"couche {name} : forme {data.shape} != socle {self.socle.shape}")
            values = data.ravel()[self.domain_index(domain)]
            outside = int(np.count_nonzero(data)) - int(np.count_nonzero(values))
            if outside:
                raise ValueError(f"couche {name} : {outside} voxels étiquetés hors du domaine {domain}")
        if len(values) != d.n_voxels:
            raise ValueError(f"couche {name} : {len(values)} valeurs pour {d.n_voxels} voxels")
        a = self.atlas(atlas)
        used = np.flatnonzero(np.bincount(values.astype(np.int64))).tolist() if len(values) else []
        unknown = [i for i in used if i not in a.by_index]
        if unknown:
            raise ValueError(f"couche {name} : valeurs absentes de l'atlas {atlas} : {unknown[:10]}")
        if not partial and 0 in used:
            raise ValueError(f"couche {name} : {int(np.sum(values == 0))} voxels du domaine sans label")
        tissue = label_tissue(a, self.view, prefer=(self.ref,))
        wrong = {a.by_index[i].name: tissue[i] for i in used if i != 0 and tissue[i] != domain}
        if wrong:
            raise ValueError(f"couche {name} : labels d'un autre tissu que {domain} : {wrong}")
        dtype = np.int16 if values.max(initial=0) < 2 ** 15 else np.int32
        d.layers[name] = Layer(name, atlas, values.astype(dtype, copy=False), partial, dict(provenance or {}))
        return d.layers[name]

    def values(self, domain, layer, fallback=True):
        """Valeurs d'une couche ; pour une couche partielle, les 0 prennent la référence (sauf fallback=False)."""
        L = self.domains[domain].layers[layer]
        if L.partial and fallback:
            return np.where(L.values != 0, L.values, self.domains[domain].layers[self.ref].values)
        return L.values

    def table(self, domain, layers=None):
        """(n_voxels, n_couches) : le vecteur de labels de chaque voxel du domaine (0 = non subdivisé)."""
        layers = list(layers or self.domains[domain].layers)
        return np.stack([self.values(domain, l, fallback=False) for l in layers], axis=1), layers

    def layer_volume(self, domain, layer, fill=0, fallback=False):
        v = self.values(domain, layer, fallback)
        out = np.full(self.socle.shape, fill, dtype=v.dtype)
        out.ravel()[self.domain_index(domain)] = v
        return out

    def combined_atlas(self):
        """Numérotation commune à toutes les versions : les labels de la référence gardent leur valeur, puis
        chaque label présent des autres couches (domaines puis couches dans l'ordre) prend la suivante.
        Rend (Atlas, remap) avec remap[(domaine, couche)] = table valeur de la couche -> valeur commune."""
        ref = self.atlas(self.ref)
        labels = list(ref.labels)
        nxt = max(ref.by_index) + 1
        remaps = {}
        ident = np.arange(max(ref.by_index) + 1, dtype=np.int32)
        for dom, d in self.domains.items():
            for lay, L in d.layers.items():
                if lay == self.ref:
                    remaps[(dom, lay)] = ident
                    continue
                a = self.atlas(L.atlas)
                remap = np.zeros(max(a.by_index) + 1, dtype=np.int32)
                used = set(np.flatnonzero(np.bincount(L.values.astype(np.int64))).tolist()) - {0}
                for l in a.labels:
                    if l.index not in used:
                        continue
                    remap[l.index] = nxt
                    labels.append(Label(nxt, f"{lay}:{l.name}", l.structure, l.side, l.relation,
                                        f"{dom} ; {L.atlas} {l.index}" + (f" ; {l.note}" if l.note else "")))
                    nxt += 1
                remaps[(dom, lay)] = remap
        return Atlas.from_labels(f"{self.ref}+couches", labels, self.onto), remaps

    def assemble(self, choice: dict[str, str] | None = None):
        """Un seul volume 3D : chaque domaine prend une de ses couches (la référence par défaut ; une couche
        partielle retombe sur la référence). Numérotation de combined_atlas ; rend (volume, Atlas combiné).
        assemble() redonne la carte détaillée de référence."""
        choice = choice or {}
        atlas, remaps = self.combined_atlas()
        vol = np.zeros(self.socle.shape, dtype=np.int32)
        for dom in self.domains:
            lay = choice.get(dom, self.ref)
            L = self.domains[dom].layers[lay]
            v = remaps[(dom, lay)][L.values]
            if L.partial:
                v = np.where(L.values != 0, v, self.domains[dom].layers[self.ref].values)
            vol.ravel()[self.domain_index(dom)] = v
        return vol, atlas

    # ---- comparaisons par l'ontologie
    def crosstab(self, domain, a, b, fallback=False):
        """Paires (label de a, label de b, voxels), les plus grosses d'abord ; « - » = non subdivisé."""
        va = self.values(domain, a, fallback).astype(np.int64)
        vb = self.values(domain, b, fallback).astype(np.int64)
        A = self.atlas(self.domains[domain].layers[a].atlas)
        B = self.atlas(self.domains[domain].layers[b].atlas)
        m = max(B.by_index) + 1
        pairs, counts = np.unique(va * m + vb, return_counts=True)
        out = [(A.by_index[int(p // m)].name if p // m else "-", B.by_index[int(p % m)].name if p % m else "-",
                int(c)) for p, c in zip(pairs, counts)]
        return sorted(out, key=lambda x: -x[2])

    def concordance(self, domain, layer, ref=None, top=10):
        """Part des voxels (subdivisés par la couche) où la structure du label de la couche et celle du label de la
        référence sont l'une sous l'autre (ou la même) ; les paires incompatibles les plus grosses."""
        ref = ref or self.ref
        desc = {}

        def under(x, y):  # x dans le sous-arbre de y (nœuds-groupes compris)
            if y not in desc:
                desc[y] = set(self.onto.descendants(y))
            return x in desc[y]

        A = self.atlas(self.domains[domain].layers[layer].atlas)
        R = self.atlas(self.domains[domain].layers[ref].atlas)
        ok, n, bad = 0, 0, []
        for la, lr, c in self.crosstab(domain, layer, ref):
            if la == "-":
                continue
            n += c
            sa, sr = A.by_name[la].structure, (R.by_name[lr].structure if lr != "-" else "")
            if sa and sr and (under(sa, sr) or under(sr, sa)):
                ok += c
            else:
                bad.append((lr, la, c))
        return {"compatible": ok / max(n, 1), "n_voxels": n, "incompatible_pairs": bad[:top]}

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

    def tissue_rows(self):
        """Socle « déplié » dans l'ordre des lignes : lut[1 + ligne] = numéro du tissu, lut[0] = 0."""
        names = list(self.domains)
        return np.repeat(np.array([0] + [self.domains[n].number for n in names], dtype=np.int16),
                         [1] + [self.domains[n].n_voxels for n in names])

    def socle_from_rows(self, rows):
        """Le tissu de chaque voxel se lit dans son numéro de ligne."""
        return self.tissue_rows()[_as_rows(rows)]

    def version_rows(self, choice: dict[str, str] | None = None):
        """Une version « dépliée » dans l'ordre des lignes : lut[1 + ligne] = label (numérotation de
        combined_atlas), lut[0] = 0. lut[rows] = la version assemblée sur la grille du volume des lignes.
        Rend (lut, Atlas combiné)."""
        choice = choice or {}
        atlas, remaps = self.combined_atlas()
        off, total = self._offsets()
        lut = np.zeros(total + 1, dtype=np.int16 if max(atlas.by_index) < 2 ** 15 else np.int32)
        for dom, d in self.domains.items():
            if not d.n_voxels:
                continue
            lay = choice.get(dom, self.ref)
            L = d.layers[lay]
            v = remaps[(dom, lay)][L.values]
            if L.partial:
                v = np.where(L.values != 0, v, d.layers[self.ref].values)
            lut[1 + off[dom]:1 + off[dom] + d.n_voxels] = v
        return lut, atlas

    def gather(self, rows, choice: dict[str, str] | None = None):
        """Version assemblée après transformation du volume des lignes : un seul accès indexé par voxel
        (~2 s pour une tête entière à 0,25 mm). Rend (volume, Atlas combiné), comme assemble()."""
        lut, atlas = self.version_rows(choice)
        return lut[_as_rows(rows)], atlas

    def regather(self, rows, affine=None):
        """Nouveau LayeredLabels complet (socle + toutes les couches) après une transformation du volume des
        lignes (plus proche voisin). Pour n'obtenir qu'une ou quelques versions, gather() est bien plus léger.
        report[domaine]["rows_lost"] = lignes de la table qui ne sont plus vues par aucun voxel."""
        rows = _as_rows(rows)
        off, total = self._offsets()
        new = LayeredLabels(self.socle_from_rows(rows), self.affine if affine is None else affine, self.view,
                            self.ref, self.onto)
        new._atlases = self._atlases
        seen = np.zeros(total + 1, dtype=bool)
        seen[rows] = True
        flat = rows.ravel()
        report = {}
        for name, d in self.domains.items():
            r = flat[new.domain_index(name)]
            r -= 1 + off[name]
            report[name] = {"n_voxels": len(r),
                            "rows_lost": int(d.n_voxels - seen[1 + off[name]:1 + off[name] + d.n_voxels].sum())}
            for L in d.layers.values():
                new.domains[name].layers[L.name] = Layer(L.name, L.atlas, L.values[r], L.partial,
                                                         dict(L.provenance))
        new.report = report
        return new

    def warp(self, fn, affine=None):
        """fn : volume 3D entier -> volume 3D transformé, au plus proche voisin."""
        return self.regather(fn(self.row_index()), affine)

    # ---- TorchIO
    @staticmethod
    def rows_to_channels(rows):
        """Deux canaux int32 (bits hauts, 12 bits bas) : exacts une fois passés en float32 dans TorchIO."""
        rows = _as_rows(rows)
        ch = np.empty((2,) + rows.shape, dtype=np.int32)
        np.right_shift(rows, ROW_BITS, out=ch[0])
        np.bitwise_and(rows, 2 ** ROW_BITS - 1, out=ch[1])
        return ch

    @staticmethod
    def channels_to_rows(ch):
        rows = np.asarray(ch[0]).astype(np.int32)  # < 2**31 : pas besoin d'int64
        rows <<= ROW_BITS
        rows |= np.asarray(ch[1]).astype(np.int32)
        return rows

    def to_tio(self, rows_key="layer_rows"):
        """Un LabelMap (2 canaux) pour un tio.Subject. Ne lui appliquer ni transformation qui change les valeurs
        (OneHot, RemapLabels, SequentialLabels...) ni rééchantillonnage autre qu'au plus proche voisin."""
        import torch
        import torchio as tio
        return {rows_key: tio.LabelMap(torch.as_tensor(self.rows_to_channels(self.row_index())), affine=self.affine)}

    def from_tio(self, subject, rows_key="layer_rows"):
        """LayeredLabels complet après transformation (voir regather)."""
        rows = self.channels_to_rows(subject[rows_key].data.cpu().numpy())
        return self.regather(rows, np.asarray(subject[rows_key].affine))

    def version_from_tio(self, subject, choice: dict[str, str] | None = None, rows_key="layer_rows"):
        """Une version assemblée après transformation (voir gather) : (volume, Atlas combiné)."""
        return self.gather(self.channels_to_rows(subject[rows_key].data.cpu().numpy()), choice)

    # ---- disque : tables
    def _manifest(self):
        return {"format": FORMAT, "view": self.view.name, "ref": self.ref,
                "socle": {"file": "socle.nii.gz", "shape": list(self.socle.shape)},
                "domains": {n: {"tissue_index": d.number, "n_voxels": d.n_voxels,
                                "layers": {l.name: {"atlas": l.atlas, "partial": l.partial,
                                                    "provenance": l.provenance} for l in d.layers.values()}}
                            for n, d in self.domains.items()}}

    def _save_nii(self, vol, path, atlas):
        import nibabel as nib
        vol = np.asarray(vol)
        img = nib.Nifti1Image(vol.astype(np.int16), self.affine)
        img.set_data_dtype(np.int16)
        img.header.set_xyzt_units("mm")
        nib.save(img, path)
        present = set(np.flatnonzero(np.bincount(vol.ravel().astype(np.int64))).tolist())
        stem = str(path)[:-len(".nii.gz")]
        write_lut(atlas, stem + ".lut.txt", self.onto, present)
        write_atlas(atlas, stem + ".tsv", present)

    def save(self, folder):
        """socle.nii.gz (tissus) + <domaine>.npz (une colonne par couche) + manifest.json."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self._save_nii(self.socle, folder / "socle.nii.gz", self.tissue)
        for name, d in self.domains.items():
            if d.layers and d.n_voxels:
                np.savez_compressed(folder / f"{name}.npz", **{l.name: l.values for l in d.layers.values()})
        (folder / "manifest.json").write_text(json.dumps(self._manifest(), indent=1, ensure_ascii=False))

    @classmethod
    def load(cls, folder, ontology=None):
        import nibabel as nib
        folder = Path(folder)
        man = json.loads((folder / "manifest.json").read_text())
        assert man["format"] == FORMAT, man["format"]
        img = nib.load(folder / man["socle"]["file"])
        self = cls(np.asarray(img.dataobj).astype(np.int16), img.affine, man["view"], man["ref"], ontology)
        for name, x in man["domains"].items():
            if self.domains[name].n_voxels != x["n_voxels"]:
                raise ValueError(f"domaine {name} : {self.domains[name].n_voxels} voxels, {x['n_voxels']} attendus")
            if not x["n_voxels"]:  # domaine vide (lésions absentes...) : pas de fichier
                for lname, meta in x["layers"].items():
                    self.domains[name].layers[lname] = Layer(lname, meta["atlas"], np.zeros(0, np.int16),
                                                             meta["partial"], meta["provenance"])
            elif x["layers"]:
                with np.load(folder / f"{name}.npz") as z:
                    for lname, meta in x["layers"].items():
                        self.domains[name].layers[lname] = Layer(lname, meta["atlas"], z[lname], meta["partial"],
                                                                 meta["provenance"])
        return self

    # ---- disque : 100 % NIfTI (visualisation, échange)
    def to_nifti(self, folder, versions: dict[str, dict[str, str]] | None = None):
        """socle.nii.gz (tissus) ; versions/<ref>.nii.gz (carte détaillée de référence) et versions/<nom>.nii.gz
        (volumes assemblés, numérotation commune) ; layers/<domaine>__<couche>.nii.gz pour chaque couche autre que
        la référence (0 hors domaine ou non subdivisé, numérotation de son atlas). À côté de chaque volume, une LUT
        FreeSurfer (.lut.txt) et une table (.tsv), limitées aux labels présents ; manifest.json."""
        folder = Path(folder)
        (folder / "layers").mkdir(parents=True, exist_ok=True)
        (folder / "versions").mkdir(exist_ok=True)
        man = self._manifest()
        man["format"] += "+nifti"
        self._save_nii(self.socle, folder / "socle.nii.gz", self.tissue)
        versions = {self.ref: {}, **(versions or {})}
        man["versions"] = {}
        for vname, choice in versions.items():
            vol, atlas = self.assemble(choice)
            self._save_nii(vol, folder / f"versions/{vname}.nii.gz", atlas)
            man["versions"][vname] = {"file": f"versions/{vname}.nii.gz", "choice": choice}
        for name, d in self.domains.items():
            for lay, L in d.layers.items():
                if lay == self.ref or not d.n_voxels:
                    man["domains"][name]["layers"][lay]["file"] = f"versions/{self.ref}.nii.gz"
                    continue
                f = f"layers/{name}__{lay}.nii.gz"
                self._save_nii(self.layer_volume(name, lay), folder / f, self.atlas(L.atlas))
                man["domains"][name]["layers"][lay]["file"] = f
        (folder / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False))

    @classmethod
    def from_nifti(cls, folder, ontology=None):
        """Relit un dossier écrit par to_nifti (socle + référence + une couche par fichier)."""
        import nibabel as nib
        folder = Path(folder)
        man = json.loads((folder / "manifest.json").read_text())
        img = nib.load(folder / man["socle"]["file"])
        self = cls(np.asarray(img.dataobj).astype(np.int16), img.affine, man["view"], man["ref"], ontology)
        full = np.ascontiguousarray(np.asarray(nib.load(folder / f"versions/{self.ref}.nii.gz").dataobj)).ravel()
        for name, x in man["domains"].items():
            for lay, meta in x["layers"].items():
                if lay == self.ref:
                    data = full[self.domain_index(name)]
                else:
                    data = np.asarray(nib.load(folder / meta["file"]).dataobj)
                self.add_layer(name, lay, data, meta["atlas"], meta["provenance"], meta["partial"])
        return self

    def summary(self):
        return [{"domain": n, "n_voxels": d.n_voxels, "layers": ";".join(d.layers)} for n, d in self.domains.items()]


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


def write_lut(atlas: Atlas, path, onto: Ontology, present=None):
    """LUT au format FreeSurferColorLUT (freeview, mrview, fsleyes) : index nom R G B A ; seulement les labels
    présents (et le fond) si present est donné."""
    col = _colors(atlas, onto)
    with open(path, "w") as f:
        for l in atlas.labels:
            if present is not None and l.index not in present and l.index != 0:
                continue
            r, g, b = col[l.index]
            f.write(f"{l.index:<6d} {l.name.replace(' ', '_'):<60s} {r:3d} {g:3d} {b:3d} 0\n")


def write_atlas(atlas: Atlas, path, present=None):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["index", "name", "structure", "side", "relation", "note"])
        for l in atlas.labels:
            if present is None or l.index in present or l.index == 0:
                w.writerow([l.index, l.name, l.structure, l.side, l.relation, l.note])
