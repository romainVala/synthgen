"""Ancre + couches à support : plusieurs parcellations d'un même cerveau (prototype, 01/01/2027, v0.3).

- ancre : la carte détaillée de référence (AssN), complète sur la tête. Elle fixe l'ordre des voxels (ligne i = i-ème
  voxel non nul de l'ancre, ordre C) ; le tissu (vue tissueSynth) et toute autre vue s'en calculent.
- couche : une parcellation complète de son support. Le support est déclaré par la couche : une liste de tissus de
  la vue et/ou de labels de l'ancre (ex. ["GM"], ["WM"], ["diploe", "skull"]) ; les supports de couches différentes
  peuvent se chevaucher (lobes GM + WM et DKT sur la GM). Chaque voxel du support a un label (pas de 0) et rien
  n'est étiqueté hors du support. Un label dont le tissu est connu doit être du tissu de son voxel (vérifié).
  Concilier deux logiciels (ex. DKT + hippocampe/amygdale d'aseg pour couvrir la GM) se fait en construisant la
  couche, pas dans le format.
- version : l'ancre, puis des couches appliquées dans l'ordre (chacune remplace l'ancre sur son support) ;
  numérotation commune (combined_atlas). Une parcellation qui ne fait que regrouper les labels de l'ancre (aseg) est
  une vue, pas une couche.

Stockage : anchor.nii.gz + layers.npz (une valeur par voxel du support, ordre des lignes) + manifest.json. Copie
100 % NIfTI pour la visualisation (to_nifti / from_nifti), équivalente.

Transformations spatiales : on transforme le seul volume des numéros de ligne (0 hors tête), au plus proche voisin,
puis on relit l'ancre, les versions voulues (gather : lut[rows], quelques secondes par tête) ou toutes les couches
(regather). Dans TorchIO, ce volume passe en deux canaux (rows_to_channels) : TorchIO interpole en float32, exact
jusqu'à 2^24 seulement. Pas d'interpolation possible : c'est aussi ce qui garde toutes les couches d'un voxel dans
le même tissu.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ontology import Atlas, Label, Ontology, View, _as_index

FORMAT = "synthgen-layered/0.3"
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
    support: list[str]  # tissus de la vue et/ou labels de l'ancre
    values: np.ndarray  # une valeur par voxel du support, dans l'ordre des lignes (ordre C) ; jamais 0
    provenance: dict = field(default_factory=dict)


def _as_rows(rows):
    """Volume des lignes en int32 ordre C (sans copie si c'est déjà le cas)."""
    rows = np.asarray(rows)
    if rows.dtype != np.int32:
        if rows.size and (rows.min() < 0 or rows.max() >= 2 ** 31):
            raise ValueError("numéros de ligne hors de int32")
        rows = rows.astype(np.int32)
    return np.ascontiguousarray(rows)


class LayeredLabels:
    """Ancre 3D (carte de référence) + couches à support. Volumes en numpy, ordre C."""

    def __init__(self, anchor, affine, view="tissueSynth", ref="AssN", ontology: Ontology | None = None):
        self.onto = ontology or Ontology()
        self.view = view if isinstance(view, View) else View.load(view)
        self.ref = ref  # nom de l'atlas de l'ancre
        self.anchor = np.ascontiguousarray(_as_index(anchor))
        if self.anchor.dtype != np.int16 and self.anchor.max(initial=0) < 2 ** 15:
            self.anchor = self.anchor.astype(np.int16)
        self.affine = np.asarray(affine, dtype=float)
        a = self.atlas(ref)
        self.tissue = tissue_atlas(self.view, a)
        res, ci = self.view.resolve(a), self.view.class_index(ref)
        present = np.flatnonzero(np.bincount(self.ref_rows(), minlength=1)) if self.anchor.size else []
        unknown = [int(i) for i in present if int(i) not in a.by_index]
        if unknown:
            raise ValueError(f"valeurs de l'ancre absentes de {ref} : {unknown[:10]}")
        lost = [a.by_index[int(i)].name for i in present if i != 0 and res.get(int(i)) is None]
        if lost:
            raise ValueError(f"labels {ref} sans tissu dans {self.view.name} : {lost}")
        # tissu de chaque label de l'ancre (lut : valeur de l'ancre -> numéro du tissu)
        self._tissue_lut = np.zeros(max(a.by_index) + 1, np.int16)
        for i, c in res.items():
            if c is not None and i != 0:
                self._tissue_lut[i] = ci[c]
        self.layers: dict[str, Layer] = {}
        self.report = {}

    @classmethod
    def from_detailed(cls, full, affine, ref="AssN", view="tissueSynth", provenance=None, ontology=None):
        """Compatibilité v0.2 : l'ancre est la carte détaillée elle-même."""
        self = cls(full, affine, view, ref, ontology)
        self.provenance = dict(provenance or {})
        return self

    def atlas(self, name) -> Atlas:
        if not hasattr(self, "_atlases"):
            self._atlases = {}
        if name not in self._atlases:
            self._atlases[name] = Atlas(name, self.onto)
        return self._atlases[name]

    # ---- ancre, tissus, lignes
    @property
    def n_voxels(self):
        if not hasattr(self, "_n"):
            self._n = int(np.count_nonzero(self.anchor))
        return self._n

    def ref_rows(self):
        """Valeurs de l'ancre dans l'ordre des lignes (les voxels non nuls, ordre C)."""
        if getattr(self, "_ref_rows", None) is None:
            self._ref_rows = self.anchor[self.anchor != 0]
        return self._ref_rows

    @property
    def socle(self):
        """Tissu de chaque voxel (vue de l'ancre)."""
        return self._tissue_lut[self.anchor]

    def support_labels(self, support) -> np.ndarray:
        """lut booléenne sur les valeurs de l'ancre : True = dans le support."""
        a = self.atlas(self.ref)
        lut = np.zeros(max(a.by_index) + 1, bool)
        for s in support:
            if s in self.tissue.by_name:
                lut |= self._tissue_lut == self.tissue.by_name[s].index
            elif s in a.by_name:
                lut[a.by_name[s].index] = True
            else:
                raise ValueError(f"support : {s!r} n'est ni un tissu de {self.view.name} ni un label de {self.ref}")
        lut[0] = False
        return lut

    def support_mask(self, layer_or_support):
        """Masque 3D du support d'une couche (nom) ou d'une liste de tissus/labels."""
        sup = self.layers[layer_or_support].support if isinstance(layer_or_support, str) else layer_or_support
        return self.support_labels(sup)[self.anchor]

    def _support_rows(self, name):
        """Masque du support dans l'ordre des lignes (longueur n_voxels)."""
        return self.support_labels(self.layers[name].support)[self.ref_rows()]

    # ---- couches
    def add_layer(self, name, data, atlas: str, support, provenance=None):
        """data : volume 3D sur la grille de l'ancre (rien hors du support) ou vecteur (voxels du support, ordre C).
        La couche doit étiqueter chaque voxel de son support ; un label de tissu connu doit être d'un tissu du support."""
        if name == self.ref:
            raise ValueError(f"{name} : nom réservé à l'ancre")
        support = [support] if isinstance(support, str) else list(support)
        mask = self.support_mask(support)
        data = np.asarray(data)
        if data.ndim == 1:
            values = data
            if len(values) != int(mask.sum()):
                raise ValueError(f"couche {name} : {len(values)} valeurs pour {int(mask.sum())} voxels du support")
        else:
            if data.shape != self.anchor.shape:
                raise ValueError(f"couche {name} : forme {data.shape} != ancre {self.anchor.shape}")
            values = data[mask]  # ordre C quel que soit l'ordre mémoire
            outside = int(np.count_nonzero(data)) - int(np.count_nonzero(values))
            if outside:
                raise ValueError(f"couche {name} : {outside} voxels étiquetés hors du support {support}")
        a = self.atlas(atlas)
        counts = np.bincount(values.astype(np.int64), minlength=1) if len(values) else np.zeros(1, int)
        used = np.flatnonzero(counts).tolist()
        unknown = [i for i in used if i not in a.by_index]
        if unknown:
            raise ValueError(f"couche {name} : valeurs absentes de l'atlas {atlas} : {unknown[:10]}")
        if counts[0]:
            raise ValueError(f"couche {name} : {int(counts[0])} voxels du support {support} sans label")
        # tissu : celui du label (si connu) doit être un tissu du support. Sur un support d'un seul tissu, c'est celui
        # du voxel ; sur plusieurs (WM + tronc), un label peut déborder sur l'autre tissu : l'ancre décide du tissu.
        tl = label_tissue(a, self.view, prefer=(self.ref,))
        lab_t = np.full(max(a.by_index) + 1, -1, np.int16)
        for i, c in tl.items():
            if c is not None and i != 0:
                lab_t[i] = self.tissue.by_name[c].index
        vox_t = self._tissue_lut[self.anchor[mask]]
        ok_t = np.zeros(max(len(self.tissue.by_index), int(vox_t.max(initial=0)) + 1, int(lab_t.max(initial=0)) + 1), bool)
        ok_t[np.unique(vox_t)] = True
        lt = lab_t[values]
        bad = (lt >= 0) & ~ok_t[np.maximum(lt, 0)]
        if bad.any():
            pairs, c = np.unique(values[bad].astype(np.int64) * 1000 + vox_t[bad], return_counts=True)
            ex = {f"{a.by_index[int(p // 1000)].name} dans {self.tissue.by_index[int(p % 1000)].name}": int(n)
                  for p, n in sorted(zip(pairs, c), key=lambda x: -x[1])[:10]}
            raise ValueError(f"couche {name} : {int(bad.sum())} voxels avec un label d'un autre tissu : {ex}")
        dtype = np.int16 if values.max(initial=0) < 2 ** 15 else np.int32
        self.layers[name] = Layer(name, atlas, support, values.astype(dtype, copy=False), dict(provenance or {}))
        return self.layers[name]

    def values(self, layer):
        return self.ref_rows() if layer == self.ref else self.layers[layer].values

    def layer_volume(self, layer, fill=0):
        """Volume 3D d'une couche, numérotation de son atlas ; fill hors du support."""
        if layer == self.ref:
            return self.anchor.copy()
        L = self.layers[layer]
        out = np.full(self.anchor.shape, fill, dtype=L.values.dtype)
        out[self.support_mask(layer)] = L.values
        return out

    def combined_atlas(self):
        """Numérotation commune à toutes les versions : les labels de l'ancre gardent leur valeur, puis chaque label
        présent des couches (dans l'ordre) prend la suivante. Rend (Atlas, remap) avec remap[couche] = table
        valeur de la couche -> valeur commune."""
        ref = self.atlas(self.ref)
        labels = list(ref.labels)
        nxt = max(ref.by_index) + 1
        remaps = {}
        for lay, L in self.layers.items():
            a = self.atlas(L.atlas)
            remap = np.zeros(max(a.by_index) + 1, dtype=np.int32)
            used = set(np.flatnonzero(np.bincount(L.values.astype(np.int64), minlength=1)).tolist()) - {0}
            for l in a.labels:
                if l.index not in used:
                    continue
                remap[l.index] = nxt
                labels.append(Label(nxt, f"{lay}:{l.name}", l.structure, l.side, l.relation,
                                    f"{'+'.join(L.support)} ; {L.atlas} {l.index}" + (f" ; {l.note}" if l.note else "")))
                nxt += 1
            remaps[lay] = remap
        return Atlas.from_labels(f"{self.ref}+couches", labels, self.onto), remaps

    def version_rows(self, layers=()):
        """Une version « dépliée » dans l'ordre des lignes : lut[1 + ligne] = label (numérotation de
        combined_atlas), lut[0] = 0 ; l'ancre puis chaque couche de `layers` sur son support, dans l'ordre.
        lut[rows] = la version sur la grille du volume des lignes. Rend (lut, Atlas combiné)."""
        layers = [layers] if isinstance(layers, str) else list(layers or [])
        atlas, remaps = self.combined_atlas()
        lut = np.zeros(self.n_voxels + 1, dtype=np.int16 if max(atlas.by_index) < 2 ** 15 else np.int32)
        body = lut[1:]
        body[:] = self.ref_rows()
        for lay in layers:
            body[self._support_rows(lay)] = remaps[lay][self.layers[lay].values]
        return lut, atlas

    def assemble(self, layers=()):
        """Un seul volume 3D : l'ancre, puis les couches `layers` dans l'ordre (chacune sur son support).
        Numérotation de combined_atlas ; rend (volume, Atlas combiné). assemble() redonne l'ancre."""
        lut, atlas = self.version_rows(layers)
        vol = np.zeros(self.anchor.shape, dtype=lut.dtype)
        vol[self.anchor != 0] = lut[1:]
        return vol, atlas

    # ---- comparaisons par l'ontologie
    def crosstab(self, a, b=None):
        """Paires (label de a, label de b, voxels) sur l'intersection des supports, les plus grosses d'abord.
        b = l'ancre par défaut."""
        b = b or self.ref
        n = self.n_voxels
        m_a = self._support_rows(a) if a != self.ref else np.ones(n, bool)
        m_b = self._support_rows(b) if b != self.ref else np.ones(n, bool)
        va = np.zeros(n, np.int64)
        vb = np.zeros(n, np.int64)
        va[m_a] = self.values(a)
        vb[m_b] = self.values(b)
        both = m_a & m_b
        A, B = self.atlas(self._atlas_of(a)), self.atlas(self._atlas_of(b))
        k = max(B.by_index) + 1
        pairs, counts = np.unique(va[both] * k + vb[both], return_counts=True)
        out = [(A.by_index[int(p // k)].name, B.by_index[int(p % k)].name, int(c)) for p, c in zip(pairs, counts)]
        return sorted(out, key=lambda x: -x[2])

    def _atlas_of(self, layer):
        return self.ref if layer == self.ref else self.layers[layer].atlas

    def concordance(self, layer, ref=None, top=10):
        """Part des voxels du support où la structure du label de la couche et celle du label de la référence sont
        l'une sous l'autre (ou la même) ; les paires incompatibles les plus grosses."""
        ref = ref or self.ref
        desc = {}

        def under(x, y):  # x dans le sous-arbre de y (nœuds-groupes compris)
            if y not in desc:
                desc[y] = set(self.onto.descendants(y))
            return x in desc[y]

        A, R = self.atlas(self._atlas_of(layer)), self.atlas(self._atlas_of(ref))
        ok, n, bad = 0, 0, []
        for la, lr, c in self.crosstab(layer, ref):
            n += c
            sa, sr = A.by_name[la].structure, R.by_name[lr].structure
            if sa and sr and (under(sa, sr) or under(sr, sa)):
                ok += c
            else:
                bad.append((lr, la, c))
        return {"compatible": ok / max(n, 1), "n_voxels": n, "incompatible_pairs": bad[:top]}

    # ---- transformations spatiales
    def row_index(self):
        """Volume int32 : 0 hors tête, sinon 1 + numéro de ligne (voxels non nuls de l'ancre, ordre C)."""
        if self.n_voxels >= 2 ** 31 - 1:
            raise OverflowError(self.n_voxels)
        rows = np.zeros(self.anchor.shape, dtype=np.int32)
        rows[self.anchor != 0] = np.arange(1, self.n_voxels + 1, dtype=np.int32)
        return rows

    def anchor_from_rows(self, rows):
        """L'ancre sur la grille du volume des lignes."""
        lut = np.zeros(self.n_voxels + 1, self.anchor.dtype)
        lut[1:] = self.ref_rows()
        return lut[_as_rows(rows)]

    def socle_from_rows(self, rows):
        """Le tissu de chaque voxel se lit dans son numéro de ligne."""
        lut = np.zeros(self.n_voxels + 1, np.int16)
        lut[1:] = self._tissue_lut[self.ref_rows()]
        return lut[_as_rows(rows)]

    def gather(self, rows, layers=()):
        """Version (ancre + couches) après transformation du volume des lignes : un seul accès indexé par voxel.
        Rend (volume, Atlas combiné), comme assemble()."""
        lut, atlas = self.version_rows(layers)
        return lut[_as_rows(rows)], atlas

    def regather(self, rows, affine=None):
        """Nouveau LayeredLabels complet (ancre + toutes les couches) après transformation du volume des lignes
        (plus proche voisin). Pour n'obtenir qu'une ou quelques versions, gather() est plus léger.
        report["rows_lost"] = voxels de l'ancre qui ne sont plus vus par aucun voxel."""
        rows = _as_rows(rows)
        new = LayeredLabels(self.anchor_from_rows(rows), self.affine if affine is None else affine, self.view,
                            self.ref, self.onto)
        new._atlases = self._atlases
        seen = np.zeros(self.n_voxels + 1, dtype=bool)
        seen[rows] = True
        for name, L in self.layers.items():
            m = self._support_rows(name)
            pos = np.cumsum(m, dtype=np.int32)  # ligne -> 1 + position dans le support
            pos -= 1
            r = rows[new.support_mask(L.support)]  # ordre C du nouveau support
            r -= 1
            new.layers[name] = Layer(name, L.atlas, list(L.support), L.values[pos[r]], dict(L.provenance))
        new.report = {"n_voxels": new.n_voxels, "rows_lost": int(self.n_voxels - seen[1:].sum())}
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

    def version_from_tio(self, subject, layers=(), rows_key="layer_rows"):
        """Une version après transformation (voir gather) : (volume, Atlas combiné)."""
        return self.gather(self.channels_to_rows(subject[rows_key].data.cpu().numpy()), layers)

    # ---- disque : tables
    def _manifest(self):
        return {"format": FORMAT, "view": self.view.name, "ref": self.ref,
                "anchor": {"file": "anchor.nii.gz", "shape": list(self.anchor.shape), "n_voxels": self.n_voxels},
                "layers": {l.name: {"atlas": l.atlas, "support": l.support, "n_voxels": len(l.values),
                                    "provenance": l.provenance} for l in self.layers.values()}}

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
        """anchor.nii.gz + layers.npz (une entrée par couche) + manifest.json."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self._save_nii(self.anchor, folder / "anchor.nii.gz", self.atlas(self.ref))
        np.savez_compressed(folder / "layers.npz", **{l.name: l.values for l in self.layers.values()})
        (folder / "manifest.json").write_text(json.dumps(self._manifest(), indent=1, ensure_ascii=False))

    @classmethod
    def load(cls, folder, ontology=None):
        import nibabel as nib
        folder = Path(folder)
        man = json.loads((folder / "manifest.json").read_text())
        assert man["format"] == FORMAT, man["format"]
        img = nib.load(folder / man["anchor"]["file"])
        self = cls(np.asarray(img.dataobj, dtype=np.int16), img.affine, man["view"], man["ref"], ontology)
        with np.load(folder / "layers.npz") as z:
            for name, meta in man["layers"].items():
                v = z[name]
                if len(v) != meta["n_voxels"] or len(v) != int(self._support_rows_of(meta["support"]).sum()):
                    raise ValueError(f"couche {name} : {len(v)} valeurs, support de taille différente")
                self.layers[name] = Layer(name, meta["atlas"], meta["support"], v, meta["provenance"])
        return self

    def _support_rows_of(self, support):
        return self.support_labels(support)[self.ref_rows()]

    # ---- disque : 100 % NIfTI (visualisation, échange)
    def to_nifti(self, folder, versions: dict[str, list[str]] | None = None):
        """tissue.nii.gz (vue tissu) ; versions/<ref>.nii.gz (l'ancre) et versions/<nom>.nii.gz (ancre + couches,
        numérotation commune) ; layers/<couche>.nii.gz (numérotation de son atlas, 0 hors support). À côté de
        chaque volume, une LUT FreeSurfer (.lut.txt) et une table (.tsv), limitées aux labels présents ;
        manifest.json."""
        folder = Path(folder)
        (folder / "layers").mkdir(parents=True, exist_ok=True)
        (folder / "versions").mkdir(exist_ok=True)
        man = self._manifest()
        man["format"] += "+nifti"
        man["anchor"]["file"] = f"versions/{self.ref}.nii.gz"
        self._save_nii(self.socle, folder / "tissue.nii.gz", self.tissue)
        self._save_nii(self.anchor, folder / man["anchor"]["file"], self.atlas(self.ref))
        man["versions"] = {}
        for vname, layers in (versions or {}).items():
            vol, atlas = self.assemble(layers)
            self._save_nii(vol, folder / f"versions/{vname}.nii.gz", atlas)
            man["versions"][vname] = {"file": f"versions/{vname}.nii.gz", "layers": list(layers)}
        for lay, L in self.layers.items():
            f = f"layers/{lay}.nii.gz"
            self._save_nii(self.layer_volume(lay), folder / f, self.atlas(L.atlas))
            man["layers"][lay]["file"] = f
        (folder / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False))

    @classmethod
    def from_nifti(cls, folder, ontology=None):
        """Relit un dossier écrit par to_nifti (ancre + une couche par fichier, supports du manifeste)."""
        import nibabel as nib
        folder = Path(folder)
        man = json.loads((folder / "manifest.json").read_text())
        img = nib.load(folder / man["anchor"]["file"])
        self = cls(np.asarray(img.dataobj, dtype=np.int16), img.affine, man["view"], man["ref"], ontology)
        for lay, meta in man["layers"].items():
            self.add_layer(lay, np.asarray(nib.load(folder / meta["file"]).dataobj), meta["atlas"], meta["support"],
                           meta["provenance"])
        return self

    def summary(self):
        return [{"layer": n, "atlas": L.atlas, "support": "+".join(L.support), "n_voxels": len(L.values)}
                for n, L in self.layers.items()]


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
