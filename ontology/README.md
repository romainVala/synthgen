# Ontologie des labels (prototype, 26/12/2026)

Remplace à terme les CSV larges (`labels/RL_All_label_remap.csv`, `labels/label_AllenB.csv`) par trois sortes de
tables séparées, plus un module Python. Rien dans synthgen ne l'utilise encore.

## Fichiers

| fichier | contenu |
|---|---|
| `tables/structures.tsv` | l'arbre : `acronym, id, name, parent, source, uberon, color, members` (495 nœuds) |
| `tables/atlas_<atlas>.tsv` | une ligne par valeur de voxel : `index, name, structure, side, relation, note` ; atlas `AssN`, `Allen` (sujet SujAllen), `NextBrain` (LUT planumatlas, droite = +10000), `aseg` (FreeSurfer) |
| `views/<vue>.tsv` | règles d'une vue (regroupement) : `target, side, atlas, class` |
| `views/<vue>.classes.tsv` | ordre et numéros des classes : `class, index` (+ `index_<atlas>` si un atlas numérote autrement) |
| `ontology.py` | `Ontology`, `Atlas`, `View`, `derive_view`, `compare`, `to_legacy` |
| `layered.py` | `LayeredLabels` : ancre AssN + couches complètes à support (plusieurs parcellations d'une même région) |
| `migration/` | scripts qui ont produit les tables à partir des CSV actuels (à ne relancer que pour refaire la migration) |
| `test_ontology.py` | tests, dont : chaque vue redonne exactement la colonne du CSV large |
| `test_layered.py` | tests du format socle + couches sur un fantôme (dont transformation TorchIO) |

## Arbre (`structures.tsv`)

- Deux racines : `CCR` (craniocervical region, UBERON) et `Patho` (lésions, propre à synthgen).
- `CCR > Head > Br` : sous `Br`, l'ontologie Allen (structure graph 16), réduite aux nœuds utilisés et à leurs ancêtres.
- Hors cerveau : des nœuds UBERON (tête, crâne, orbite, nez, oreille, cou…), avec un parent choisi à la main
  (UBERON est un graphe à plusieurs parents).
- `id` = `ALLEN:<id>`, `UBERON:<id>` ou `SG:<acronyme>` ; `uberon` = terme UBERON correspondant (lien `DHBA:` d'UBERON
  pour les nœuds Allen, 201 nœuds sur 269).
- Nœuds-groupes (`source=group`, colonne `members`) : concepts courants absents de l'arbre Allen, qui sépare
  substance grise et blanche, définis comme union de nœuds. Pour l'instant `BrStem` (brainstem, UBERON:0002298)
  = M + Pn + Mo + HWM. `descendants("BrStem")` rend l'union ; un groupe n'est l'enfant de personne.
- Le côté n'est jamais dans l'arbre.

## Atlas (`atlas_<atlas>.tsv`)

Chaque valeur de voxel pointe vers une structure, avec un côté (`R`, `L`, `M`) et une relation :

| relation | sens | exemple |
|---|---|---|
| `=` | le label est la structure | `R_mediodorsal_nucleus_of_thalamus` → `MD` |
| `rest` | la structure moins ses descendants étiquetés (voxels laissés au parent par l'atlas Allen) | `R_thalamus` → `THM` |
| `part` | une partie de la structure, sans nœud propre | `R_anterior_cingulate_gyrus` (NMM) → `CgG` |
| `none` | pas de structure | `background` |

Les numéros restent ceux des volumes (fixés par l'entraînement) : chaque volume a sa table.

## Vues (`views/`)

Un label prend la classe de la règle la plus proche en remontant l'arbre depuis sa structure. Une règle
`label:<nom>` vaut pour un label précis ; une règle `atlas=<atlas>` l'emporte sur `*` au même nœud, de même pour
le côté. Exemple (`tissueSynth`) : `THM → Thal`, `AMY → GM`, `HTH → HypoThal`, `Pin → HypoThal` (exception visible).

Les vues actuelles ont été dérivées automatiquement des colonnes des CSV larges (`migration/derive_views.py`) :
11 vues, 18 couples vue × atlas, **0 différence** avec les CSV. Seule incohérence non représentable : dans
`labels_Allen.csv`, la classe `Lesion_Tumor` de `Stratified_Tissue` a trois numéros (16, 17, 18).

## TeachingSet (planumatlas)

`views/TeachingSet.tsv` traduit les unités « Learning anatomy » de planumatlas (`config/learning-anatomy.yaml` :
unions explicites de labels NextBrain et aseg) en règles sur l'arbre : 100 règles, presque une par unité
(`THM → thalamus`, `HTH → hypothalamus`, `AMY → amygdala`…), redonnent exactement les 406 labels des unités
(`migration/teaching_set.py`). Une classe `-` exclut les labels de la vue. Les lobules CerebNet ne sont pas repris
(pas d'atlas CerebNet ici).

## Parcellations multiples : ancre + couches à support (`layered.py`, v0.3)

Une vue regroupe des labels (elle se calcule à partir du volume) ; une parcellation découpe autrement une région
(elle ne se calcule pas : il lui faut ses propres données). Format (v0.3, 01/01/2027 ; v0.2 « un domaine par tissu »
dans l'historique, b66f1e5) :

- **ancre** : la carte détaillée de référence (AssN), complète sur la tête. Elle fixe l'ordre des voxels (ligne i =
  i-ème voxel non nul, ordre C). Le tissu (`tissueSynth`) et toute autre vue s'en calculent (`ll.socle`).
- **couche** : une parcellation **complète** de son **support**, avec son atlas (`tables/atlas_<atlas>.tsv`,
  numérotation du logiciel d'origine) et sa provenance.
  - Le support est déclaré par la couche : tissus de la vue et/ou labels de l'ancre (`["GM"]`, `["WM"]`,
    `["diploe", "skull"]`…). Les supports de couches différentes peuvent se chevaucher (lobes GM + WM et DKT sur la GM).
  - Chaque voxel du support a un label (pas de 0, pas de couche partielle), rien n'est étiqueté hors du support, et un
    label dont le tissu est connu doit être du tissu de son voxel (vérifié par la vue tissueSynth).
  - Concilier deux logiciels se fait en construisant la couche (ex. FastSurfer GM = DKT + hippocampe + amygdale
    d'aseg ; FastSurfer WM = WM + 5 segments du corps calleux), pas dans le format.
- **version** : l'ancre, puis des couches appliquées dans l'ordre, chacune sur son support. Numérotation commune : les
  labels de l'ancre gardent leur numéro, ceux des couches suivent ; une LUT vaut pour toutes les versions.
- Une parcellation qui ne fait que **regrouper** l'ancre n'est pas une couche mais une vue : FreeSurfer aseg
  (thalamus, putamen, pallidum…) = `views/aseg.tsv` (`migration/aseg_view.py` ; conventions FreeSurfer : claustrum,
  septum, BNST, prosencéphale basal → substance blanche ; hypothalamus, noyau rouge, substance noire → VentralDC).
- Stockage (`save`/`load`) : `anchor.nii.gz` + `layers.npz` (par couche, une valeur par voxel du support, dans l'ordre
  des lignes) + `manifest.json` (atlas, support, provenance de chaque couche).
- Version 100 % NIfTI à côté (`to_nifti`/`from_nifti`, équivalente) : `tissue.nii.gz`, `versions/<ref>.nii.gz`
  (l'ancre), `versions/<nom>.nii.gz` (versions assemblées), `layers/<couche>.nii.gz` (0 hors support) ; LUT
  FreeSurfer (`.lut.txt`) et table (`.tsv`) à côté de chaque volume, limitées aux labels présents.

```python
from layered import LayeredLabels
ll = LayeredLabels(carte_AssN, affine)                           # l'ancre ; ll.socle = vue tissu
ll.add_layer("GM_FastSurfer", vol_dkt, "FS_DKT", ["GM"], {"method": "..."})
ll.add_layer("WM_FastSurfer", vol_wm, "aseg", ["WM"])
vol, atlas = ll.assemble(["GM_FastSurfer", "WM_FastSurfer"])     # une version ; assemble() = l'ancre
ll.crosstab("HypoThal_HypVINN")                                  # tableau croisé avec l'ancre, sur le support
ll.concordance("GM_FastSurfer")                                  # part compatible avec AssN dans l'arbre
out = transform(tio.Subject(**ll.to_tio()))                      # transformation spatiale (volume des lignes)
vol, atlas = ll.version_from_tio(out, ["GM_FastSurfer"])         # une version relue (quelques s par tête)
new = ll.from_tio(out)                                           # tout le LayeredLabels relu
ll.save(d); LayeredLabels.load(d); ll.to_nifti(d2, {"FS": [...]}); LayeredLabels.from_nifti(d2)
```

Transformations spatiales : un seul volume est transformé, celui des numéros de ligne (0 hors tête), au plus proche
voisin ; l'ancre (donc le tissu) se lit dans le numéro de ligne, et chaque version voulue est relue par un seul accès
indexé (`gather` : version dépliée dans l'ordre des lignes, `lut[rows]`). Pas d'interpolation possible : c'est aussi
ce qui garde toutes les couches d'un voxel dans le même tissu (le lissage se fait ensuite, à la descente vers la
résolution de travail, sur les versions assemblées). Dans TorchIO, les lignes passent en deux canaux de 12 bits
(TorchIO interpole en float32, exact seulement jusqu'à 2^24 ; la tête fait 332 M voxels à 0,25 mm). Ce volume ne doit
subir aucune transformation qui change les valeurs (OneHot, RemapLabels…). Coût mesuré en v0.2 (Svas_03 entier,
CPU) : transformation 22 s, tissu + 3 versions relus en 16 s, pic 27 Go (dans TorchIO) ; transformer directement 3
versions NIfTI : 85 s, pic 15 Go.

Classer une couche dans un tissu : `View.resolve(atlas, rules_of=...)` applique les règles d'un autre atlas (la
référence) à un atlas que la vue ne connaît pas ; `label_tissue` essaie l'atlas lui-même, puis la référence, puis les
autres.

## Usage

```python
from ontology import Ontology, Atlas, View, compare
o = Ontology()
o.path("ZI")                      # 'CCR/Head/Br/F/FGM/Die/THM/VTH/ZI'
a = Atlas("AssN", o)
a.select("THM", side="R")         # valeurs de voxel du thalamus droit (noyaux compris)
m = a.mask(vol, "THM", exclude=["ZI"])
t = View.load("tissueSynth").apply(vol, a)   # volume remappé
compare(a, Atlas("Allen", o))     # par structure : =, subdivise, regroupe, absent
```

Svas_03 (0,25 mm, 720 M voxels) : un masque 2,5 s, un remappage 4,6 s.

Tests : `cd ontology && env -u PYTHONPATH ~/venvs/synth/bin/python -m pytest -q -p no:sugar --no-cov test_ontology.py`
(les CSV larges sont lus dans `$SYNTHGEN_LEGACY_LABELS`, par défaut `data/labelAllen_v1_full`).
