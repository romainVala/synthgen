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
| `domains.tsv` | domaines du format socle + couches : `domain, view, class, within, note` |
| `layered.py` | `LayeredLabels` : socle + domaines + couches (plusieurs parcellations d'un même tissu) |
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

## Parcellations multiples : socle + domaines + couches (`layered.py`)

Une vue regroupe des labels (elle se calcule à partir du volume) ; une parcellation découpe autrement un même tissu
(elle ne se calcule pas : il lui faut ses propres données). Format :

- **socle** : la carte complète (atlas AssN). Elle seule décide du tissu de chaque voxel.
- **domaine** (`domains.tsv`) : les voxels du socle d'un seul tissu (une classe de `tissueSynth`), restreints au
  besoin à un sous-arbre (`CC` = WM sous `cc`). GM = cortex + hippocampe + amygdale. Deux domaines ne se recouvrent
  jamais (vérifié).
- **couche** : une parcellation d'un domaine, qui donne un label à chaque voxel du domaine et à aucun autre (vérifié) :
  la frontière du tissu ne dépend jamais d'un atlas. Chaque couche a son atlas (`tables/atlas_<atlas>.tsv`, numérotation
  du logiciel d'origine) et sa provenance.
- Stockage : par domaine, une table « une ligne par voxel du domaine (ordre C), une colonne par couche » (`<domaine>.npz`)
  + `manifest.json` (socle, définitions, atlas et provenance de chaque couche). Le vecteur d'un voxel = sa ligne :
  ajouter une parcellation ajoute une colonne à un domaine, sans rien changer ailleurs (≈ table attributaire d'un raster).

```python
from layered import LayeredLabels
ll = LayeredLabels(socle, affine, "AssN")
ll.add_layer("GM", "DKT_FastSurfer", vol_dkt, "FS_DKT", {"method": "..."})   # contrôle : exactement le domaine
t, cols = ll.table("GM")                      # (n_voxels_GM, n_couches)
v = ll.layer_volume("GM", "Allen_SIAM")       # une couche en 3D
vol, atlas = ll.assemble({"GM": "DKT_FastSurfer", "Cereb": "CerebNet"})  # un volume 3D + son atlas combiné
ll.tissue_check("Striatum", "aseg_FastSurfer")  # labels de la couche d'un autre tissu (via tissueSynth)
ll.concordance("GM", "DKT_FastSurfer")          # part des voxels où couche et socle sont compatibles dans l'arbre
new = ll.warp(fn)                              # fn : transformation au plus proche voisin
s = tio.Subject(**ll.to_tio()); new = ll.from_tio(transform(s))
ll.save(dossier, socle_path=...); LayeredLabels.load(dossier)
```

Transformations spatiales : on transforme le socle et un volume « numéro de ligne » (0 hors domaine) avec le même
plus proche voisin, puis chaque couche est relue dans sa table : le coût ne dépend pas du nombre de couches. Dans
TorchIO, les lignes passent en deux canaux de 12 bits (TorchIO interpole en float32, exact seulement jusqu'à 2^24 ;
le domaine GM fait 27 M voxels à 0,25 mm). Le volume des lignes ne doit subir ni transformation qui change les
valeurs (OneHot, RemapLabels...) ni rééchantillonnage autre qu'au plus proche voisin. Pour une cible à plus basse
résolution (volumes partiels), assembler d'abord (`assemble`) puis rééchantillonner.

Classer une couche dans un tissu : `View.resolve(atlas, rules_of=...)` applique les règles d'un autre atlas (celles du
socle) à un atlas que la vue ne connaît pas ; `label_tissue` essaie l'atlas lui-même, puis le socle, puis les autres.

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
