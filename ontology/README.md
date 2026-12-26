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
| `migration/` | scripts qui ont produit les tables à partir des CSV actuels (à ne relancer que pour refaire la migration) |
| `test_ontology.py` | tests, dont : chaque vue redonne exactement la colonne du CSV large |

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
