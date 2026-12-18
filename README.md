# synthgen

Génération d'IRM synthétiques à partir de cartes de labels 3D (avec anomalies : tumeur, MS, AVC, WMH, kyste...).

## Organisation

- `generate.py` : point d'entrée (config `.ini` + pipelines de transforms en JSON).
- `torchio_transform/` : transforms v2 en pur torch (déformations spatiales, anomalies `synthmri`, artefacts d'acquisition `artifacts` : `KSpaceMotion`, mouvement simulé en k-space, CPU/GPU, dépend de `pytorch_finufft` + `finufft` / `cufinufft`), coregistration `registration` : `ElastixCoregister`, algorithme Elastix en PyTorch (copie d'ElastixTorch, CPU/GPU, pur torch).
- `transforms_class/` : label → image (contraste sous contrainte de graphe, contraste des anomalies), intensité Perlin, pipeline.
- `utils/` : logs, fichiers, JSON.
- `run_jobs_with_config/configs/` : configs utilisées (`anomalies_v2/`, `anomaly_contrast/`, `local_test/`).
- `labels/` : tables de labels ; `prototypes/` : planches et bancs d'essai ; `testsuite/` : tests.

## Environnement local (LE56)

```
env -u PYTHONPATH ~/synthgen/.venv/bin/python generate.py -o <out> -d <dataset> -c <config.ini> -a <anomalie> -z <nb_contrast>
env -u PYTHONPATH ~/synthgen/.venv/bin/python -m pytest -o addopts="" testsuite
```
`env -u PYTHONPATH` évite d'importer une autre version de torchio.
