# synthgen

Génération d'IRM synthétiques à partir de cartes de labels 3D (avec anomalies : tumeur, MS...).

Reprise de [Synthetic-mri-generator](https://github.com/romainVala/Synthetic-mri-generator),
copié depuis la branche `claude/graph-contrast` (commit e8d9dd1) : `generate.py`, `transforms_class/`, `utils/`, `testsuite/`.
Même architecture ; les nouvelles transforms iront dans `torchio_transform/`.

## Environnement local (LE56)

```
env -u PYTHONPATH ~/synthgen/.venv/bin/python generate.py -o <out> -d <dataset> -c <config.ini> -a <anomalie> -z <nb_contrast>
env -u PYTHONPATH ~/synthgen/.venv/bin/python -m pytest -o addopts="" testsuite
```
`env -u PYTHONPATH` évite d'importer le fork torchio de /network.
