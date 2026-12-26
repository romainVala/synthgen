"""Tests du prototype d'ontologie (sans données d'image ; les CSV larges sont optionnels)."""
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ontology import Atlas, Ontology, View, compare, to_legacy

LEGACY = Path(os.environ.get("SYNTHGEN_LEGACY_LABELS", "/home/romain.valabregue/synthgen/data/labelAllen_v1_full"))
VIEWS = [p.stem for p in (Path(__file__).parent / "views").glob("*.tsv") if not p.name.endswith(".classes.tsv")]


@pytest.fixture(scope="module")
def onto():
    return Ontology()


def test_tree_is_consistent(onto):
    roots = [a for a, r in onto.nodes.items() if not r["parent"]]
    assert sorted(roots) == ["CCR", "Patho"]
    assert onto.path("MD").startswith("CCR/Head/Br/")
    assert "THM" in onto.ancestors("MD")
    assert onto.find("ALLEN:10398") == "MD" and onto.find("UBERON:0002739") == "MD"
    assert onto.lowest_common_ancestor(["MD", "Pul"]) == "DTH"


@pytest.mark.parametrize("name", ["AssN", "Allen"])
def test_every_label_has_a_structure(onto, name):
    atlas = Atlas(name, onto)
    for l in atlas.labels:
        assert l.relation == "none" or l.structure in onto.nodes, l


def test_masks(onto):
    atlas = Atlas("AssN", onto)
    thal = atlas.select("THM")
    assert atlas.by_name["R_thalamus"].index in thal and atlas.by_name["R_mediodorsal_nucleus_of_thalamus"].index in thal
    assert set(atlas.select("THM", side="R")) < set(thal)
    no_zi = atlas.select("THM", exclude=["ZI"])
    assert atlas.by_name["R_zona_incerta"].index not in no_zi
    vol = np.array([0, atlas.by_name["R_thalamus"].index, atlas.by_name["L_thalamus"].index])
    assert atlas.mask(vol, "THM", side="R").tolist() == [False, True, False]


@pytest.mark.skipif(not LEGACY.exists(), reason="CSV larges absents")
@pytest.mark.parametrize("name,csv", [("AssN", "labels_AssN.csv"), ("Allen", "labels_Allen.csv")])
@pytest.mark.parametrize("view", VIEWS)
def test_views_reproduce_legacy(onto, name, csv, view):
    d = pd.read_csv(LEGACY / csv)
    col = f"{view}_Name" if f"{view}_Name" in d.columns else view
    if col not in d.columns:
        pytest.skip(f"{col} absent de {csv}")
    v, atlas = View.load(view), Atlas(name, onto)
    res = v.resolve(atlas)
    ci = v.class_index(name) if v.classes else None
    # noms de classe qui ont plusieurs numéros dans le CSV large : incohérence connue, non représentable
    ambiguous = set(d.groupby(col)[view].nunique().loc[lambda x: x > 1].index) if view in d.columns else set()
    for _, r in d.iterrows():
        want = r[col]
        if isinstance(want, float) and math.isnan(want):
            continue
        assert res[int(r["label"])] == want, (r["Name"], want, res[int(r["label"])])
        if ci is not None and view in d.columns and not pd.isna(r[view]) and want not in ambiguous:
            assert ci[want] == int(r[view])


def test_lut_and_legacy_export(onto):
    atlas, v = Atlas("AssN", onto), View.load("tissueSynth")
    lut = v.lut(atlas)
    assert lut[atlas.by_name["R_thalamus"].index] == v.class_index("AssN")["Thal"]
    rows = to_legacy(atlas, [v])
    assert rows[0]["Name"] == "background" and "tissueSynth_Name" in rows[1]


def test_compare(onto):
    rows = {r["structure"]: r for r in compare(Atlas("AssN", onto), Atlas("Allen", onto))}
    assert rows["MD"]["AssN"] == "=" and rows["MD"]["Allen"] == "="
    assert rows["SFG"]["AssN"] == "=" and rows["SFG"]["Allen"] == "="  # NMM : labels « part » posés sur SFG
    assert rows["CgGr"]["AssN"] == "regroupe"  # NMM découpe le cingulum autrement : comparable au niveau CgG
