"""Tests du format socle tissu + domaines + couches, sur un petit fantôme (sans données)."""
import numpy as np
import pytest

from layered import LayeredLabels, label_tissue
from ontology import Atlas, Ontology, View

# valeurs AssN
CSF, WM, CC, MFG, PrCG, PoCG, HIP, THM, PU = 1, 153, 157, 77, 115, 109, 303, 239, 279
GM_LABELS = [MFG, PrCG, PoCG, HIP]
# valeurs des atlas de couches
DKT_MFG, DKT_PRE, DKT_POST, FS_HIP = 2003, 2024, 2022, 53  # rh : R
ASEG_PUT, CC_POST, CC_ANT = 51, 251, 255


@pytest.fixture(scope="module")
def onto():
    return Ontology()


def phantom(shape=(24, 22, 20), seed=0):
    rng = np.random.default_rng(seed)
    s = np.full(shape, CSF, np.int16)
    s[2:-2, 2:-2, 2:-2] = WM
    s[2:-2, 2:-2, 2:5] = rng.choice(GM_LABELS, size=(shape[0] - 4, shape[1] - 4, 3))
    s[8:14, 8:12, 8:12] = THM
    s[14:18, 8:12, 8:12] = PU
    s[10:14, 14:16, 6:14] = CC
    return s


def dkt_from(full):
    """Une couche « DKT » qui recouvre exactement la GM, découpée autrement que la référence."""
    gm = np.isin(full, GM_LABELS)
    out = np.zeros(full.shape, np.int16)
    x = np.arange(full.shape[0])[:, None, None] + 0 * full
    out[gm & (x < 9)] = DKT_MFG
    out[gm & (x >= 9) & (x < 15)] = DKT_PRE
    out[gm & (x >= 15)] = DKT_POST
    out[full == HIP] = FS_HIP
    return out


def cc_from(full):
    """Couche partielle de la WM : deux segments du corps calleux, plus étroits que le label CC de la référence."""
    out = np.zeros(full.shape, np.int16)
    out[10:12, 14:16, 9:11] = CC_POST
    out[12:14, 14:16, 9:11] = CC_ANT
    return out


@pytest.fixture
def full():
    return phantom()


@pytest.fixture
def ll(onto, full):
    ll = LayeredLabels.from_detailed(full, np.diag([0.25, 0.25, 0.25, 1]), ontology=onto)
    ll.add_layer("GM", "DKT", dkt_from(full), "FS_DKT", {"source": "test"})
    ll.add_layer("WM", "CC_FS", cc_from(full), "aseg", partial=True)
    return ll


def test_socle_is_tissue_and_reference_is_every_domain(ll, full):
    assert set(ll.domains) >= {"GM", "WM", "CSF", "Thal", "Striatum"}
    assert ll.domains["WM"].n_voxels == int(np.isin(full, [WM, CC]).sum())  # CC = WM dans le socle
    assert all("AssN" in d.layers for d in ll.domains.values())
    vol, atlas = ll.assemble()
    assert np.array_equal(vol, full)  # la version de référence = la carte détaillée, mêmes numéros
    assert atlas.by_index[CC].name == "R_corpus_callosum"


def test_table_and_volumes(ll, full):
    t, names = ll.table("GM")
    assert names == ["AssN", "DKT"] and t.shape == (int(np.isin(full, GM_LABELS).sum()), 2)
    assert np.array_equal(ll.layer_volume("GM", "DKT"), dkt_from(full))
    assert np.array_equal(ll.layer_volume("WM", "CC_FS"), cc_from(full))  # partielle : 0 ailleurs
    fb = ll.layer_volume("WM", "CC_FS", fallback=True)
    rest = ll.domain_mask("WM") & (cc_from(full) == 0)
    assert np.array_equal(fb[rest], full[rest])


def test_layer_checks(ll, full):
    bad = dkt_from(full)
    bad[0, 0, 0] = DKT_MFG  # hors domaine
    with pytest.raises(ValueError, match="hors du domaine"):
        ll.add_layer("GM", "x", bad, "FS_DKT")
    bad = dkt_from(full)
    bad[tuple(np.argwhere(np.isin(full, GM_LABELS))[0])] = 0
    with pytest.raises(ValueError, match="sans label"):
        ll.add_layer("GM", "x", bad, "FS_DKT")
    with pytest.raises(ValueError, match="absentes de l'atlas"):
        ll.add_layer("GM", "x", np.where(ll.domain_mask("GM"), 9999, 0), "FS_DKT")
    with pytest.raises(ValueError, match="autre tissu"):  # putamen dans le thalamus
        ll.add_layer("Thal", "x", np.where(ll.domain_mask("Thal"), ASEG_PUT, 0), "aseg")


def test_assemble_versions(ll, full):
    vol, atlas = ll.assemble({"GM": "DKT", "WM": "CC_FS"})
    gm, cc = np.isin(full, GM_LABELS), cc_from(full) > 0
    assert np.array_equal(vol[~gm & ~cc], full[~gm & ~cc])
    assert {atlas.by_index[int(v)].name for v in np.unique(vol[gm])} == {
        "DKT:ctx-rh-caudalmiddlefrontal", "DKT:ctx-rh-precentral", "DKT:ctx-rh-postcentral", "DKT:Right-Hippocampus"}
    assert {atlas.by_index[int(v)].name for v in np.unique(vol[cc])} == {"CC_FS:CC_Posterior", "CC_FS:CC_Anterior"}
    # numérotation commune : les mêmes labels ont le même numéro dans toutes les versions
    vol2, atlas2 = ll.assemble({"GM": "DKT"})
    assert [l.index for l in atlas2.labels] == [l.index for l in atlas.labels]
    assert np.array_equal(vol2[gm], vol[gm])


def test_ontology_checks(ll):
    assert ll.concordance("GM", "AssN")["compatible"] == 1
    c = ll.concordance("GM", "DKT")
    assert 0 < c["compatible"] < 1 and c["incompatible_pairs"]
    cc = ll.concordance("WM", "CC_FS")  # segments FS sous le corps calleux AssN
    assert cc["compatible"] == 1 and cc["n_voxels"] == 16
    x = ll.crosstab("WM", "CC_FS", "AssN")
    assert x[0][:2] == ("-", "R_WM")


@pytest.mark.parametrize("fn", [lambda v: np.flip(v, 0).copy(), lambda v: np.roll(v, (3, -2, 1), (0, 1, 2)),
                                lambda v: np.ascontiguousarray(v[::2, 1::2, ::2].repeat(2, 0).repeat(2, 1).repeat(2, 2))])
def test_warp_equals_warping_each_version(ll, fn):
    """Transformer les lignes puis relire = transformer chaque version assemblée à part (plus proche voisin)."""
    new = ll.warp(fn)
    assert np.array_equal(new.socle, fn(ll.socle))
    for choice in ({}, {"GM": "DKT"}, {"GM": "DKT", "WM": "CC_FS"}):
        assert np.array_equal(new.assemble(choice)[0], fn(ll.assemble(choice)[0])), choice
        # relecture rapide d'une seule version = la même chose, sans reconstruire les couches
        assert np.array_equal(ll.gather(fn(ll.row_index()), choice)[0], fn(ll.assemble(choice)[0])), choice


def test_gather_and_report(ll):
    rows = ll.row_index()
    assert np.array_equal(ll.gather(rows)[0], ll.assemble()[0])
    assert ll.gather(rows)[1].by_index.keys() == ll.assemble()[1].by_index.keys()
    assert all(r["rows_lost"] == 0 for r in ll.regather(rows).report.values())
    half = rows.copy()
    half[: rows.shape[0] // 2] = 0  # la moitié de la tête sort du champ
    rep = ll.regather(half).report
    lost = sum(r["rows_lost"] for r in rep.values())
    assert lost == np.count_nonzero(rows[: rows.shape[0] // 2])


def test_save_load(ll, tmp_path):
    ll.save(tmp_path / "suj")
    back = LayeredLabels.load(tmp_path / "suj")
    assert np.array_equal(back.socle, ll.socle)
    for dom, d in ll.domains.items():
        for lay, L in d.layers.items():
            assert np.array_equal(back.values(dom, lay, False), L.values)
            assert back.domains[dom].layers[lay].partial == L.partial
            assert back.domains[dom].layers[lay].provenance == L.provenance


def test_nifti_roundtrip_and_luts(ll, tmp_path):
    pytest.importorskip("nibabel")
    import nibabel as nib
    ll.to_nifti(tmp_path / "n", {"FS": {"GM": "DKT", "WM": "CC_FS"}})
    back = LayeredLabels.from_nifti(tmp_path / "n")
    for dom, d in ll.domains.items():
        for lay, L in d.layers.items():
            assert np.array_equal(back.values(dom, lay, False), L.values)
    assert np.array_equal(np.asarray(nib.load(tmp_path / "n/versions/AssN.nii.gz").dataobj), ll.assemble()[0])
    # LUT et tables limitées aux labels présents (+ fond)
    lut = (tmp_path / "n/layers/WM__CC_FS.lut.txt").read_text().splitlines()
    assert [l.split()[1] for l in lut] == ["Unknown", "CC_Posterior", "CC_Anterior"]
    n_ref = len(set(np.unique(ll.assemble()[0]).tolist()) | {0})
    assert len((tmp_path / "n/versions/AssN.lut.txt").read_text().splitlines()) == n_ref


def test_fortran_ordered_input(onto, full, ll):
    f = LayeredLabels.from_detailed(np.asfortranarray(full), ll.affine, ontology=onto)
    f.add_layer("GM", "DKT", np.asfortranarray(dkt_from(full)), "FS_DKT")
    f.add_layer("WM", "CC_FS", np.asfortranarray(cc_from(full)), "aseg", partial=True)
    assert np.array_equal(f.assemble({"GM": "DKT"})[0], ll.assemble({"GM": "DKT"})[0])


def test_rows_channels_roundtrip():
    rows = np.array([0, 1, 4095, 4096, 2 ** 24 + 3, 332_076_236, 2 ** 31 - 1], np.int64).astype(np.int32)
    assert np.array_equal(LayeredLabels.channels_to_rows(LayeredLabels.rows_to_channels(rows)), rows)
    assert LayeredLabels.rows_to_channels(rows).max() < 2 ** 24


def test_torchio_affine(ll):
    tio = pytest.importorskip("torchio")
    import torch
    t = tio.Affine(scales=(1.1, 0.95, 1), degrees=(10, -5, 3), translation=(0.3, 0, -0.2))
    new = ll.from_tio(t(tio.Subject(**ll.to_tio())))
    choice = {"GM": "DKT", "WM": "CC_FS"}
    ref = tio.LabelMap(torch.as_tensor(ll.assemble(choice)[0][None]), affine=ll.affine)
    out = t(tio.Subject(v=ref))["v"].data[0].numpy()
    assert np.array_equal(new.assemble(choice)[0], out)
    assert np.array_equal(ll.version_from_tio(t(tio.Subject(**ll.to_tio())), choice)[0], out)


def test_torchio_large_rows_need_two_channels():
    """Un seul canal perdrait des lignes au-delà de 2^24 (float32) ; deux canaux de 12 bits non."""
    tio = pytest.importorskip("torchio")
    import torch
    rows = np.zeros((32, 32, 32), np.int32)
    rows[8:24, 8:24, 8:24] = 20_000_001 + np.arange(16 ** 3).reshape(16, 16, 16)
    t = tio.Affine(scales=1, degrees=(7, 0, 0), translation=(1, 0, 0))
    ch = t(tio.Subject(r=tio.LabelMap(torch.as_tensor(LayeredLabels.rows_to_channels(rows)))))["r"].data.numpy()
    back = LayeredLabels.channels_to_rows(ch)
    assert np.isin(back[back > 0], rows[rows > 0]).all()


@pytest.mark.parametrize("atlas,tissue", [("FS_DKT", "GM"), ("SIAM_GM_Allen", "GM"), ("CerebNet", "Cereb"),
                                          ("HypVINN", "HypoThal")])
def test_layer_atlases_have_one_tissue(onto, atlas, tissue):
    """Chaque label d'un atlas de couche tombe dans le tissu de son domaine (règles de la référence si besoin)."""
    a = Atlas(atlas, onto)
    t = label_tissue(a, View.load("tissueSynth"), prefer=("AssN",))
    assert {t[l.index] for l in a.labels if l.relation != "none"} == {tissue}
