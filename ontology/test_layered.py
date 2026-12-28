"""Tests du format socle + domaines + couches, sur un petit fantôme (sans données)."""
import numpy as np
import pytest

from layered import LayeredLabels, domain_lut, load_domain_defs
from ontology import Atlas, Ontology

# valeurs AssN
CSF, WM, CC, MFG, PrCG, PoCG, HIP, THM, PU = 1, 153, 157, 77, 115, 109, 303, 239, 279
# valeurs des atlas de couches
DKT_MFG, DKT_PRE, DKT_POST, FS_HIP = 2003, 2024, 2022, 53  # rh : R
ASEG_THAL, ASEG_PUT = 49, 51


@pytest.fixture(scope="module")
def onto():
    return Ontology()


def phantom(shape=(24, 22, 20), seed=0):
    rng = np.random.default_rng(seed)
    s = np.full(shape, CSF, np.int16)
    s[2:-2, 2:-2, 2:-2] = WM
    s[2:-2, 2:-2, 2:5] = rng.choice([MFG, PrCG, PoCG, HIP], size=(shape[0] - 4, shape[1] - 4, 3))
    s[8:14, 8:12, 8:12] = THM
    s[14:18, 8:12, 8:12] = PU
    s[10:14, 14:16, 6:14] = CC
    return s


def dkt_from(socle):
    """Une couche « DKT » qui recouvre exactement la GM, découpée autrement que le socle."""
    gm = np.isin(socle, [MFG, PrCG, PoCG, HIP])
    out = np.zeros(socle.shape, np.int16)
    x = np.arange(socle.shape[0])[:, None, None] + 0 * socle
    out[gm & (x < 9)] = DKT_MFG
    out[gm & (x >= 9) & (x < 15)] = DKT_PRE
    out[gm & (x >= 15)] = DKT_POST
    out[socle == HIP] = FS_HIP
    return out


@pytest.fixture
def ll(onto):
    s = phantom()
    ll = LayeredLabels(s, np.diag([0.25, 0.25, 0.25, 1]), Atlas("AssN", onto))
    ll.add_layer("GM", "DKT", dkt_from(s), "FS_DKT", {"source": "test"})
    gm = ll.domain_mask("GM")
    ll.add_layer("GM", "copie", np.where(gm, s, 0), "AssN")
    deep = np.where(s == THM, ASEG_THAL, np.where(s == PU, ASEG_PUT, 0))
    ll.add_layer("Thal", "aseg", np.where(s == THM, deep, 0), "aseg")
    ll.add_layer("Striatum", "aseg", np.where(s == PU, deep, 0), "aseg")
    return ll


def test_domains_are_disjoint_and_one_tissue(onto):
    a = Atlas("AssN", onto)
    lut = domain_lut(load_domain_defs(), a)
    assert lut[CC] == list(load_domain_defs()).index("CC") + 1  # WM sous cc
    assert lut[WM] == 0 and lut[CSF] == 0
    assert lut[HIP] == lut[MFG]  # hippocampe dans le domaine GM


def test_table_and_volumes(ll):
    s = ll.socle
    t, names = ll.table("GM")
    assert names == ["DKT", "copie"] and t.shape == (int(np.isin(s, [MFG, PrCG, PoCG, HIP]).sum()), 2)
    assert np.array_equal(ll.layer_volume("GM", "copie"), np.where(ll.domain_mask("GM"), s, 0))
    assert np.array_equal(ll.layer_volume("GM", "DKT"), dkt_from(s))


def test_layer_must_match_domain(ll):
    bad = dkt_from(ll.socle)
    bad[0, 0, 0] = DKT_MFG  # hors domaine
    with pytest.raises(ValueError, match="hors du domaine"):
        ll.add_layer("GM", "x", bad, "FS_DKT")
    bad = dkt_from(ll.socle)
    bad[ll.domain_mask("GM").nonzero()[0][0], ll.domain_mask("GM").nonzero()[1][0],
        ll.domain_mask("GM").nonzero()[2][0]] = 0
    with pytest.raises(ValueError, match="sans label"):
        ll.add_layer("GM", "x", bad, "FS_DKT")
    with pytest.raises(ValueError, match="absentes de l'atlas"):
        ll.add_layer("GM", "x", np.where(ll.domain_mask("GM"), 9999, 0), "FS_DKT")


def test_assemble(ll):
    vol, atlas = ll.assemble({"GM": "DKT", "Thal": "aseg"})
    s = ll.socle
    gm = ll.domain_mask("GM")
    assert np.array_equal(vol[~gm & (s != THM)], s[~gm & (s != THM)])
    names = {atlas.by_index[int(v)].name for v in np.unique(vol[gm])}
    assert names == {"DKT:ctx-rh-caudalmiddlefrontal", "DKT:ctx-rh-precentral", "DKT:ctx-rh-postcentral",
                     "DKT:Right-Hippocampus"}
    assert {atlas.by_index[int(v)].name for v in np.unique(vol[s == THM])} == {"aseg:Right-Thalamus-Proper"}
    assert atlas.by_name["DKT:ctx-rh-precentral"].structure == "PrCG"


def test_ontology_checks(ll):
    assert ll.tissue_check("GM", "DKT")["conflicts"] == {}
    assert ll.concordance("GM", "copie")["compatible"] == 1
    c = ll.concordance("GM", "DKT")
    assert 0 < c["compatible"] < 1 and c["incompatible_pairs"]


@pytest.mark.parametrize("fn", [lambda v: np.flip(v, 0).copy(), lambda v: np.roll(v, (3, -2, 1), (0, 1, 2)),
                                lambda v: np.ascontiguousarray(v[::2, 1::2, ::2].repeat(2, 0).repeat(2, 1).repeat(2, 2))])
def test_warp_equals_warping_each_layer(ll, fn):
    """Transformer socle + lignes puis relire = transformer chaque couche à part (plus proche voisin)."""
    new = ll.warp(fn)
    for dom in ("GM", "Thal", "Striatum"):
        for lay in ll.domains[dom].layers:
            assert np.array_equal(new.layer_volume(dom, lay), fn(ll.layer_volume(dom, lay))), (dom, lay)
    assert all(r["mismatch"] == 0 for r in new.report.values())


def test_save_load(ll, tmp_path):
    ll.save(tmp_path / "suj")
    back = LayeredLabels.load(tmp_path / "suj")
    assert np.array_equal(back.socle, ll.socle)
    for dom, d in ll.domains.items():
        for lay, L in d.layers.items():
            assert np.array_equal(back.values(dom, lay), L.values)
            assert back.domains[dom].layers[lay].provenance == L.provenance


def test_rows_channels_roundtrip():
    rows = np.array([0, 1, 4095, 4096, 2 ** 24 + 3, 27_065_044, 2 ** 31 - 1], np.int64).astype(np.int32)
    assert np.array_equal(LayeredLabels.channels_to_rows(LayeredLabels.rows_to_channels(rows)), rows)
    assert LayeredLabels.rows_to_channels(rows).max() < 2 ** 24


def test_torchio_affine(ll):
    tio = pytest.importorskip("torchio")
    import torch
    t = tio.Affine(scales=(1.1, 0.95, 1), degrees=(10, -5, 3), translation=(0.3, 0, -0.2))
    subj = tio.Subject(**ll.to_tio())
    new = ll.from_tio(t(subj))
    ref = tio.Subject(socle=tio.LabelMap(torch.as_tensor(ll.socle[None].astype(np.int32)), affine=ll.affine),
                      dkt=tio.LabelMap(torch.as_tensor(ll.layer_volume("GM", "DKT")[None].astype(np.int32)),
                                       affine=ll.affine))
    out = t(ref)
    assert np.array_equal(new.socle, out["socle"].data[0].numpy())
    assert np.array_equal(new.layer_volume("GM", "DKT"), out["dkt"].data[0].numpy())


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
    """Chaque label d'un atlas de couche tombe dans le tissu de son domaine (règles du socle si besoin)."""
    from layered import label_tissue
    from ontology import View
    a = Atlas(atlas, onto)
    t = label_tissue(a, View.load("tissueSynth"), prefer=("AssN",))
    assert {t[l.index] for l in a.labels if l.relation != "none"} == {tissue}


def test_nifti_roundtrip_and_versions(ll, tmp_path):
    pytest.importorskip("nibabel")
    import nibabel as nib
    ll.to_nifti(tmp_path / "n", {"A": {"GM": "DKT"}, "B": {"GM": "copie", "Thal": "aseg"}})
    back = LayeredLabels.from_nifti(tmp_path / "n")
    for dom, d in ll.domains.items():
        for lay, L in d.layers.items():
            assert np.array_equal(back.values(dom, lay), L.values)
    a = np.asarray(nib.load(tmp_path / "n/versions/A.nii.gz").dataobj)
    assert np.array_equal(a, ll.assemble({"GM": "DKT"})[0])
    # numérotation commune : la même LUT vaut pour toutes les versions
    assert (tmp_path / "n/versions/A.lut.txt").read_text() == (tmp_path / "n/versions/B.lut.txt").read_text()


def test_fortran_ordered_socle(ll):
    """nibabel rend souvent des volumes en ordre Fortran : assemble ne doit pas écrire dans une copie."""
    f = LayeredLabels(np.asfortranarray(ll.socle), ll.affine, ll.atlas)
    f.add_layer("GM", "DKT", dkt_from(ll.socle), "FS_DKT")
    vol, _ = f.assemble({"GM": "DKT"})
    assert np.array_equal(vol, ll.assemble({"GM": "DKT"})[0])
    assert not np.array_equal(vol, ll.socle)
