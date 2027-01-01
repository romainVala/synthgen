"""Tests du format ancre + couches à support (v0.3), sur un petit fantôme (sans données)."""
import numpy as np
import pytest

from layered import LayeredLabels, label_tissue
from ontology import Atlas, Ontology, View

# valeurs AssN
CSF, WM, CC, MFG, PrCG, PoCG, HIP, THM, PU = 1, 153, 157, 77, 115, 109, 303, 239, 279
GM_LABELS = [MFG, PrCG, PoCG, HIP]
# valeurs des atlas de couches
DKT_MFG, DKT_PRE, DKT_POST, FS_HIP = 2003, 2024, 2022, 53  # rh : R
ASEG_PUT, CC_POST, CC_ANT, ASEG_RWM, FS_CTX = 51, 251, 255, 41, 42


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


def wm_fs_from(full):
    """Couche complète de la WM (style FastSurfer) : WM droite partout, deux segments du corps calleux plus étroits
    que le label CC de la référence."""
    wm = np.isin(full, [WM, CC])
    out = np.where(wm, ASEG_RWM, 0).astype(np.int16)
    out[10:12, 14:16, 9:11] = CC_POST
    out[12:14, 14:16, 9:11] = CC_ANT
    return out


@pytest.fixture
def full():
    return phantom()


@pytest.fixture
def ll(onto, full):
    ll = LayeredLabels(full, np.diag([0.25, 0.25, 0.25, 1]), ontology=onto)
    ll.add_layer("DKT", dkt_from(full), "FS_DKT", "GM", {"source": "test"})
    ll.add_layer("WM_FS", wm_fs_from(full), "aseg", ["WM"])
    return ll


def test_anchor_tissue_and_support(ll, full):
    assert ll.n_voxels == full.size  # pas de fond dans le fantôme
    vol, atlas = ll.assemble()
    assert np.array_equal(vol, full)  # l'ancre, mêmes numéros
    assert atlas.by_index[CC].name == "R_corpus_callosum"
    t = ll.tissue
    assert np.array_equal(ll.socle == t.by_name["WM"].index, np.isin(full, [WM, CC]))  # CC = WM
    assert np.array_equal(ll.support_mask("DKT"), np.isin(full, GM_LABELS))  # hippocampe dans la GM
    assert ll.support_mask(["R_corpus_callosum"]).sum() == (full == CC).sum()
    assert ll.support_mask(["GM", "WM"]).sum() == np.isin(full, GM_LABELS + [WM, CC]).sum()


def test_layer_volumes(ll, full):
    assert np.array_equal(ll.layer_volume("DKT"), dkt_from(full))
    assert np.array_equal(ll.layer_volume("WM_FS"), wm_fs_from(full))
    assert len(ll.values("WM_FS")) == np.isin(full, [WM, CC]).sum()


def test_layer_checks(ll, full):
    bad = dkt_from(full)
    bad[0, 0, 0] = DKT_MFG  # hors support
    with pytest.raises(ValueError, match="hors du support"):
        ll.add_layer("x", bad, "FS_DKT", "GM")
    bad = dkt_from(full)
    bad[tuple(np.argwhere(np.isin(full, GM_LABELS))[0])] = 0  # trou : les couches sont complètes
    with pytest.raises(ValueError, match="sans label"):
        ll.add_layer("x", bad, "FS_DKT", "GM")
    with pytest.raises(ValueError, match="absentes de l'atlas"):
        ll.add_layer("x", np.where(ll.support_mask(["GM"]), 9999, 0), "FS_DKT", "GM")
    with pytest.raises(ValueError, match="autre tissu"):  # putamen dans le thalamus
        ll.add_layer("x", np.where(ll.support_mask(["Thal"]), ASEG_PUT, 0), "aseg", "Thal")
    # support de plusieurs tissus : un label de SB peut couvrir le thalamus (l'ancre décide du tissu)…
    ll.add_layer("x", np.where(ll.support_mask(["WM", "Thal"]), ASEG_RWM, 0), "aseg", ["WM", "Thal"])
    del ll.layers["x"]
    with pytest.raises(ValueError, match="autre tissu"):  # … mais pas un label d'un tissu hors du support
        ll.add_layer("x", np.where(ll.support_mask(["WM", "Thal"]), ASEG_PUT, 0), "aseg", ["WM", "Thal"])
    with pytest.raises(ValueError, match="ni un tissu"):
        ll.add_layer("x", dkt_from(full), "FS_DKT", "cortex")
    with pytest.raises(ValueError, match="réservé"):
        ll.add_layer("AssN", dkt_from(full), "FS_DKT", "GM")


def test_overlapping_supports(ll, full):
    """Supports qui se chevauchent : une couche GM + WM (lobes) à côté de DKT (GM) ; la version suit l'ordre."""
    gmwm = np.isin(full, GM_LABELS + [WM, CC])
    lobes = np.where(gmwm, ASEG_RWM, 0).astype(np.int16)
    lobes[np.isin(full, GM_LABELS)] = FS_CTX
    ll.add_layer("lobes", lobes, "aseg", ["GM", "WM"])
    a, atlas = ll.assemble(["lobes", "DKT"])
    b, _ = ll.assemble(["DKT", "lobes"])
    gm = np.isin(full, GM_LABELS)
    assert np.array_equal(a[gm], ll.assemble(["DKT"])[0][gm])  # DKT en dernier gagne sur la GM
    assert {atlas.by_index[int(v)].name for v in np.unique(b[gm])} == {"lobes:Right-Cerebral-Cortex"}


def test_assemble_versions(ll, full):
    vol, atlas = ll.assemble(["DKT", "WM_FS"])
    gm, wm = np.isin(full, GM_LABELS), np.isin(full, [WM, CC])
    assert np.array_equal(vol[~gm & ~wm], full[~gm & ~wm])
    assert {atlas.by_index[int(v)].name for v in np.unique(vol[gm])} == {
        "DKT:ctx-rh-caudalmiddlefrontal", "DKT:ctx-rh-precentral", "DKT:ctx-rh-postcentral", "DKT:Right-Hippocampus"}
    assert {atlas.by_index[int(v)].name for v in np.unique(vol[wm])} == {
        "WM_FS:Right-Cerebral-White-Matter", "WM_FS:CC_Posterior", "WM_FS:CC_Anterior"}
    # numérotation commune : les mêmes labels ont le même numéro dans toutes les versions
    vol2, atlas2 = ll.assemble(["DKT"])
    assert [l.index for l in atlas2.labels] == [l.index for l in atlas.labels]
    assert np.array_equal(vol2[gm], vol[gm])


def test_ontology_checks(ll):
    assert ll.concordance("AssN")["compatible"] == 1
    c = ll.concordance("DKT")
    assert 0 < c["compatible"] < 1 and c["incompatible_pairs"]
    x = ll.crosstab("WM_FS")  # sur le support de la couche (WM), contre l'ancre
    assert sum(n for *_, n in x) == len(ll.values("WM_FS"))
    assert ("CC_Posterior", "R_corpus_callosum", 8) in x
    assert ll.crosstab("DKT", "WM_FS") == []  # supports disjoints


@pytest.mark.parametrize("fn", [lambda v: np.flip(v, 0).copy(), lambda v: np.roll(v, (3, -2, 1), (0, 1, 2)),
                                lambda v: np.ascontiguousarray(v[::2, 1::2, ::2].repeat(2, 0).repeat(2, 1).repeat(2, 2))])
def test_warp_equals_warping_each_version(ll, fn):
    """Transformer les lignes puis relire = transformer chaque version assemblée à part (plus proche voisin)."""
    new = ll.warp(fn)
    assert np.array_equal(new.anchor, fn(ll.anchor))
    assert np.array_equal(new.socle, fn(ll.socle))
    assert np.array_equal(ll.socle_from_rows(fn(ll.row_index())), fn(ll.socle))
    for layers in ([], ["DKT"], ["DKT", "WM_FS"]):
        assert np.array_equal(new.assemble(layers)[0], fn(ll.assemble(layers)[0])), layers
        assert np.array_equal(ll.gather(fn(ll.row_index()), layers)[0], fn(ll.assemble(layers)[0])), layers


def test_gather_and_report(ll):
    rows = ll.row_index()
    assert np.array_equal(ll.gather(rows)[0], ll.assemble()[0])
    assert ll.regather(rows).report["rows_lost"] == 0
    half = rows.copy()
    half[: rows.shape[0] // 2] = 0  # la moitié de la tête sort du champ
    assert ll.regather(half).report["rows_lost"] == np.count_nonzero(rows[: rows.shape[0] // 2])


def test_save_load(ll, tmp_path):
    ll.save(tmp_path / "suj")
    back = LayeredLabels.load(tmp_path / "suj")
    assert np.array_equal(back.anchor, ll.anchor)
    for lay, L in ll.layers.items():
        assert np.array_equal(back.values(lay), L.values)
        assert back.layers[lay].support == L.support and back.layers[lay].provenance == L.provenance


def test_nifti_roundtrip_and_luts(ll, tmp_path):
    pytest.importorskip("nibabel")
    import nibabel as nib
    ll.to_nifti(tmp_path / "n", {"FS": ["DKT", "WM_FS"]})
    back = LayeredLabels.from_nifti(tmp_path / "n")
    for lay, L in ll.layers.items():
        assert np.array_equal(back.values(lay), L.values)
    assert np.array_equal(np.asarray(nib.load(tmp_path / "n/versions/AssN.nii.gz").dataobj), ll.anchor)
    assert np.array_equal(np.asarray(nib.load(tmp_path / "n/versions/FS.nii.gz").dataobj), ll.assemble(["DKT", "WM_FS"])[0])
    lut = (tmp_path / "n/layers/WM_FS.lut.txt").read_text().splitlines()  # labels présents (+ fond)
    assert [l.split()[1] for l in lut] == ["Unknown", "Right-Cerebral-White-Matter", "CC_Posterior", "CC_Anterior"]


def test_fortran_ordered_input(onto, full, ll):
    f = LayeredLabels(np.asfortranarray(full), ll.affine, ontology=onto)
    f.add_layer("DKT", np.asfortranarray(dkt_from(full)), "FS_DKT", "GM")
    f.add_layer("WM_FS", np.asfortranarray(wm_fs_from(full)), "aseg", "WM")
    assert np.array_equal(f.assemble(["DKT", "WM_FS"])[0], ll.assemble(["DKT", "WM_FS"])[0])


def test_rows_channels_roundtrip():
    rows = np.array([0, 1, 4095, 4096, 2 ** 24 + 3, 332_076_236, 2 ** 31 - 1], np.int64).astype(np.int32)
    assert np.array_equal(LayeredLabels.channels_to_rows(LayeredLabels.rows_to_channels(rows)), rows)
    assert LayeredLabels.rows_to_channels(rows).max() < 2 ** 24


def test_torchio_affine(ll):
    tio = pytest.importorskip("torchio")
    import torch
    t = tio.Affine(scales=(1.1, 0.95, 1), degrees=(10, -5, 3), translation=(0.3, 0, -0.2))
    out_rows = t(tio.Subject(**ll.to_tio()))
    layers = ["DKT", "WM_FS"]
    ref = tio.LabelMap(torch.as_tensor(ll.assemble(layers)[0][None]), affine=ll.affine)
    out = t(tio.Subject(v=ref))["v"].data[0].numpy()
    assert np.array_equal(ll.from_tio(out_rows).assemble(layers)[0], out)
    assert np.array_equal(ll.version_from_tio(out_rows, layers)[0], out)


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
    """Chaque label d'un atlas de couche tombe dans le tissu de son support (règles de la référence si besoin)."""
    a = Atlas(atlas, onto)
    t = label_tissue(a, View.load("tissueSynth"), prefer=("AssN",))
    assert {t[l.index] for l in a.labels if l.relation != "none"} == {tissue}
