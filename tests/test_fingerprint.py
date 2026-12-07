import json

import numpy as np
import pytest

import fingerprint as fp
from fingerprint import (FingerprintError, explanation_hash, load_explanation,
                         model_hash, save_explanation, update_hash, fingerprint_file)


def fixed_params():
    """Poids deterministes SANS aleatoire (W 61x6, b 6)."""
    W = (np.arange(61 * 6, dtype=np.float64).reshape(61, 6) - 180.0) / 100.0
    b = np.array([0.1, -0.2, 0.3, -0.4, 0.5, -0.6], dtype=np.float64)
    return {"W": W, "b": b}


GOLDEN_MODEL = "c64c9e9e2ee18ae2fa24a445e60933d71a39139478a26d3e90f527b7551d6a91"
GOLDEN_UPDATE = "b22d171b0c32e2627a5d4df6c7e5d201f9610ac0aa529278dbbc8ade8fd9cd5d"
GOLDEN_EXPL = "48da2e8834a9f1a76ca1c260b252746e51e63f7b42eaec716648e9b056ad62c6"


# --- 1. meme empreinte, meme sur une autre machine (valeurs ecrites en dur)
def test_golden_hashes():
    p = fixed_params()
    assert model_hash(p) == GOLDEN_MODEL
    assert update_hash(p) == GOLDEN_UPDATE
    assert explanation_hash("Facteurs : ANA \u00e9lev\u00e9") == GOLDEN_EXPL


def test_same_hash_twice():
    assert model_hash(fixed_params()) == model_hash(fixed_params())


# --- 2. ordre des parametres
def test_parameter_order_irrelevant():
    p = fixed_params()
    assert model_hash(p) == model_hash({"b": p["b"], "W": p["W"]})


# --- 3. disposition memoire
def test_memory_layout_irrelevant():
    p = fixed_params()
    q = {"W": np.asfortranarray(p["W"]), "b": p["b"]}
    assert model_hash(p) == model_hash(q)


def test_shape_is_part_of_hash():
    p = fixed_params()
    q = {"W": p["W"].reshape(6, 61), "b": p["b"]}
    assert model_hash(p) != model_hash(q)


# --- 4. NaN / inf / -0.0
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_rejected(bad):
    p = fixed_params(); p["W"][3, 2] = bad
    with pytest.raises(FingerprintError):
        model_hash(p)


def test_negative_zero_normalized_and_input_untouched():
    p = fixed_params(); p["b"][0] = 0.0
    q = fixed_params(); q["b"][0] = -0.0
    before = q["b"].tobytes()
    assert model_hash(p) == model_hash(q)
    assert q["b"].tobytes() == before           # les poids de l'appelant ne sont pas modifies


# --- 5. un bit modifie
@pytest.mark.parametrize("bit", [0, 17, 52, 63])
def test_single_bit_flip_changes_hash(bit):
    p, q = fixed_params(), fixed_params()
    q["W"].view(np.uint64)[10, 3] ^= np.uint64(1) << np.uint64(bit)
    assert np.isfinite(q["W"]).all()
    assert model_hash(p) != model_hash(q)


# --- 6. types stricts
@pytest.mark.parametrize("dtype", [np.float32, np.int64, np.bool_])
def test_non_float64_rejected(dtype):
    p = fixed_params(); p["b"] = p["b"].astype(dtype)
    with pytest.raises(FingerprintError):
        model_hash(p)


def test_error_catchable_as_value_or_type_error():
    p = fixed_params(); p["b"] = p["b"].astype(np.float32)
    with pytest.raises(ValueError):
        model_hash(p)
    with pytest.raises(TypeError):
        model_hash(p)


# --- 7. separation model / update
def test_kinds_are_separated():
    p = fixed_params()
    assert model_hash(p) != update_hash(p)


def test_invalid_kind_rejected():
    with pytest.raises(FingerprintError):
        fp._canonical_bytes(fixed_params(), "autre")


# --- 8. JSON canonique
def test_header_keys_sorted():
    raw = fp._canonical_bytes(fixed_params(), "model")
    start = raw.index(b"[{")
    end = raw.index(b"}]") + 2
    text = raw[start:end].decode("ascii")
    entry = text[: text.index("}") + 1]
    assert entry.index('"name"') < entry.index('"shape"') < entry.index('"type"')
    json.loads(text)                             # JSON valide


# --- 9. valeurs, pas octets de fichier
def test_hash_is_on_values_not_file_bytes(tmp_path):
    p = fixed_params()
    f1, f2 = tmp_path / "a.npz", tmp_path / "b.npz"
    np.savez(f1, **p)
    np.savez_compressed(f2, **p)
    assert f1.read_bytes() != f2.read_bytes()    # fichiers differents...
    with np.load(f1) as a, np.load(f2) as b:     # ...memes valeurs
        assert update_hash(dict(a)) == update_hash(dict(b)) == update_hash(p)


# --- 10. explication
def test_explanation_nfc_equivalence():
    assert explanation_hash("caf\u00e9") == explanation_hash("cafe\u0301")


def test_explanation_real_edits_detected():
    base = explanation_hash("ANA \u00e9lev\u00e9")
    assert base != explanation_hash("ANA \u00e9lev\u00e9 ")
    assert base != explanation_hash("ana \u00e9lev\u00e9")
    assert explanation_hash("a\nb") != explanation_hash("a\r\nb")


def test_explanation_file_roundtrip_exact(tmp_path):
    text = "ANA \u00e9lev\u00e9\nFacteur 2\n"
    f = tmp_path / "expl.txt"
    save_explanation(f, text)
    assert f.read_bytes() == text.encode("utf-8")   # aucun \r\n ajoute
    assert explanation_hash(load_explanation(f)) == explanation_hash(text)


def test_explanation_must_be_str():
    with pytest.raises(FingerprintError):
        explanation_hash(b"bytes")
        
def test_fingerprint_file_matches_values(tmp_path):
    p = fixed_params()
    f = tmp_path / "u.npz"
    np.savez(f, **p)
    assert fingerprint_file(f, "update") == update_hash(p)