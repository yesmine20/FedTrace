import pytest

from anchoring.fake_registry import RegistryUnavailable
from anchoring.local_registry import LocalRegistryAdapter
from ledger.local import LedgerError


class SpyLedger:
    """Ledger factice : enregistre les appels, peut lever une exception."""

    def __init__(self):
        self.calls = []
        self.exc = None

    def _do(self, name, record):
        self.calls.append((name, record))
        if self.exc:
            raise self.exc
        return "tx_hash_fake"

    def anchor_contribution(self, r):
        return self._do("contribution", r)

    def anchor_model(self, r):
        return self._do("model", r)

    def anchor_decision(self, r):
        return self._do("decision", r)


@pytest.fixture
def spy():
    return SpyLedger()


@pytest.fixture
def adapter(spy):
    return LocalRegistryAdapter(spy)


def test_contribution_routed_and_record_intact(adapter, spy):
    rec = {"record_type": "contribution", "contribution_id": "r001:c1"}
    assert adapter.anchor("r001:c1", "contribution", rec) == "ok"
    name, passed = spy.calls[0]
    assert name == "contribution"
    assert passed is rec  # record transmis INTACT (même objet)


@pytest.mark.parametrize("key", ["r001", "model:r001"])
def test_model_accepts_both_key_forms(adapter, key):
    rec = {"record_type": "model", "round_id": "r001"}
    assert adapter.anchor(key, "model", rec) == "ok"


def test_decision_routed(adapter, spy):
    rec = {"record_type": "decision", "decision_id": "d1"}
    assert adapter.anchor("d1", "decision", rec) == "ok"
    assert spy.calls[0][0] == "decision"


@pytest.mark.parametrize("kind,key,rec", [
    ("contribution", "x", {"record_type": "model", "contribution_id": "x"}),  # mauvais type
    ("contribution", "autre", {"record_type": "contribution", "contribution_id": "x"}),  # clé différente
    ("model", "r002", {"record_type": "model", "round_id": "r001"}),
    ("decision", "d2", {"record_type": "decision", "decision_id": "d1"}),
    ("inconnu", "k", {"record_type": "contribution"}),
    ("contribution", "k", "pas un dict"),
])
def test_bad_input_rejected_without_touching_ledger(adapter, spy, kind, key, rec):
    assert adapter.anchor(key, kind, rec) == "rejected"
    assert spy.calls == []  # le ledger n'a même pas été appelé


def test_valueerror_is_definitive_rejection(adapter, spy):
    spy.exc = ValueError("signature invalide")
    rec = {"record_type": "contribution", "contribution_id": "c"}
    assert adapter.anchor("c", "contribution", rec) == "rejected"


def test_oserror_is_transient_outage(adapter, spy):
    spy.exc = OSError("disque indisponible")
    rec = {"record_type": "contribution", "contribution_id": "c"}
    with pytest.raises(RegistryUnavailable):
        adapter.anchor("c", "contribution", rec)


def test_unexpected_bug_is_not_swallowed(adapter, spy):
    spy.exc = TypeError("bug")  # ni rejet ni panne : doit remonter
    rec = {"record_type": "contribution", "contribution_id": "c"}
    with pytest.raises(TypeError):
        adapter.anchor("c", "contribution", rec)


# --- Erreurs propres au vrai ledger (LedgerError) -------------------------

def test_record_error_is_definitive_rejection(adapter, spy):
    # erreur de règle métier : pas d'index de bloc -> c'est le record qui est fautif
    spy.exc = LedgerError("Contribution non ancrée")
    rec = {"record_type": "contribution", "contribution_id": "c"}
    assert adapter.anchor("c", "contribution", rec) == "rejected"


def test_chain_corruption_is_not_blamed_on_record(adapter, spy):
    # erreur de chaîne : index de bloc renseigné -> le registre est cassé, pas le record
    spy.exc = LedgerError("block_hash invalide", 7)
    rec = {"record_type": "contribution", "contribution_id": "c"}
    with pytest.raises(RegistryUnavailable):
        adapter.anchor("c", "contribution", rec)


def test_chain_corruption_at_block_zero_is_also_detected(adapter, spy):
    # piège : l'index 0 est "falsy" ; `if exc.bad_block_index:` raterait ce cas
    spy.exc = LedgerError("prev_hash invalide", 0)
    rec = {"record_type": "contribution", "contribution_id": "c"}
    with pytest.raises(RegistryUnavailable):
        adapter.anchor("c", "contribution", rec)