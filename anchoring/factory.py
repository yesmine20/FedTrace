"""Assemblage : fabrique le registre local branché sur l'agent."""
from ledger.local import DEFAULT_CHAIN, LocalLedger
from anchoring.local_registry import LocalRegistryAdapter


def make_local_registry(chain_path=DEFAULT_CHAIN, members=None):
    """Retourne un adaptateur prêt à être donné à AnchorAgent."""
    return LocalRegistryAdapter(LocalLedger(chain_path, members))