"""Assemblage : fabrique le registre local branché sur l'agent."""
from ledger.local import DEFAULT_CHAIN, LocalLedger
from anchoring.local_registry import LocalRegistryAdapter


def make_local_registry(chain_path=DEFAULT_CHAIN, members=None):
    """Retourne un adaptateur prêt à être donné à AnchorAgent."""
    ledger = chain_path if isinstance(chain_path, LocalLedger) else LocalLedger(chain_path, members)
    return LocalRegistryAdapter(ledger)

def make_fabric_registry(base_url="http://localhost:3001", run_id=None):
    from anchoring.fabric_registry import FabricRegistryAdapter
    return FabricRegistryAdapter(base_url=base_url, run_id=run_id)


def make_fabric_agent_registry(base_url="http://localhost:3001", run_id=None):
    from anchoring.fabric_registry import FabricAgentAdapter, FabricRegistryAdapter
    return FabricAgentAdapter(FabricRegistryAdapter(base_url=base_url, run_id=run_id))
