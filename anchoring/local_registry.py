"""Adaptateur entre AnchorAgent et LocalLedger.

L'agent utilise une interface générique :
    anchor(idem_key, kind, record) -> "ok" | "rejected"
    (ou lève RegistryUnavailable si le registre est indisponible)

Le registre local conserve la responsabilité de la validation,
des signatures et de l'idempotence métier.
"""

from anchoring.fake_registry import RegistryUnavailable
from ledger.local import LedgerError


class LocalRegistryAdapter:
    def __init__(self, ledger):
        self.ledger = ledger

    def anchor(self, idem_key, kind, record):
        """Transmet un record intact à la méthode spécialisée du registre."""
        if not isinstance(record, dict):
            return "rejected"

        try:
            if kind == "contribution":
                if record.get("record_type") != "contribution":
                    return "rejected"
                if idem_key != record.get("contribution_id"):
                    return "rejected"
                self.ledger.anchor_contribution(record)

            elif kind == "model":
                if record.get("record_type") != "model":
                    return "rejected"
                round_id = record.get("round_id")
                # "model:r001" : clé de file ; "r001" : clé métier du registre.
                if idem_key not in (round_id, f"model:{round_id}"):
                    return "rejected"
                self.ledger.anchor_model(record)

            elif kind == "decision":
                if record.get("record_type") != "decision":
                    return "rejected"
                if idem_key != record.get("decision_id"):
                    return "rejected"
                self.ledger.anchor_decision(record)

            else:
                return "rejected"

            # LocalLedger retourne le block_hash (identifiant de transaction).
            # Pour l'instant l'agent n'en a pas besoin : "ok" suffit.
            return "ok"

        # ORDRE IMPORTANT : LedgerError hérite de ValueError, donc il doit
        # être attrapé AVANT ValueError, sinon cette branche ne s'exécute jamais.
        except LedgerError as exc:
            if exc.bad_block_index is not None:
                # La chaîne elle-même est invalide : la faute n'est pas celle
                # du record. On ne le déclare pas invalide ; il reste en file.
                raise RegistryUnavailable(
                    f"chaîne invalide au bloc {exc.bad_block_index} : {exc}"
                ) from exc
            # Schéma, signature, rôle, liens, conflit d'idempotence : définitif.
            return "rejected"

        except ValueError:
            return "rejected"

        except OSError as exc:
            # Accès/écriture au stockage : peut être temporaire.
            raise RegistryUnavailable(str(exc)) from exc