"""Registre append-only JSONL du prototype FedTrace (contrat A3)."""
from __future__ import annotations
import hashlib
import json
import os  # CORRECTION : nécessaire pour fsync
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


from jsonschema import Draft202012Validator, FormatChecker

from crypto.members import check_record, load_members


ROOT = Path(__file__).resolve().parents[1]
SCHEMA_DIR = ROOT / "docs" / "schemas"
MEMBERS_FILE = ROOT / "ledger" / "members.json"
DEFAULT_CHAIN = ROOT / "ledger" / "chain.jsonl"
SCHEMA_FILES = {
    "contribution": "contribution.schema.json",
    "model": "model.schema.json",
    "decision": "decision.schema.json",
}
BLOCK_FIELDS = {"index", "prev_hash", "timestamp", "record", "signer", "signature", "block_hash"}


class LedgerError(ValueError):
    """Une écriture ou une chaîne du registre est invalide."""

    def __init__(self, message: str, bad_block_index: int | None = None):
        super().__init__(message)
        self.bad_block_index = bad_block_index


@dataclass(frozen=True)
class ChainVerification:
    """Résultat de verify_chain(); truthy seulement si toute la chaîne est valide."""

    valid: bool
    bad_block_index: int | None = None
    reason: str | None = None

    def __bool__(self) -> bool:
        return self.valid


def _json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _contains(value: Any, needle: str) -> bool:
    if value == needle:
        return True
    if isinstance(value, dict):
        return any(_contains(item, needle) for item in value.values())
    if isinstance(value, list):
        return any(_contains(item, needle) for item in value)
    return False


class LocalLedger:
    """Interface A3 du registre local.

    Les opérations d'ancrage reçoivent un enregistrement signé. Le bloc stocke
    son contenu dans ``record`` et place ``signer`` et ``signature`` au niveau
    supérieur. L'identifiant de transaction retourné est ``block_hash``.
    """

    def __init__(self, path: str | Path = DEFAULT_CHAIN,
                 members: dict | str | Path | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._verified_blocks: list[dict] | None = None
        self._verified_stamp: tuple[int, int, int] | None = None
        if members is None:
            self.members = load_members(MEMBERS_FILE)
        elif isinstance(members, (str, Path)):
            self.members = load_members(members)
        else:
            self.members = members

        self.validators = {}
        for record_type, filename in SCHEMA_FILES.items():
            with (SCHEMA_DIR / filename).open(encoding="utf-8") as stream:
                schema = json.load(stream)
            self.validators[record_type] = Draft202012Validator(
                schema, format_checker=FormatChecker()
            )

    @staticmethod
    def _record_from_block(block: dict) -> dict:
        return {**block["record"], "signer": block["signer"], "signature": block["signature"]}

    @staticmethod
    def _block_hash(fields: dict) -> str:
        return hashlib.sha256(_json_bytes(fields)).hexdigest()

    def _validate_record(self, record: dict) -> None:
        if not isinstance(record, dict):
            raise LedgerError("L'enregistrement doit être un objet JSON.")
        validator = self.validators.get(record.get("record_type"))
        if validator is None:
            raise LedgerError(f"Type d'enregistrement inconnu : {record.get('record_type')!r}.")
        errors = sorted(validator.iter_errors(record), key=lambda error: tuple(map(str, error.path)))
        if errors:
            issue = errors[0]
            where = ".".join(str(part) for part in issue.path) or "record"
            raise LedgerError(f"Schéma invalide ({where}) : {issue.message}")
        ok, reason = check_record(record, record["signature"], self.members)
        if not ok:
            raise LedgerError(f"Signature ou autorisation invalide : {reason}.")

    @staticmethod
    def _first(records: list[dict], record_type: str, field: str, value: Any):
        return next((r for r in records
                     if r.get("record_type") == record_type and r.get(field) == value), None)

    def _validate_links(self, record: dict, earlier: list[dict]) -> None:
        kind = record["record_type"]
        if kind == "contribution":
            if self._first(earlier, kind, "contribution_id", record["contribution_id"]):
                raise LedgerError("Cette contribution existe déjà avec un autre contenu.")
            if self._first(earlier, "model", "round_id", record["round_id"]):
                raise LedgerError("Le round est déjà fermé par son modèle.")
            if record["contribution_id"] != f"{record['round_id']}:{record['clinic_id']}":
                raise LedgerError("L'identifiant de contribution doit être round_id:clinic_id.")
            if record["round_id"] != f"r{record['round_index']:03d}":
                raise LedgerError("round_id et round_index de la contribution ne correspondent pas.")
            parent = next((r for r in earlier if r.get("record_type") == "model"
                           and r.get("round_index") == record["round_index"] - 1), None)
            if parent is None or parent["model_hash"] != record["base_model_hash"]:
                raise LedgerError("La contribution ne référence pas le modèle parent certifié.")
            return

        if kind == "model":
            round_id, index = record["round_id"], record["round_index"]
            if round_id != f"r{index:03d}":
                raise LedgerError("round_id et round_index du modèle ne correspondent pas.")
            existing = self._first(earlier, kind, "round_id", round_id)
            if existing is not None:
                raise LedgerError(f"Le round {round_id} possède déjà un modèle.")
            roots = [r for r in earlier if r["record_type"] == "model" and r["round_index"] == 0]
            if index == 0:
                if roots or record["parent_round_id"] != "" or record["strategy"] != "init":
                    raise LedgerError("Le round 0 doit être l'unique racine, sans parent, stratégie init.")
                if record["contributions"] or record["retained"] or record["discarded"]:
                    raise LedgerError("Le modèle racine ne peut référencer aucune contribution.")
                return

            parent = self._first(earlier, "model", "round_id", record["parent_round_id"])
            if parent is None:
                raise LedgerError("Le modèle parent n'est pas ancré.")
            if parent["round_index"] != index - 1:
                raise LedgerError("Le modèle parent doit être le round précédent.")
            if len(record["contributions"]) != len(set(record["contributions"])):
                raise LedgerError("La liste des contributions contient un doublon.")
            contributions = []
            for contribution_id in record["contributions"]:
                contribution = self._first(earlier, "contribution", "contribution_id", contribution_id)
                if contribution is None:
                    raise LedgerError(f"Contribution non ancrée : {contribution_id}.")
                if contribution["round_id"] != round_id or contribution["round_index"] != index:
                    raise LedgerError(f"Contribution d'un autre round : {contribution_id}.")
                if contribution["base_model_hash"] != parent["model_hash"]:
                    raise LedgerError(f"Contribution basée sur un autre modèle : {contribution_id}.")
                contributions.append(contribution)

            anchored_for_round = {
                item["contribution_id"] for item in earlier
                if item.get("record_type") == "contribution" and item.get("round_id") == round_id
            }
            if anchored_for_round != set(record["contributions"]):
                raise LedgerError("Le modèle doit référencer toutes les contributions déjà ancrées du round.")

            retained = set(record["retained"])
            discarded = {item["clinic_id"] for item in record["discarded"]}
            clinics = {item["clinic_id"] for item in contributions}
            if not retained <= clinics or not discarded <= clinics:
                raise LedgerError("Une clinique retenue ou écartée n'a pas de contribution ancrée.")
            if retained & discarded or retained | discarded != clinics:
                raise LedgerError("Toutes les contributions doivent être classées retenues ou écartées.")
            return

        if kind == "decision":
            if self._first(earlier, kind, "decision_id", record["decision_id"]):
                raise LedgerError(f"La décision {record['decision_id']} existe déjà avec un autre contenu.")
            model = self._first(earlier, "model", "round_id", record["round_id"])
            if model is None or model["model_hash"] != record["model_hash"]:
                raise LedgerError("La décision référence un modèle non ancré ou une empreinte incorrecte.")

    def _file_stamp(self) -> tuple[int, int, int] | None:
        try:
            stat = self.path.stat()
        except FileNotFoundError:
            return None
        return stat.st_size, stat.st_mtime_ns, getattr(stat, "st_ino", 0)

    def _read_blocks(self, *, use_cache: bool = False) -> list[dict]:
        stamp = self._file_stamp()
        if (use_cache and self._verified_blocks is not None
                and stamp == self._verified_stamp):
            return self._verified_blocks
        if not self.path.exists():
            if use_cache:
                self._verified_blocks, self._verified_stamp = [], None
            return []
        blocks, previous_hash = [], ""
        try:
            with self.path.open("r", encoding="utf-8", newline="") as stream:
                for line_number, line in enumerate(stream, start=1):
                    index = len(blocks)
                    if not line.strip():
                        raise LedgerError("Ligne vide dans le registre.", index)
                    try:
                        block = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise LedgerError(f"JSON invalide : {exc.msg}.", index) from exc
                    if not isinstance(block, dict) or set(block) != BLOCK_FIELDS:
                        raise LedgerError("Format de bloc invalide.", index)
                    if block["index"] != index:
                        raise LedgerError("Index de bloc invalide.", index)
                    if block["prev_hash"] != previous_hash:
                        raise LedgerError("prev_hash invalide.", index)
                    fields = {key: value for key, value in block.items() if key != "block_hash"}
                    if block["block_hash"] != self._block_hash(fields):
                        raise LedgerError("block_hash invalide : bloc modifié ou corrompu.", index)
                    record = self._record_from_block(block)
                    self._validate_record(record)
                    blocks.append(block)
                    previous_hash = block["block_hash"]
        except LedgerError:
            raise
        # CORRECTION : OSError (panne temporaire) et TypeError (bug) ne sont plus
        # convertis en LedgerError ; ils remontent tels quels. Seules les erreurs
        # de contenu (JSON / encodage invalides, sous-classes de ValueError) le sont.
        except ValueError as exc:
            raise LedgerError(f"Registre illisible ou invalide : {exc}", len(blocks)) from exc

        earlier = []
        for block in blocks:
            record = self._record_from_block(block)
            try:
                self._validate_links(record, earlier)
            except LedgerError as exc:
                raise LedgerError(str(exc), block["index"]) from exc
            earlier.append(record)
        self._verified_blocks = blocks
        self._verified_stamp = self._file_stamp()
        return blocks

    def verify_chain(self) -> ChainVerification:
        """Recalcule les hashes, vérifie les liens, signatures et règles métier."""
        try:
            self._read_blocks()
        except LedgerError as exc:
            return ChainVerification(False, exc.bad_block_index, str(exc))
        return ChainVerification(True)

    def _append(self, record: dict, key_field: str, record_type: str) -> str:
        self._validate_record(record)
        # CORRECTION : une seule lecture de la chaîne (avant : jusqu'à trois),
        # donc un état cohérent et un coût qui ne triple plus.
        blocks = self._read_blocks(use_cache=True)
        records = [self._record_from_block(block) for block in blocks]
        key_value = record[key_field]
        existing = self._first(records, record_type, key_field, key_value)
        if existing is not None:
            if existing == record:
                return next(block["block_hash"] for block, rec in zip(blocks, records)
                            if rec == existing)
            raise LedgerError(f"Conflit d'idempotence pour {key_value}.")
        self._validate_links(record, records)

        payload = {key: value for key, value in record.items()
                   if key not in {"signer", "signature"}}
        fields = {
            "index": len(blocks),
            "prev_hash": blocks[-1]["block_hash"] if blocks else "",
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z"),
            "record": payload,
            "signer": record["signer"],
            "signature": record["signature"],
        }
        block = {**fields, "block_hash": self._block_hash(fields)}
        with self.path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(_json_bytes(block).decode("utf-8") + "\n")
            stream.flush()
            os.fsync(stream.fileno())  # CORRECTION : force l'écriture sur le disque
        self._verified_blocks = [*blocks, block]
        self._verified_stamp = self._file_stamp()
        return block["block_hash"]

    # Les trois opérations d'ancrage retournent le block_hash (identifiant de transaction).
    def anchor_contribution(self, record: dict) -> str:
        return self._append(record, "contribution_id", "contribution")

    def anchor_model(self, record: dict) -> str:
        return self._append(record, "round_id", "model")

    def anchor_decision(self, record: dict) -> str:
        return self._append(record, "decision_id", "decision")

    def verify_model(self, model_hash: str) -> str:
        blocks = self._read_blocks()
        if any(self._record_from_block(b).get("record_type") == "model"
               and self._record_from_block(b).get("model_hash") == model_hash for b in blocks):
            return "certified"
        return "unknown"

    def verify_decision(self, decision_id: str) -> str:
        blocks = self._read_blocks()
        if any(self._record_from_block(b).get("record_type") == "decision"
               and self._record_from_block(b).get("decision_id") == decision_id for b in blocks):
            return "verified"
        return "unknown"

    def get_provenance(self, model_hash: str) -> dict:
        records = [self._record_from_block(block) for block in self._read_blocks()]
        current = self._first(records, "model", "model_hash", model_hash)
        if current is None:
            raise LedgerError(f"Modèle inconnu : {model_hash}.")
        rounds = []
        while current is not None:
            contributions = [
                self._first(records, "contribution", "contribution_id", contribution_id)
                for contribution_id in current["contributions"]
            ]
            rounds.append({"model": current, "contributions": contributions})
            if current["round_index"] == 0:
                break
            current = self._first(records, "model", "round_id", current["parent_round_id"])
        return {"target_model": model_hash, "rounds": rounds}

    def get_history(self, key: str) -> list[dict]:
        """Retourne en ordre chronologique les blocs dont l'enregistrement contient key."""
        return [block for block in self._read_blocks()
                if _contains(self._record_from_block(block), key)]


__all__ = ["LedgerError", "ChainVerification", "LocalLedger"]
