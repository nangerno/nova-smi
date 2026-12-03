"""The validator's validity rules, applied before result.json is overwritten.

A result.json the validator rejects scores nothing for the whole epoch, and a
later valid write can only happen if the search keeps improving.  So a
checkpoint is published only when it passes every rule the validator applies
(upstream neurons/validator/validity.py):

  * exactly ``num_molecules`` names, no duplicate names;
  * every name resolves to a SMILES that RDKit parses and passes the filters;
  * no two molecules share an InChIKey;
  * no pair has Morgan (r=2, 2048-bit) Tanimoto >= ``tanimoto_max_threshold``;
  * atom-pair fingerprint entropy strictly above ``entropy_min_threshold``;
  * every name uses the allowed reaction, when the challenge names one.

The library functions are used where ``nova_miner`` ships them; the Tanimoto
check mirrors upstream ``utils.molecules.find_too_similar_pairs``, which the
sandbox library does not include.
"""
from __future__ import annotations

from rdkit import Chem
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from rdkit.DataStructs import BulkTanimotoSimilarity

def _library(module: str, name: str):
    """One helper, or None if this library build does not ship it.

    Imported one at a time on purpose. Binding them as a group means a single
    renamed symbol takes the other four down with it, and a gate that cannot
    run withholds *every* write -- including the early fallback -- which turns
    a library difference into a guaranteed zero for the epoch. Checked
    individually, a missing helper costs only the rule it enforces.
    """
    try:
        return getattr(__import__(module, fromlist=[name]), name)
    except (ImportError, AttributeError):  # pragma: no cover - sandbox ships these
        return None


compute_fingerprint_entropy = _library("nova_miner.utils.molecules", "compute_fingerprint_entropy")
find_chemically_identical = _library("nova_miner.utils.molecules", "find_chemically_identical")
get_smiles = _library("nova_miner.utils.molecules", "get_smiles")
check_filters = _library("nova_miner.utils.filters", "check")
validate_thresholds = _library("nova_miner.utils.filters", "validate_thresholds")

_MORGAN = GetMorganGenerator(radius=2, fpSize=2048)
_WARNED: set = set()


def _warn_missing(names) -> None:
    """Say once, per missing helper, which rule is going unchecked."""
    fresh = [n for n in names if n not in _WARNED]
    if fresh:
        _WARNED.update(fresh)
        print(f"[gate] nova_miner is missing {', '.join(sorted(fresh))}; "
              "those rules are not being checked", flush=True)


def too_similar_pairs(smiles_list, threshold):
    """(i, j, similarity) for every pair at or above ``threshold``."""
    if threshold >= 1.0 + 1e-12 or len(smiles_list) < 2:
        return []
    fps, indices = [], []
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        fps.append(_MORGAN.GetFingerprint(mol))
        indices.append(i)
    offending = []
    for k in range(len(fps) - 1):
        for offset, sim in enumerate(BulkTanimotoSimilarity(fps[k], fps[k + 1:])):
            if sim >= threshold:
                offending.append((indices[k], indices[k + 1 + offset], sim))
    return offending


def _reaction_allowed(name, allowed):
    """Mirror of upstream utils.reactions.is_reaction_allowed."""
    if name.startswith("rxn:"):
        try:
            return allowed == f"rxn:{int(name.split(':')[1])}"
        except (IndexError, ValueError):
            return False
    return allowed == "savi"


def reject_reason(names, config):
    """None if the validator would accept ``names``, else the first failure.

    A helper this library build does not ship disables the rule it enforces and
    nothing else. Withholding every write instead -- the old behaviour -- left
    no result.json at all, which scores zero for certain, where a set checked
    against the remaining rules still has the portfolio selector's own entropy
    and similarity work behind it.
    """
    required = int(config["num_molecules"])
    if len(names) != required:
        return f"count {len(names)} != {required}"
    if len(set(names)) != len(names):
        return "duplicate names"
    allowed = config.get("allowed_reaction")
    missing = [n for n, f in (("get_smiles", get_smiles), ("check", check_filters),
                              ("validate_thresholds", validate_thresholds),
                              ("find_chemically_identical", find_chemically_identical),
                              ("compute_fingerprint_entropy", compute_fingerprint_entropy))
               if f is None]
    if missing:
        _warn_missing(missing)
    if get_smiles is None or check_filters is None or validate_thresholds is None:
        # Without SMILES resolution only the name-level rules can be checked.
        return None
    thresholds = validate_thresholds(config.get("filters"))
    smiles = []
    for name in names:
        if allowed is not None and not _reaction_allowed(str(name), allowed):
            return f"{name} uses a disallowed reaction"
        # Resolve exactly as the validator does, not from the search's own
        # construction, so a construction difference cannot pass the gate.
        smi = get_smiles(name)
        if not smi:
            return f"{name} has no SMILES"
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return f"{name} does not parse"
        failures = check_filters(mol, thresholds)
        if failures:
            return f"{name} fails filter {failures[0]}"
        smiles.append(smi)
    if find_chemically_identical is not None and find_chemically_identical(smiles):
        return "chemically identical molecules"
    # Coerced, not trusted: miner.py already reads these through float(), so a
    # string-typed threshold in input.json would run the search fine and then
    # raise in here, withholding every write for the whole epoch.
    try:
        tan_max = float(config.get("tanimoto_max_threshold", 1.0))
        ent_min = float(config["entropy_min_threshold"])
    except (TypeError, ValueError) as exc:
        return f"unusable thresholds: {exc}"
    pairs = too_similar_pairs(smiles, tan_max)
    if pairs:
        i, j, sim = pairs[0]
        return f"{len(pairs)} pairs at Tanimoto >= threshold ({names[i]}~{names[j]} {sim:.3f})"
    if compute_fingerprint_entropy is not None:
        entropy = compute_fingerprint_entropy(smiles)
        if not entropy > ent_min:
            return f"entropy {entropy:.4f} <= {ent_min}"
    return None
