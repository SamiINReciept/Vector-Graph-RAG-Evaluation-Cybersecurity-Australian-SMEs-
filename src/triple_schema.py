"""Single source of truth for the KG's closed entity/relation schema.

Imported by graph_build.py, graph_rag.py and the triple validation gate so
all of them agree on one closed set of entity and relation types.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

ALLOWED_ENTITY_TYPES = {
    "Organization",
    "GovernmentBody",
    "PolicyOrRegulation",
    "ThreatOrAttack",
    "Vulnerability",
    "ControlOrMeasure",
    "AssetOrData",
    "ImpactOrOutcome",
    "Other",
}

ALLOWED_REL_TYPES = {
    "TARGETS",
    "MITIGATES",
    "CAUSES",
    "LEADS_TO",
    "REQUIRES",
    "APPLIES_TO",
    "RESPONSIBLE_FOR",
    "LOCATED_IN",
    "RELATED_TO",
    "VULNERABILITY",  # an Organization/actor is exposed to a vulnerability or threat
    "RECOMMENDS",      # advisory guidance, distinct from REQUIRES (mandatory)
}

# Known raw relation strings mapped to a canonical allowed type. Anything not
# in ALLOWED_REL_TYPES and not listed here is REJECTED by validate_triple(),
# not silently flattened to RELATED_TO. Each entry here is a deliberate,
# reviewed decision, not a catch-all.
RELATION_ALIASES: Dict[str, str] = {
    "VULNERABILITY": "VULNERABILITY",  # native type; explicit so it's
                                        # never mistaken for a coercion target
    "PROVIDES": "RELATED_TO",
    "IS": "RELATED_TO",
    "ARE": "RELATED_TO",
    "HAVE": "RELATED_TO",
    # Typo/format variants of an EXISTING allowed type, found in the reject
    # log and confirmed same-meaning + same-direction by
    # hand before adding — NOT new relation types. Deliberately excludes
    # REQUIRED_BY: it is the inverse of REQUIRES (head/tail would need
    # swapping, which this flat map can't do), so aliasing it would silently
    # invert the triple's meaning — exactly what the reject-don't-flatten gate
    # exists to prevent. Left rejected on purpose.
    "IS_RELATED_TO": "RELATED_TO",
    "LEADSTO": "LEADS_TO",
    "APPLIESTO": "APPLIES_TO",
    "MITIGTES": "MITIGATES",       # typo
    "MITIGATION": "MITIGATES",     # noun/verb form
    "RESPONSIBL_FOR": "RESPONSIBLE_FOR",  # typo
    "REQUIRE": "REQUIRES",         # verb form
    "REQUIREMENT": "REQUIRES",     # noun form
    # Second batch, found in a larger extraction run's reject log —
    # same review discipline: each checked against its actual
    # head/tail/evidence for same-meaning + same-direction before adding.
    "MITIGATE": "MITIGATES",       # verb form
    "MITIGATERS": "MITIGATES",     # typo
    "MITIGAT": "MITIGATES",        # truncation
    "CAUSE": "CAUSES",             # verb form
    "CAUSSES": "CAUSES",           # typo
    "REQUIRED": "REQUIRES",        # verb tense
    "REQUERES": "REQUIRES",        # typo
    "TARGET": "TARGETS",           # verb form
    "APPIES_TO": "APPLIES_TO",     # typo
    "APPPIES_TO": "APPLIES_TO",    # typo
    "RESPONSIBL": "RESPONSIBLE_FOR",  # truncation, verified against evidence
                                       # (an org's remit, not a negation)
    "LEAD_TO": "LEADS_TO",         # verb tense
    "HAS_VULNERABILITY": "VULNERABILITY",  # matches the Organization ->
                                            # Vulnerability-typed-entity pattern
    "RELATEO_TO": "RELATED_TO",    # letter typo (D -> O)
    "TARGETS.": "TARGETS",         # trailing punctuation
    "RECOMMENDATION": "RECOMMENDS",  # noun form
    "RECOMMENDED": "RECOMMENDS",     # verb tense
    # Deliberately excluded despite surface similarity to an allowed type:
    # NOT_RESPONSIBLE_FOR (a genuine negation — "ENISA is NOT responsible for
    # legal recommendations" — aliasing to RESPONSIBLE_FOR would invert the
    # meaning); CAUSED_BY / CAUSED BY / USED_BY (inverse-direction of
    # CAUSES/HAS, same head/tail-swap problem as REQUIRED_BY); bare HAS (too
    # heterogeneous — pairs with AssetOrData, ControlOrMeasure, Vulnerability,
    # and plain Other across different instances, no single safe mapping).
}


# Separator-agnostic lookup, built once: maps an allowed type or alias key
# with all underscores removed to its canonical type. This catches pure
# spacing/underscore-placement typos ("RELATED_T O", "TARGET S", "AP PLIES_TO")
# generically instead of hand-enumerating every permutation. It's exact
# equality after removing separators, not fuzzy/substring matching, so it
# can't accidentally match a negation or inverse-direction relation — those
# have extra or different words (e.g. "NOTRESPONSIBLEFOR" != "RESPONSIBLEFOR",
# "REQUIREDBY" != "REQUIRES"), not just different spacing.
_NO_SEP_LOOKUP: Dict[str, str] = {}
for _allowed in ALLOWED_REL_TYPES:
    _NO_SEP_LOOKUP[_allowed.replace("_", "")] = _allowed
for _alias_key, _alias_target in RELATION_ALIASES.items():
    _NO_SEP_LOOKUP.setdefault(_alias_key.replace("_", ""), _alias_target)


def normalize_relation(relation: str) -> Optional[str]:
    """Map a raw relation string to a canonical allowed type, or None if unmappable."""
    rel = (relation or "").strip().strip("'\"").strip().upper().replace(" ", "_")
    if rel in ALLOWED_REL_TYPES:
        return rel
    if rel in RELATION_ALIASES:
        return RELATION_ALIASES[rel]
    return _NO_SEP_LOOKUP.get(rel.replace("_", ""))


def normalize_entity_type(ent_type: Optional[str]) -> str:
    """Coerce an entity type to the closed set, defaulting to 'Other'."""
    ent_type = (ent_type or "").strip()
    return ent_type if ent_type in ALLOWED_ENTITY_TYPES else "Other"


def validate_triple(triple: dict) -> Tuple[bool, Optional[dict], str]:
    """
    Validate + normalise a single triple dict (head, head_type, relation, tail,
    tail_type, plus any passthrough fields like source_document/chunk_id).

    Returns (ok, normalised_triple_or_None, reason). On success, reason is "ok".
    On failure, normalised_triple is None and reason explains what failed.
    """
    head = (triple.get("head") or "").strip()
    tail = (triple.get("tail") or "").strip()

    if not head or not tail:
        return False, None, "missing head or tail"

    relation = normalize_relation(triple.get("relation", ""))
    if relation is None:
        raw = (triple.get("relation") or "").strip()
        return False, None, f"out-of-schema relation: {raw!r}"

    normalised = dict(triple)
    normalised["head"] = head
    normalised["tail"] = tail
    normalised["relation"] = relation
    normalised["head_type"] = normalize_entity_type(triple.get("head_type"))
    normalised["tail_type"] = normalize_entity_type(triple.get("tail_type"))

    return True, normalised, "ok"
