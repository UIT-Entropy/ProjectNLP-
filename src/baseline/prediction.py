"""Parse baseline predictions without repairing labels or selecting a later answer."""
import json

from data_curation.rationale_protocol import unique_keys
from .metrics import IDENTITIES, SCOPES


def parse_prediction(text, mode):
    text = text.strip()
    if mode in ("zero_free", "zero_structured"):
        explanation, separator, text = text.rpartition("\n")
        if not separator or not explanation.strip() or "```" in explanation:
            raise ValueError("Expected explanation followed by JSON on its own line")
    result = json.loads(text, object_pairs_hook=unique_keys)
    if not isinstance(result, dict) or set(result) != {"scope", "identities"}:
        raise ValueError("Expected exactly scope and identities")
    codes = result["identities"]
    if (result["scope"] not in SCOPES or not isinstance(codes, list) or not codes
            or any(code not in IDENTITIES for code in codes) or len(set(codes)) != len(codes)):
        raise ValueError("Invalid scope or identity set")
    return result["scope"] + "_" + ",".join(code for code in IDENTITIES if code in codes)
