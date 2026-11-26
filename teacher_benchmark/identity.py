"""Normalize code notation only; never infer an identity from model prose."""
from baseline.labels import IDENTITY_CODES


def normalize_identities(value):
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not value:
        raise ValueError('Expected a nonempty identity array or compact code string')
    found = set()
    tokens = sorted(IDENTITY_CODES, key=len, reverse=True)
    for item in value:
        if not isinstance(item, str) or not item:
            raise ValueError('Invalid identity code')
        # Longest match preserves the atomic umbrella and non-binary codes.
        offset = 0
        while offset < len(item):
            token = next((t for t in tokens if item.startswith(t, offset)), None)
            if token is None:
                raise ValueError('Unknown identity code')
            found.add(token)
            offset += len(token)
    return [code for code in IDENTITY_CODES if code in found]
