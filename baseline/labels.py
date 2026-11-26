"""Shared target schema and label definitions for both classifiers."""
from itertools import combinations

LABEL_DEFINITIONS = """Target label meanings:
- individual_: the attack targets a specific person or specific people.
- group_: the attack targets an identity group or its members in general.
An attack on a named person is individual_ when directed at that person; a statement
generalizing about an identity group is group_, even if a person from that group
appears in the context.
Identity codes: l = lesbian; g = gay; b = bisexual; t = transgender;
q = queer/questioning; i = intersex; a = asexual; nb = non-binary;
lgbtqia+ = the LGBTQIA+ community broadly.
Multiple codes after ONE prefix are separated by commas, e.g. group_l,g means
lesbian and gay groups, individual_g,lgbtqia+ means a specific gay person also
targeted as LGBTQIA+. Use only supported codes; do not automatically append lgbtqia+
to every specific identity. Preserve the exact spelling and order of an allowed label.
Choose exactly one valid target label, including combined labels when
multiple identities are attacked. Use one prefix and at least one identity code.

"""

IDENTITY_CODES = ("l", "g", "b", "t", "q", "i", "a", "nb", "lgbtqia+")


def target_vocabulary():
    return {scope + "_" + ",".join(codes)
                       for scope in ("individual", "group")
                       for size in range(1, len(IDENTITY_CODES) + 1)
                       for codes in combinations(IDENTITY_CODES, size)}


