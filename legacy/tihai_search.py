"""
The genuine search problem: given a required phrase length d (beats) fixed by
the Tihai's closed-form placement equation, search over which bol content
(from the grammar-valid space) should fill the phrase -- i.e. a phrase that
(a) uses valid bols, (b) has no immediate self-repeats (a real tabla
convention -- a phrase repeated identically three times in a Tihai is
still internally varied bol-to-bol), and (c) only uses transitions the
corpus has actually observed (T_jk <= 0, i.e. not a penalised/unseen pair).

This is an unstructured marked-item search over M^d candidates with a
classically-checkable predicate -- exactly Grover's setting. We build it
exactly (small d, exact simulation) and compare real query counts.
"""
import numpy as np
import itertools
from corpus import canonical_theka_by_taal, build_transition_matrix

vocab = ["Dha", "Dhin", "Na", "Tin", "-"]   # Teentaal's real 5-symbol vocabulary
M = len(vocab)
T, counts, total = build_transition_matrix(vocab)


def is_valid_phrase(bols):
    # no immediate self-repeat
    for i in range(len(bols) - 1):
        if bols[i] == bols[i + 1]:
            return False
    # every transition must be one the corpus actually observed (favourable, T<=0)
    idx = {b: i for i, b in enumerate(vocab)}
    for i in range(len(bols) - 1):
        if T[idx[bols[i]], idx[bols[i + 1]]] > 0:
            return False
    return True


def enumerate_ground_truth(d):
    marked = []
    for combo in itertools.product(vocab, repeat=d):
        if is_valid_phrase(combo):
            marked.append(combo)
    return marked


def is_valid_phrase_strict(bols, required_end_bol="Dha"):
    if bols[-1] != required_end_bol:
        return False
    for i in range(len(bols) - 1):
        if bols[i] == bols[i + 1]:
            return False
    idx = {b: i for i, b in enumerate(vocab)}
    for i in range(len(bols) - 1):
        if T[idx[bols[i]], idx[bols[i + 1]]] > 0:
            return False
    return True


def enumerate_ground_truth_strict(d, required_end_bol="Dha"):
    marked = []
    for combo in itertools.product(vocab, repeat=d):
        if is_valid_phrase_strict(combo, required_end_bol):
            marked.append(combo)
    return marked


print()
print("With stricter predicate (must resolve on Dha, no repeats, corpus-observed transitions only):")
for d in [3, 4, 5, 6]:
    marked = enumerate_ground_truth_strict(d)
    frac = len(marked) / M**d
    print(f"d={d}: {len(marked)} valid phrases out of {M**d} total ({100*frac:.2f}% marked)")
