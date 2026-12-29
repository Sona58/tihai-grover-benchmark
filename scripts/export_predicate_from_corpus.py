"""STEP 1 of the pipeline: export YOUR predicate from YOUR corpus.py.

Your original scripts (grover_test.py, tihai_search.py) do
        from corpus import build_transition_matrix, canonical_theka_by_taal
        T, counts, total = build_transition_matrix(vocab)
and call a bigram valid iff  T[a,b] <= 0  and  a != b  (rule (ii): no immediate repeat), with the phrase ending on 'Dha'.
This script imports the SAME module, builds the SAME matrix, and writes
    config/predicate_user.json              exactly your predicate (T<=0 and no immediate repeat)
    config/predicate_user_allow_self.json   same, but corpus-observed repeats (e.g. Dhin->Dhin) ALLOWED  (reviewer 6 ablation)
    config/user_theka_sequences.json        the canonical thekas, if corpus.canonical_theka_by_taal can be read
It then recomputes K(d) by brute force with a line-by-line copy of your is_valid_phrase_strict and compares with Table 1.

Usage (from the repo root):
    python scripts/export_predicate_from_corpus.py --corpus_dir "C:\\path\\to\\folder\\that\\contains\\corpus.py"
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TABLE1_K = {3: 9, 4: 27, 5: 81, 6: 243, 7: 729, 8: 2187}


def to_jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus_dir", default=os.path.join(ROOT, "corpus"), help="folder containing your corpus.py (default: ./corpus)")
    ap.add_argument("--vocab", default="Dha,Dhin,Na,Tin,-", help="comma separated, SAME order as in your scripts")
    ap.add_argument("--terminal", default="Dha")
    ap.add_argument("--name", default="USER_corpus_derived")
    ap.add_argument("--out", default=os.path.join(ROOT, "config", "predicate_user.json"))
    args = ap.parse_args()

    sys.path.insert(0, os.path.abspath(args.corpus_dir))
    import corpus  # YOUR module

    vocab = [v.strip() for v in args.vocab.split(",")]
    M = len(vocab)
    idx = {b: i for i, b in enumerate(vocab)}
    T, counts, total = corpus.build_transition_matrix(vocab)
    T = np.asarray(T, dtype=float)
    assert T.shape == (M, M), f"T has shape {T.shape}, expected {(M, M)}"
    print(f"loaded T from corpus.build_transition_matrix: shape {T.shape}; total = {total}")
    print("T matrix (rows = from, cols = to):")
    print("      " + " ".join(f"{v:>8}" for v in vocab))
    for i, v in enumerate(vocab):
        print(f"{v:>5} " + " ".join(f"{T[i, j]:>8.3f}" for j in range(M)))
    print("zero entries in T:", int((T == 0).sum()), "| negative:", int((T < 0).sum()), "| positive:", int((T > 0).sum()))

    # --- allowed pairs exactly as in your scripts
    pairs_orig = [[vocab[i], vocab[j]] for i in range(M) for j in range(M) if T[i, j] <= 0 and i != j]
    pairs_self = [[vocab[i], vocab[j]] for i in range(M) for j in range(M) if T[i, j] <= 0]
    base = {
        "symbols": vocab, "terminal": args.terminal,
        "T_matrix": T.tolist(),
        "counts": to_jsonable(counts) if not callable(counts) else None,
        "total": to_jsonable(total),
        "source": "exported from corpus.build_transition_matrix by export_predicate_from_corpus.py",
    }
    cfg1 = dict(base, name=args.name + "_original_rule", allowed_pairs=pairs_orig,
                rule="T[a,b] <= 0 and a != b (your original rule (ii)); phrase must end on terminal")
    cfg2 = dict(base, name=args.name + "_allow_self", allowed_pairs=pairs_self,
                rule="T[a,b] <= 0 (corpus-observed repeats such as Dhin->Dhin allowed); phrase must end on terminal")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out2 = args.out.replace(".json", "_allow_self.json")
    json.dump(cfg1, open(args.out, "w"), indent=1)
    json.dump(cfg2, open(out2, "w"), indent=1)
    print(f"\nwrote {args.out}   ({len(pairs_orig)} allowed pairs)")
    print(f"wrote {out2}   ({len(pairs_self)} allowed pairs)")

    # --- canonical thekas (optional)
    try:
        obj = corpus.canonical_theka_by_taal
        obj = obj() if callable(obj) else obj
        thekas = to_jsonable(obj)
        tp = os.path.join(os.path.dirname(args.out), "user_theka_sequences.json")
        json.dump(thekas, open(tp, "w"), indent=1)
        print(f"wrote {tp}  ({len(thekas)} entries)")
        if isinstance(thekas, dict):
            print("taals found:", ", ".join(thekas.keys()))
    except Exception as e:  # noqa
        print("could not export canonical_theka_by_taal:", repr(e))


    # --- corpus audit (data quality + musical-validity facts reviewers 2/6 care about)
    try:
        import csv as _csv
        corp = corpus.canonical_theka_by_taal
        corp = corp() if callable(corp) else corp
        rows = []
        print("\nCorpus audit (theka length vs declared beats, vibhag sum, repeats, bols outside the 5-symbol vocabulary):")
        print(f"{'taal':<11}{'beats':>6}{'len(theka)':>11}{'sum(vibhag)':>12}{'repeats':>8}  outside-vocab bols")
        for taal, e in corp.items():
            th = e["theka"]
            beats = e.get("beats")
            vib = e.get("vibhag_structure")
            reps = sum(1 for i in range(len(th) - 1) if th[i] == th[i + 1])
            outside = sorted({b for b in th if b not in idx})
            flag = []
            if beats is not None and len(th) != beats:
                flag.append("LENGTH != BEATS")
            if vib is not None and beats is not None and sum(vib) != beats:
                flag.append("VIBHAG SUM != BEATS")
            rows.append({"taal": taal, "declared_beats": beats, "len_theka": len(th),
                         "sum_vibhag": sum(vib) if vib else None, "adjacent_repeats_in_theka": reps,
                         "bols_outside_vocab": " ".join(outside), "flags": "; ".join(flag)})
            print(f"{taal:<11}{str(beats):>6}{len(th):>11}{str(sum(vib) if vib else None):>12}{reps:>8}  "
                  f"{' '.join(outside) or '-':<20}{'  <-- ' + '; '.join(flag) if flag else ''}")
        os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
        with open(os.path.join(ROOT, "results", "00_corpus_audit.csv"), "w", newline="", encoding="utf-8") as f:
            w = _csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print("(adjacent repeats such as Dhin-Dhin occur in the theka itself, yet rule (ii) forbids them in generated phrases)")
    except Exception as e:  # noqa
        print("corpus audit skipped:", repr(e))

    # --- reproduce K(d) with a line-by-line copy of YOUR is_valid_phrase_strict
    def is_valid_phrase_strict(bols, required_end_bol=args.terminal):
        if bols[-1] != required_end_bol:
            return False
        for i in range(len(bols) - 1):
            if bols[i] == bols[i + 1]:
                return False
        for i in range(len(bols) - 1):
            if T[idx[bols[i]], idx[bols[i + 1]]] > 0:
                return False
        return True

    print("\nK(d) from your predicate (brute force) vs Table 1 of the first manuscript:")
    ok = True
    Kmine = {}
    for d in range(3, 9):
        K = sum(1 for c in itertools.product(vocab, repeat=d) if is_valid_phrase_strict(c))
        Kmine[d] = K
        match = (K == TABLE1_K[d])
        ok &= match
        print(f"  d={d}: K={K:>5}   Table 1: {TABLE1_K[d]:>5}   {'OK' if match else 'DIFFERENT'}")
    # consistency of the exported config with the brute force
    from src.tb_common import load_cfg, count_valid
    cfg = load_cfg(args.out)
    cons = all(count_valid(cfg["_A"], d, cfg["_terminal"]) == Kmine[d] for d in Kmine)
    print("exported config reproduces your brute-force K(d):", cons)
    print("\nK(d) reproduces Table 1:", ok)
    if not ok:
        print("-> Table 1 was produced with a different predicate/corpus than the one imported now. Send me the printed T "
              "matrix and the K(d) lines above.")


if __name__ == "__main__":
    sys.path.insert(0, ROOT)
    main()
