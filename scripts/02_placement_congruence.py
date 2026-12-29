"""Independent, brute-force check of the Tihai / Chakradhar placement analysis.

Reviewers 2 and 4 asked for explicit beat indexing, boundary conventions and a worked example.
The first manuscript's Eq. (1) was   p + k d + (k-1) g = 0 (mod C)   while the text said the
FINAL BEAT of the third repetition lands ON Sam.  Those are different statements (off by one):

  Convention E ("ends on Sam"):  the last stroke of the last repetition falls on Sam (beat 0 mod C).
        Beats are 0-indexed, Sam = 0, the phrase starts on beat p, has length d, gap g between repetitions.
        Last stroke at  p + (k-1)(d+g) + d - 1.   Condition:  p + k d + (k-1) g - 1 = 0 (mod C).
  Convention B ("boundary"):    the phrase COMPLETES exactly at the Sam boundary, i.e. Sam is the next beat.
        Condition:  p + k d + (k-1) g = 0 (mod C)    (the manuscript's Eq. 1).

For each taal, k in {3 (Tihai), 9 (Chakradhar, flattened)}, and each convention, this script
  * simulates the timeline beat-by-beat (no algebra) to decide solvability for every start beat p,
  * compares with the closed-form criterion  gcd(k, C) | c_p  (c_p = -p for B, 1-p for E),
  * reports blocked start beats for g = 0 (bedum), and checks that a free gap g removes ALL restrictions,
  * prints a worked example for a taal whose length shares a factor with 3.
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from tb_common import ensure_results, write_csv, banner

TAALS = {"Teentaal": 16, "Ektaal": 12, "Jhaptaal": 10, "Rupak": 7, "Dadra": 6,
         "Keherwa": 8, "Deepchandi": 14, "Dhamar": 14, "Jhumra": 14}


def last_stroke_beat(p, d, g, k):
    return p + (k - 1) * (d + g) + d - 1


def lands_E(p, d, g, k, C):
    return last_stroke_beat(p, d, g, k) % C == 0


def lands_B(p, d, g, k, C):
    return (last_stroke_beat(p, d, g, k) + 1) % C == 0


CONV = {"E_ends_on_sam": lands_E, "B_completes_at_boundary": lands_B}


def brute_solutions(p, g, k, C, conv, dmax=None):
    dmax = dmax or 2 * C
    return [d for d in range(1, dmax + 1) if CONV[conv](p, d, g, k, C)]


def closed_form_solvable(p, k, C, conv):
    c = (-p) % C if conv == "B_completes_at_boundary" else (1 - p) % C
    return c % math.gcd(k, C) == 0


def main():
    rows = []
    summary = []
    banner("Tihai/Chakradhar placement: brute force vs closed form (g = 0, bedum)")
    all_ok = True
    for taal, C in TAALS.items():
        for k in (3, 9):
            for conv in CONV:
                blocked = []
                for p in range(C):
                    sols = brute_solutions(p, 0, k, C, conv)
                    ok = len(sols) > 0
                    cf = closed_form_solvable(p, k, C, conv)
                    if ok != cf:
                        all_ok = False
                        print("MISMATCH", taal, k, conv, p, ok, cf)
                    if not ok:
                        blocked.append(p)
                    rows.append({"taal": taal, "C": C, "k": k, "convention": conv, "start_beat_p": p,
                                 "solvable_g0": ok, "closed_form_says_solvable": cf,
                                 "min_phrase_length_d": sols[0] if sols else "",
                                 "gcd(k,C)": math.gcd(k, C)})
                summary.append({"taal": taal, "C": C, "k": k, "convention": conv,
                                "gcd(k,C)": math.gcd(k, C), "blocked_start_beats_g0": str(blocked)})
    print("closed-form criterion agrees with beat-by-beat simulation everywhere:", all_ok)

    banner("Blocked start beats (g = 0)")
    for s in summary:
        if s["gcd(k,C)"] > 1:
            print(f"{s['taal']:<11} C={s['C']:<2} k={s['k']} {s['convention']:<24} blocked p = {s['blocked_start_beats_g0']}")
    print("\nTaals with gcd(k,C)=1 have NO blocked start beat for either convention:",
          all(s["blocked_start_beats_g0"] == "[]" for s in summary if s["gcd(k,C)"] == 1))

    banner("With a free gap g, is every start beat solvable (k=3 and k=9)?")
    free_ok = True
    for taal, C in TAALS.items():
        for k in (3, 9):
            for conv in CONV:
                for p in range(C):
                    found = any(brute_solutions(p, g, k, C, conv, dmax=C) for g in range(C))
                    if not found:
                        free_ok = False
                        print("unsolvable even with gap:", taal, k, conv, p)
    print("every start beat solvable once a gap is allowed:", free_ok)

    banner("Worked example (Ektaal, C=12, k=3, g=0, convention E: last stroke on Sam)")
    C, k = 12, 3
    for p in (4, 5):
        sols = brute_solutions(p, 0, k, C, "E_ends_on_sam", dmax=C)
        print(f"start beat p={p}: solutions d in 1..{C} -> {sols if sols else 'NONE (3 does not divide 1-p = %d)' % (1 - p)}")
    p, d = 4, 3
    beats = [[(p + r * d + t) % C for t in range(d)] for r in range(k)]
    print(f"\nTimeline for p={p}, d={d}: repetitions occupy beats {beats}; last stroke on beat "
          f"{last_stroke_beat(p, d, 0, k)} = {last_stroke_beat(p, d, 0, k) % C} (mod {C})  -> Sam reached.")
    print("Under convention B the SAME start beat p=4 is blocked/unblocked differently: "
          f"blocked p for B = {[s['blocked_start_beats_g0'] for s in summary if s['taal']=='Ektaal' and s['k']==3 and s['convention'].startswith('B')][0]}")

    res = ensure_results()
    write_csv(res / "02_placement_all.csv", rows)
    write_csv(res / "02_placement_summary.csv", summary)
    print("\nwritten:", res / "02_placement_all.csv", "and", res / "02_placement_summary.csv")


if __name__ == "__main__":
    main()
