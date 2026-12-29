# Corpus

`corpus.py` holds the canonical theka corpus (nine taals) and builds the bol-to-bol transition-cost matrix. It is the single
source for the predicate used throughout the repository: `scripts/export_predicate_from_corpus.py` imports it and writes
`config/predicate_user*.json`.

Known data issues (also reported in the article): the Dhamar theka has 12 entries for a 14-beat cycle and the Jhumra theka has 16
entries for 14 beats; adjacent repeated bols occur inside several thekas; the bol notation has not been verified against a
published source. Run `python scripts/export_predicate_from_corpus.py` to print the audit table.
