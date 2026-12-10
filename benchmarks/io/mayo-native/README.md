# Mayo complete native-source and public-task parity

Independent immutable source passes compared original
`2e0dc209e02e21f269f7cdce2a74026faac4ca4a` with fork
`9cbcdeb931db455fa74ac49f77f527110371449b` through each revision's stock event
reader, preprocessing and float16 cache codec. Four disjoint lanes per arm
completed all 257 contacts and all 155,182 native three-second clips. Per-contact
ordered source keys, decoded signal/header, ordered standardized frames, schema
and counts match exactly. The independent-audit receipt aggregates contact-ordered
digests from all eight complete lane receipts.

Both full public clinical-event evaluations succeeded with no extra query or
batch limit. The published selection yields 82,255 train, 11,169 validation and
19,836 test windows: 113,260 total. Source clips and configured model windows are
different counts; no cohort was reduced for this comparison. Counts, dense input
bytes, ordered windows and prediction bytes match for every split. Both arms used
the standard `eval` event assembly; neither required the compact fallback.

This establishes fixed-weight full traversal parity for the two named revisions,
not full training-schedule parity, current-main parity, or an accelerator result.
Both source passes used native readers and independent cache payloads on Voyager.
No raw clips, event tables, cache payloads or credentials are committed here.

Preparation/prediction wall times were 580.38/392.17 s original and 569.71/383.47 s
fork in single sequential CPU evaluations. These are execution receipts, not a
controlled speedup estimate. Per-lane source times include distinct workers and
must not be summed into an end-to-end wall time. The bounded-JSON experiment is
separate and uses later revisions; its results are in ../bounded-json/.

The reproduction driver retains the campaign paths and requires the native
source inventory and the two immutable source archives. Read individual lane and
terminal receipts for source hashes, package versions, counts and exact digests.
