# AJILE12 event construction

The integrated study source SHA-256 is `cf4bb9dc5c425e2333a89164bebb09431237b6dd52eaa15e35fdf82fbdf3a933`.
The original and candidate public `_load_one` outputs match all 55 recordings of
DANDI 000055 release 0.220127.0436: 80,972 rows and 7,763 retained reaches.
Per-recording ordered digests include pandas values and index, ordered dtypes,
columns, dataframe attributes and index type after study validation/default inference.
The independent source audit covers 845,869,698,341 bytes against release SHA-256s.
No native records or signal arrays are included here.

The candidate reads first-electrode peri-onset windows rather than a full channel
and cumulative NaN array. It retains the exclusive upper endpoint, integer truncation,
clipped window bounds, strict recording-end rejection, duplicate/onset order,
NaN-only gap detection and first-electrode behavior. Duration and rate come from
the same open ElectricalSeries, avoiding redundant Raw construction.

Three interleaved fresh-process trials on one CPU worker used eight complete
recordings (12,374 rows). Median summed event-build wall time was 443.78 s original
and 18.12 s candidate; shared filesystem and OS cache states varied.
Median peak traced allocation per event build was 734,665,198 versus 2,706,528 bytes.
Path-backed HDF5 opens fell from 24 to 8; logical EEG array bytes from
1,382,400,000 to 9,136,000. See the original and candidate SVG flamegraphs.

For separate private node-local files evicted to zero resident pages before each
trial, recording 0 median time fell 3.136 to 0.231 s and block reads 167.69 to
28.96 MB; recording 54 fell 3.111 to 0.306 s and 164.66 to 41.44 MB.
Logical bytes, compressed chunk bytes, POSIX reads and block-device reads are
distinct metrics; Ceph physical block accounting was unavailable.

The complete original/candidate arms took 2769.29/602.03 s on different nodes and
cache states. These are coverage receipts, not a controlled speedup estimate.
This is CPU event construction, not HPU execution or an end-to-end model benchmark;
no new prediction-parity claim follows from event parity alone. Published model
configurations and cohort sizes are unchanged. The reproduction scripts retain
the campaign directory layout and require the original native sources/environment.

A separate [frozen full-task comparison](full-task-frozen/README.md) covers all
7,763 windows on original and revision `1199145be15a`. It predates this event
patch and uses a shared cache; its scope and timing limitations are explicit.
