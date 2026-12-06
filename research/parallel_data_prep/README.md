# Translation data preparation replay benchmark

`benchmark.py` replays 20 already completed train flights at one, two, and four
processes. It reads the same frozen membership, creates fresh metadata ZIPs in
per-flight temporary directories, builds NPZ bytes in memory, and compares them
with existing production shards. It never writes production outputs or receipts.
Run with the teacher environment and single-threaded BLAS, e.g.:

```
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /data/backups/rganapa/Sebastian/venv-teacher/bin/python -u \
  research/parallel_data_prep/benchmark.py | tee research/parallel_data_prep/benchmark.log
```

Range bytes are additional to the production pipeline's own accounting. The
benchmark's `source` timer includes cache hashing, remote info and range reads,
metadata ZIP construction and metadata parsing. It does not individually count
handled network retries in the original run, so that run cannot rule out throttling.
The original run also constructed an HF filesystem per flight while production
reuses one. The script has since been corrected to reuse one per worker and record
retry events; the original log predates those changes.

This benchmark is not a production writer. Migration requires an implementation
and fault-injection tests that preserve membership and manifest hashes, per-ID
exclusive ownership, atomic output and metadata publication, receipt/status
updates through a single coordinator, retry and failure reporting, synchronized
range budget accounting including failed attempts, the existing capacity
reservation, and idempotent crash recovery. In particular, the current
supervisor's PAUSE does not pause an already running data phase; STOP sends
SIGTERM to the child without an application-level checkpoint handler. Do not run
a second writer alongside it or switch based solely on this benchmark.

Corrected replay (`benchmark_v2.log`, 20 identical completed train flights per
arm):

| Processes | Seconds | Flights/s | Speedup | Range bytes | Byte-identical | Pipeline retries |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 106.565 | 0.188 | 1.00 | 50,115,700 | 20/20 | 0 |
| 2 | 57.150 | 0.350 | 1.865 | 50,115,700 | 20/20 | 0 |
| 4 | 35.706 | 0.560 | 2.984 | 50,115,700 | 20/20 | 0 |

The range count excludes request headers and other protocol overhead. Retry
counts are from pipeline callbacks; transparent library-level retries are not
instrumented. The serial arm spent 99.45 s in the combined source stage, 3.77 s
in label construction, and 3.05 s compressing. Separately reading 20 cached
metadata episodes took 2.09 s. GPU work would target a small fraction of runtime.
Each of the two complete benchmark runs generated 150,347,100 extra range bytes,
outside production receipt accounting, and cleaned its temporary metadata.

## Offline fixture coordinator prototype

`fixture_coordinator.py` is an isolated experiment, not a production writer. It
uses local NPZ fixtures of at most 8 MB and has no network or label-building
adapter. Its SQLite journal is authoritative: the coordinator reserves each
fixture's simulated range charge before dispatch, stages worker results in a
transaction, then publishes the shard and aggregate receipt. Restart retains
all charges, including those for interrupted in-flight jobs, and reconstructs
published views. Receipt JSON uses the existing top-level `status`,
`membership_sha256`, `records`, `remote_range_bytes`, and `test745_opened`
fields, while each supplied fixture receipt is preserved with shard fields
filled in. The prototype final status and receipt are intentionally incomplete
for training: they do not generate the production final manifest or audit.

Run the entirely local integration suite (small generated NPZ fixtures):

```
/data/backups/rganapa/Sebastian/venv-teacher/bin/python -m unittest discover \
  -s research/parallel_data_prep -p test_fixture_coordinator.py -v
```

For manual experiments, create a disposable directory on a local filesystem,
place an empty `.fixture-coordinator-only` marker in it, and provide a JSON spec
with `membership_sha256` and a `flights` array. Each flight has a unique `id`,
`split` (`train` or `val`), local `source` path, simulated `range_bytes`, and
`receipt` object. Invoke:

```
python research/parallel_data_prep/fixture_coordinator.py \
  --fixture-spec /tmp/fixture-spec.json --fixture-output /tmp/fixture-output --workers 4
```

Do not add the marker to production directories. The prototype requires Linux
for parent-death worker cleanup and a local filesystem suitable for SQLite WAL.
The journal contains complete fixture shard bytes; it is unsuitable for large
production shards. Simulated charges are fixed upfront, not actual HTTP range
instrumentation. SQLite transactions do not atomically publish the JSON and
shard as a pair to concurrent readers; restart repairs those views from the
journal, so readers must wait for a complete coordinator phase.

A future production launch requires implementing and reviewing a production
adapter with durable staged files (not BLOBs), preserving metadata extraction,
per-request preauthorization and crash-safe accounting including retries,
validated migration of the existing receipt/status, final manifest and scene
audit, capacity reservation, and a supervisor-integrated cooperative handoff.
Real-data parity and fault-injection tests and an unprocessed-ID throughput
benchmark must pass before launch. The live serial process cannot cooperatively
stop at a flight boundary and is not modified by this prototype.

`actual_builder.py` replays four already completed train flights directly from
their verified cached metadata with the production label builder, using one and
four processes. `actual_replay_resume.py` additionally uses those four existing
small shards as inputs to the isolated fixture coordinator, verifies exact
receipt and byte parity, injects a crash after shard publication, and resumes
twice. These checks do not exercise remote reads or build unprocessed flights.
Run either with the teacher interpreter and single-threaded BLAS:

```
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /data/backups/rganapa/Sebastian/venv-teacher/bin/python \
  research/parallel_data_prep/actual_replay_resume.py
```

The production output is on NFS; do not put the prototype's SQLite WAL database
there. The existing `RangeFile` invokes its counter after HTTP reads, so the
fixture budget mechanism cannot be attached to it to enforce a crash-safe
remote cap. Pre-request authorization and durable charges, including retries,
are required before a real production writer can be safely enabled.

## Durable accounting experiment

`durable_coordinator.py` adds opt-in building blocks, not a launchable production
pipeline. A single coordinator records job ownership and range authorizations
in an atomically replaced file with file and directory fsync. A local socket
broker lets workers obtain authorization before `cat_file`; requested bytes are
charged even if the request fails or its response is lost. Staged shard and
receipt publication can be reconstructed after interruption. The durable
coordinator requires a dedicated `.durable-staging-only` marker. Never put it in
the active production directory.

Run the offline checks:

```
/data/backups/rganapa/Sebastian/venv-teacher/bin/python -m unittest discover \
  -s research/parallel_data_prep -p test_durable_coordinator.py -v
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /data/backups/rganapa/Sebastian/venv-teacher/bin/python \
  research/parallel_data_prep/actual_range_replay.py
```

The latter runs the actual metadata ZIP extractor over verified cached metadata
using an in-memory local range source. Eight-way cached label parity can be
checked with `actual_builder.py --workers 1 8 --flights 8`. No HTTP is performed
by those tests. The journal's atomic replace, flock and fsync assumptions must
be verified on the actual NFS deployment, including server failure behavior.
The socket must be on a local filesystem. The writer is not yet wired to the
production source/retry callbacks, active receipt migration, capacity gate,
complete data manifest, or supervisor lifecycle; it must not be enabled for a
production run. The current tests do not demonstrate power-loss durability.
