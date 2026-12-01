# Stage-1 storage accounting and capacity gate

The user-authorized dataset cap is 600,000,000,000 bytes. A previous broad allocated-byte scan recorded 166,875,537,408 bytes under `gen`, 82,264,473,600 under `tmp`, and 663,863,296 under `hf` (249,803,874,304 bytes summed). These paths mix datasets with generated artifacts, caches, temporary files, and other outputs, so the sum is only a conservative occupancy proxy and cannot be represented as dataset-only usage. The earlier `gen3` scan timed out; its usage remains unknown. No new data was downloaded and no existing data was changed.

`capacity_gate.py` is the shared, flock-protected reservation interface. Every worker that might download or materialize dataset bytes should check and reserve before starting:

```sh
python research/stage1_20261128/storage/capacity_gate.py check
python research/stage1_20261128/storage/capacity_gate.py reserve depth_labels 500000000
python research/stage1_20261128/storage/capacity_gate.py release depth_labels
```

Reservations are atomic across workers, and the gate leaves 20 GB of safety headroom. It denies checks and reservations while the dataset-only audit is incomplete. `reserve` records intended peak bytes; release only after materialization is finished or cancelled and its occupied bytes are reflected in the next accounting receipt. Use unique reservation names. The gate reads the explicit `dataset_storage_audit.complete` and `known_occupied_bytes` fields from shared `infrastructure_status.json`; it does not mistake the broad root proxy for a complete dataset-only count.

The audit receipt is `accounting_receipt.json`. Current storage is not certified below the cap because `gen3` and private job outputs remain unaccounted. Existing labels/artifacts were preserved. HF streaming remains the preferred access pattern, but streaming alone does not override the reservation gate for any local cache or materialized output.
