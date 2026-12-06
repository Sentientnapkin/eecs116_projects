# Stage 1 matched translation schedule export

## Original adaptive-backend gate

The immutable baseline exporter is inert and matches the warehouse baseline and cached inert-control ATE exactly (`0.3862578265`). It froze 203 eligible event rows from 204 exported rows; one event was excluded because its four-frame due frame was not strictly before the raw episode end. Schedule SHA-256: `be08bfd25b30c0356515612574cf33706454bf81ca52f4249d427d2e12d143d5`.

The subsequent fixed-schedule replay exposed cadence feedback: only 11 of 203 rows generated at zero delay and 9 at four-frame delay. There were 192 and 194 generation misses, respectively; the four-frame arm also dropped one generated event at exact-ID delivery. These ATE values are not a paired causal comparison. See `status.json` for every unmatched endpoint pair. This failure is retained and was not overwritten.

## Fixed-five backend continuation

Following the validated fixed-five backend gate, the same cadence was applied to a named no-oracle control, schedule exporter, and both replay arms (`AN_ACE=1 AN_DTH=0 AN_CEF=5`). The schedule was predeclared as raw pairs `(k-10,k)`, for `k=10,20,...,1190`, with due frame `k+delay`. Zero measurement noise was injected; EKF assumed standard deviation remained 2 mm. GT labels were queried only at generation after exact raw-frame endpoints resolved. Delivery required the exact clone IDs and raw-frame mappings captured at generation.

The warehouse pilot passed all 119 pairs for both delays, with no misses, drops, or pending events. The three-class follow-up also passed all 119 pairs per arm in forest, room, and warehouse. ATE results and event logs are in [fixed-five warehouse results](fixed5/RESULTS.md) and [three-class results](fixed5/3class/RESULTS.md). The three-class mean paired d4−d0 difference was −0.017248 m across these three episodes; this is a small diagnostic pilot, not a general efficacy or generalization claim.

All runs reused existing local ZIPs, used at most two workers, and performed no training or holdout evaluation.
