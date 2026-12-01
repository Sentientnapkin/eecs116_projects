# Epoch 74 translation in snace_vsc

The original trainer stays active. The pinned checkpoint and validation
receipt are under `checkpoint/`. The original model has 683,475 parameters
and predicts metric displacement in the older body frame. Start with K5,
the 0.25 s interval. Epoch 74 gave 0.0681 m mean K5 endpoint error and
0.1373 m at K10 across the trainer's 749 validation flights.

| Workstream | Directory | First gate |
| --- | --- | --- |
| Epoch-74 C/WASM inference | `inference/` | Match actual PyTorch inputs and output and measure standalone guest fuel |
| MSCKF and causal transport | `fusion/` | Use the original clone times and verify depth-off and translation-off control as applicable |
| K5 prediction and comparison | `evaluation/` | Produce timestamped causal predictions and record exact local cohort membership |

Compare against a paired translation-off control using the same clone
policy, A2 anchors and evaluation episodes. First establish downstream ATE
using fixed host predictions so the fusion test excludes CNN cost. A
standalone inference benchmark measures the model separately. End-to-end
fuel and deployability require a live WASM replay. Keep the production
`snace_vsc` artifact and the hidden evaluator out of the experiment.
