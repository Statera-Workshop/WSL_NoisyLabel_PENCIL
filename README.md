# WSL_NoisyLabel_PENCIL

<!-- registry:begin (Physical AI Model Taxonomy & Registry v1.3, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `perception.observed_attribute` |
| Learning paradigm (method) | weakly_supervised |
| weights_origin | workshop (trained here) |
| evidence_level | smoke |
| S verdict | **pass**, seed repeats 4/4 pass (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 3).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | Crop36, 40 % label noise |
| Verdict | **pass** - converged, above cross entropy on the noisy labels |
| Metric | clean test top-1 (36 classes) = **0.884** (reference: chance / trivial baseline = 0.7752) |
| Training loss, first 10 % → last 10 % | 2.72097 → 0.18363 |
| Compute | 0.019 GPU-h on one RTX 4090, seed 777 |
| Seed repeats (778-781) | 4/4 pass |

![training loss](results/curve.png)

## Notes

PENCIL (Yi & Wu 2019): learnable label distributions (init 10 x noisy one-hot); 30 % plain CE, then KL(f || softmax(y~)) + 0.1 CE(softmax(y~), noisy) + 0.4 entropy(f), y~ updated by SGD on the per-sample loss (lambda 10), last 10 % fine-tuning on argmax y~; actual label noise 0.391; 4000 steps; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/wsl_b.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/wsl_b.py --model pencil
python - <<'EOF'
import json; print(json.load(open("runs/wslb_pencil/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
