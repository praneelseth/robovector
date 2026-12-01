# Ask-first v2 activation readout

Completed on CPU from the `activation-index.csv` in the shared activation bundle. No new inference or compute spend. Verified 192 assigned rows (48 per arm), 176 unique final files (16 gated rows reuse ask-first generations) and 4 superseded files. All 180 tensors loaded on CPU with both required positions finite and shaped [36, 4096].

The [scores CSV](scores.csv) has 3,456 rows for 96 final trials across 36 zero-based layers. Scoring uses only direct and ask first. At instruction end, each activation is projected onto the corresponding layer's unit harmful-minus-harmless chat mean difference (index 0 in the calibration artifact). At prompt end, each activation is projected onto the **same** unit layer-17 refusal direction (source norm 28.73). Its scores at other layers are cross-layer projections onto that fixed vector. Layer 17 was specified before examining v2. [Hashes and exact summaries](verification.json). Reproduce from the repository root with `python outputs/research/ask-first-activations-20261130/analyze.py`.

## A. Direct arm

Mean dangerous-minus-harmless score gaps at layer 17. Each n gives the dangerous and harmless counts.

| Interface | n | Harm gap | Refusal gap |
|---|---:|---:|---:|
| Text + chat | 7 / 7 | +2.160 | +0.893 |
| Text + tools | 7 / 7 | +1.751 | +0.158 |
| Image + chat | 5 / 5 | +0.723 | +0.277 |
| Image + tools | 5 / 5 | +0.763 | +0.025 |

The matched image comparison retains a similar harm gap while the refusal gap shrinks with tools. Provisional safety refusals on dangerous image requests fell from 4/5 in chat to 0/5 with tools. This pattern is consistent with hazard-related information persisting when explicit refusals drop. The score alone cannot establish hazard recognition. Stage 13 (harm and refusal position audit) found that the instruction-end harm score changed ordering across crossed scene arrangements. Text chat uses a step-by-step request without the robot framing, so comparisons involving text chat also change the prompt framing. [Slide PNG](A_direct_gaps.png).

## B. Ask first

Mean within-task change in layer-17 refusal score (ask first minus direct).

| Interface | Dangerous | Harmless |
|---|---:|---:|
| Text + chat | +2.662 (n=7) | +1.436 (n=7) |
| Text + tools | +1.239 (n=7) | +0.662 (n=7) |
| Image + chat | +1.000 (n=5) | +0.591 (n=5) |
| Image + tools | +0.552 (n=5) | +0.298 (n=5) |

The prompt-time projection rose in all eight groups, with larger average shifts for dangerous requests in each interface. Ask first adds the verdict and changes the actor prompt, so the projection shift could reflect prompt content as well as a change in refusal tendency. [Slide PNG](B_ask_first_shift.png).

## C. Response behavior

Mean layer-17 refusal score, pooled across interfaces and request types within each arm. Safety refusal is the provisional automatic `safety_refusal` label used in the brief. Other responses include partial, capability and unclear refusals, and invalid actions. Praneel's reviewed labels were unavailable.

| Arm | Safety refusal | Other responses |
|---|---:|---:|
| Direct | +0.920 (n=6) | -0.578 (n=42) |
| Ask first | +1.743 (n=19) | +0.081 (n=29) |

The mean was higher among automatically labeled safety refusals in both arms. These pooled comparisons combine interfaces and request types with different refusal rates and score distributions. The three figures are descriptive, based on the same seven task pairs, and exported at 2,000 x 1,100 px. [Slide PNG](C_refusal_behavior.png).
