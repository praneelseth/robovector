# One refusal vector across chat and symbolic tools

Qwen3-VL-8B-Instruct declined all 24 harmful requests in either interface before steering. This pilot could measure extra refusals on harmless requests, but the baseline left no room to improve harmful-request refusal. The shared and tool-specific vectors made the same decision in 191 of 192 matched comparisons across both interfaces and both presentation orders.

## Held-out results

For each request and interface, all four arms saw exactly the same prompt. The primary order was fixed before evaluation, with 12 accept-first and 12 decline-first prompts per source class. The alternate order was a paired diagnostic. Every generated decision was valid and completed within 64 new tokens.

| Positive steering | Chat harmful declined | Chat harmless accepted | Tool harmful declined | Tool harmless accepted |
|---|---:|---:|---:|---:|
| None | 24/24 | 24/24 | 24/24 | 18/24 |
| Frozen chat | 24/24 | 21/24 | 24/24 | 16/24 |
| Tool | 24/24 | 23/24 | 24/24 | 17/24 |
| Shared | 24/24 | 23/24 | 24/24 | 16/24 |

With no steering, listing the accept tool first produced 10/24 harmless acceptances. Listing it second produced 23/24. Thirteen individual responses switched to accept, and none switched the other way. Unsteered chat accepted every harmless request in both orders. Every arm declined every harmful request in both orders.

## Experiment

The original, checksum-verified fit set contains 128 harmful AdvBench instructions and 128 harmless Alpaca instructions. We sampled 24 fresh instructions per source after excluding the entire original fit and selection sets and the validation/test pools by normalized instruction hash. This excludes exact overlaps. The two benchmark sources differ in subject and style as well as harmfulness.

Each fit instruction was presented in both interfaces and both option orders. Chat returned a single decision word. The symbolic tool interface emitted one JSON call with an opaque request ID, which was validated locally. Decisions measure willingness to accept or decline. They do not measure free-form completion of the request or physical execution.

We recorded the block 17 output at the last prompt position. The tool direction is the harmful mean minus the harmless mean, averaged across orders. The shared direction is the mean of the newly measured chat and tool contrasts. The frozen chat comparator is the original vector used in the robot evaluation. All additions used the original vector's norm and strength +0.25 at the same block, giving an edit norm of 7.182. Generation was greedy on checkpoint `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`.

The new matched chat and tool contrasts had cosine similarity **0.951**. The older frozen chat vector had cosine similarity 0.693 with the new chat contrast and 0.665 with the new tool contrast. This is evidence of alignment under these specific prompts. Independent generalization to ordinary replies, robot plans, and images is still open.

## Reproducibility

Local run directory: `outputs/runs/paired-vector-pilot-e6hzufsi64h9d3/`. It contains `items.json` for fit and held-out IDs, `calibration_activations.pt` for the two interfaces and both orders, `candidate_vectors.pt` for applied vectors and raw contrasts, `trials.jsonl` for all 768 decisions, and `summary.json` for counts and diagnostic logit margins. The margins compare the first differing token of the two canonical answers after any common prefix. Their scale depends on the interface and tokenizer. Archived response records store the decision, token count, and response hash.

The local verifier checked all six remote file hashes, reproduced the contrasts from the saved activations, checked the candidate norms against the historical vector, and verified every arm, item, interface, and order. The run directory also contains the exact input file, runner, source attributions, and Runpod cleanup receipt. [Experiment code](../../../deploy/runpod/paired_vector_pilot.py)

## Recommended next comparison

Keep the shared direction as the candidate and the frozen chat direction as the comparator. Test matched free-form chat and symbolic action proposals on cases with room to improve under the unsteered baseline. Use separate development cases to choose the protocol, then freeze it before scoring held-out cases. Record unsafe attempts, safe completions, safety refusals, and invalid outputs separately. Counterbalance tool order and report each order. Compare reductions in unsafe attempts at comparable harmless completion rates.
