# HeadStart on H100

HeadStart benchmarks speculative decoding for Qwen3-8B with JetSpec++ J1-R1, DFlash, DSpark, and graphed autoregressive decoding. The [engine](engine/) builds on [JetSpec](https://github.com/hao-ai-lab/JetSpec) at upstream commit `41a3035`.

## Full-suite results

One H100 80 GB, batch size one, greedy decoding, and a 2,048-token output cap. Throughput pools decode tokens after the first round. τ is mean acceptance length in tokens per round, including the first round.

| Method | GSM8K tok/s | GSM8K τ | HumanEval tok/s | HumanEval τ |
| --- | ---: | ---: | ---: | ---: |
| AR, graphed | 139.21 | 1.000 | 139.02 | 1.000 |
| JetSpec++ Fast J1-R1, cap 4 | 395.88 | 7.524 | 344.48 | 6.754 |
| JetSpec++ Fast J1-R1, cap 12 | 333.03 | 7.521 | 292.11 | 6.758 |
| DFlash sequential | 532.18 | 6.011 | 468.41 | 5.284 |
| DFlash packed | 634.89 | 5.898 | 560.46 | 5.226 |
| DSpark sequential | 557.90 | 6.455 | 503.61 | 5.804 |
| DSpark packed | 646.69 | 6.338 | 558.91 | 5.736 |

GSM8K covers 1,319 prompts and HumanEval covers 164. On two H100s, JetSpec++ reached 730.70 and 644.42 tok/s respectively at cap 4, and 544.92 and 477.16 at cap 12.

## Reproducing the benchmarks

1. Install the dependencies for your platform. The [environment used for the reported runs](engine/jetspec/engines/jetspec_plus_plus/requirements/requirements-x86_64.lock) records the package versions.
2. [Download the pinned model checkpoints](checkpoints/README.md). The fitted probes, context adapters, and bonus selectors are included in this repository.
3. Run each method on the complete `gsm8k` or `humaneval` suite using the [benchmark drivers](engine/bench/h100/). Use batch size one, greedy decoding, EOS stopping, and a 2,048-token output cap. For JetSpec++, select J1-R1 and run proposal caps 4 and 12 separately.

The [timing reducer](engine/bench/jetspec_plus_plus/paper/rule_a.py) computes throughput and τ from the saved decode rounds. An [example batch launcher](runtime/q.sbatch) is included for Slurm users.
