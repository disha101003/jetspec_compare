# HeadStart on H100

HeadStart benchmarks speculative decoding for Qwen3-8B with JetSpec++ J1-R1, DFlash, DSpark, and graphed autoregressive decoding. The [engine](engine/) builds on [JetSpec](https://github.com/hao-ai-lab/JetSpec) at upstream commit `41a3035`.

## Reproducing the benchmarks

1. Install the dependencies for your platform. The [environment used for the reported runs](engine/jetspec/engines/jetspec_plus_plus/requirements/requirements-x86_64.lock) records the package versions.
2. [Download the pinned model checkpoints](checkpoints/README.md). The fitted probes, context adapters, and bonus selectors are included in this repository.
3. Run each method on the complete `gsm8k` or `humaneval` suite using the [benchmark drivers](engine/bench/h100/). Use batch size one, greedy decoding, EOS stopping, and a 2,048-token output cap. For JetSpec++, select J1-R1 and run proposal caps 4 and 12 separately.

The [timing reducer](engine/bench/jetspec_plus_plus/paper/rule_a.py) computes throughput and τ from the saved decode rounds. An [example batch launcher](runtime/q.sbatch) is included for Slurm users.
