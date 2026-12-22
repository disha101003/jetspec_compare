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

## Run

From the repository root on Linux x86-64 with Python 3.11, CUDA 12.9.1, and Slurm:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --no-deps -r engine/jetspec/engines/jetspec_plus_plus/requirements/requirements-x86_64.lock
mkdir -p data/results/logs
```

[Download the public checkpoints](checkpoints/README.md), then submit from the repository root. Adjust the Slurm account, partition, and QoS in [the launcher](runtime/q.sbatch) for your cluster.

```bash
# Full GSM8K, packed DFlash on one H100
sbatch --time=04:00:00 --mem=110G runtime/q.sbatch single gsm8k parallel_dflash

# Full HumanEval, JetSpec++ cap 4 on one H100
sbatch --time=03:00:00 --mem=110G runtime/q.sbatch jetspec humaneval 4

# Full GSM8K, JetSpec++ caps 4 and 12 on two H100s
sbatch --gres=gpu:h100:2 --time=04:30:00 --mem=160G runtime/q.sbatch pair gsm8k 0
```

For `single`, choose `ar`, `parallel_dflash`, `parallel_dspark`, `sequential_dflash`, or `sequential_dspark`. Both suites support each method. Outputs go to `data/results/<job-id>/<dataset>/`.
