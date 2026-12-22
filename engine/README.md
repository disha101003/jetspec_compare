# JetSpec++ on H100

The [workspace guide](../README.md) covers checkpoints, the Python environment, Slurm commands and benchmark results.

- [JetSpec++ serving engine](jetspec/engines/jetspec_plus_plus/) runs graphed AR, sequential and packed block drafting, and JetSpec++ Fast.
- [H100 comparisons](bench/h100/) use the December B8 checkpoints.
- [Paper timing](bench/jetspec_plus_plus/paper/) computes throughput and acceptance from saved decode rounds.

This sparse checkout omits the older JetSpec engine and offline reference tools. Run the launcher from the parent directory.
