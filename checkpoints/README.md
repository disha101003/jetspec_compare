# Checkpoints

Run these commands from the repository root after activating the benchmark environment. Allow about 32 GiB for the five public snapshots. The launcher reads them locally and runs offline.

```bash
hf download Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --local-dir checkpoints/upstream/Qwen--Qwen3-8B
hf download deepseek-ai/dflash_qwen3_8b_block7 --revision 9e44dbbb6cb68b0c943abf9c5fc3c17c00897cdf --include config.json model.safetensors --local-dir checkpoints/upstream/deepseek-ai--dflash_qwen3_8b_block7
hf download deepseek-ai/dspark_qwen3_8b_block7 --revision 03326e5043815da1f81b109078b2889737c26017 --include config.json model.safetensors --local-dir checkpoints/upstream/deepseek-ai--dspark_qwen3_8b_block7
hf download JetSpec/jetspec-plus-plus-qwen3-8b --revision 9bd8b1578e3d14d74d68e82f2fc5decbee001b28 --local-dir checkpoints/jet/jetspec-plus-plus
hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --cache-dir checkpoints/jet
```

Qwen3-8B is the target. DFlash and DSpark supply the block-7 draft weights. The JetSpec++ snapshot supplies its drafter, adapter, and calibration thresholds. The engine uses the Qwen3-0.6B cache snapshot for its generic draft slot.

Git includes the H29 probes under `probes/`, the fitted context adapters and bonus selectors under `pairs/`, and the relative symlinks under `b8/` that join the fitted adapters to the public draft weights.
