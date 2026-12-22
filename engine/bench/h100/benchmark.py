"""Run six greedy, single-request comparisons through the same JetSpec++ engine."""
import hashlib
import json
import os
import sys
from pathlib import Path

from bench.jetspec_plus_plus.paper.analyze import aggregate, per_prompt
from bench.jetspec_plus_plus.paper.rule_a import reduce_rows


HERE = Path(__file__).resolve().parents[3]
ENGINE = HERE / "engine"
WEIGHTS = HERE / "checkpoints/jet"
CHECKPOINTS = HERE / "checkpoints"
TARGET = CHECKPOINTS / "upstream/Qwen--Qwen3-8B"
ARMS = ("ar", "jetspec_plus_plus", "sequential_dflash", "parallel_dflash",
        "sequential_dspark", "parallel_dspark")


SUITES = HERE / "data/suites"


def export_suite(dataset, destination, count):
    """Use the repository token IDs directly, preserving suite order and identifiers."""
    source = SUITES / f"{dataset}.jsonl"
    hashes = json.loads((HERE / "data/configs/prompt_hashes.json").read_text())
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != hashes[f"data/suites/{source.name}"]:
        raise ValueError(f"Unexpected prompt digest for {source}")
    rows = [dict(index=i, original_index=row["benchmark_index"], benchmark_id=row["benchmark_id"],
                 token_ids=row["input_ids"]) for i, row in enumerate(map(json.loads, data.splitlines()))]
    count = count or len(rows)
    if not 0 < count <= len(rows):
        raise ValueError('Invalid prompt count')
    rows = rows[:count]
    destination.write_text(json.dumps(dict(dataset=dataset, count=len(rows), prompts=rows,
                                           source=f"data/suites/{source.name}")))
    return count


def rank_pins(gpu):
    """Pin the two co-resident ranks within the allocated CPU set, preferring local cores."""
    from jetspec.engines.jetspec_plus_plus.serving.cpu_affinity import cpu_list, gpu_pci_bus_id
    bus = gpu_pci_bus_id(gpu)
    numa = Path("/sys/bus/pci/devices") / bus[-12:] / "numa_node"
    node = int(numa.read_text()) if numa.exists() else -1
    cpus = Path(f"/sys/devices/system/node/node{node}/cpulist")
    local = set(cpu_list(cpus.read_text())) if cpus.exists() else set()
    allowed = os.sched_getaffinity(0)
    if len(allowed) < 2:
        raise ValueError("Two ranks need at least two CPUs")
    ranges = [range(i, i+n) for i in sorted(allowed) for n in range(1, 5)
              if set(range(i, i+n)) <= allowed]
    pairs = ((a, b) for a in ranges for b in ranges if a.stop <= b.start or b.stop <= a.start)
    def score(pair):
        return (sum(set(r) <= local for r in pair), min(map(len, pair)),
                sum(map(len, pair)), sum(len(set(r) & local) for r in pair))
    return [f"{r.start}-{r.stop-1}" for r in max(pairs, key=score)]


def host_values():
    artifacts = {f"h29_{k}_b8": str(CHECKPOINTS / "b8" / k) for k in ("dflash", "dspark")}
    return json.dumps(dict(schema="jetspec.serve_host_values/1", cuda_arch="9.0",
        environment=dict(SSD_HF_CACHE=str(WEIGHTS), JETSPEC_TARGET_MODEL_PATH=str(TARGET),
                         SSD_DATASET_DIR=str(HERE / "data")),
        rendezvous_mode="host_port", artifacts=artifacts))


def command(arm, output, gpu, pins, dataset, count):
    kind = arm.split("_")[-1]
    module = "jetspec.engines.jetspec_plus_plus"
    if arm in ("ar", "jetspec_plus_plus"):
        options = ["--model", "qwen3-8b", "--target", TARGET, "--schedule",
                   "ar" if arm == "ar" else "j1-r1"]
        if arm != "ar":
            draft = WEIGHTS / "jetspec-plus-plus"
            options += ["--engine", "fast", "--proposal-row-cap", "12", "--drafter", draft, "--adapter", draft / "adapter",
                        "--heads-bundle", draft / "calibration"]
    else:
        module = "bench.h100.b8"
        options = ["--method", "blockhead", "--regime", "graphed", "--recipe",
                   f"h29-{kind}-8plus4", "--temperature", "0", "--sequential-prompts"]
    return list(map(str, [sys.executable, "-m", module, *options,
        "--host-values", output / "host.json", "--prompts-json", output / "prompts.json",
        "--count", count, "--dataset", dataset, "--tokens", 2048, "--devices", gpu,
        "--output-json", output / f"{arm}.json", "--stop-at-eos", "on", "--placement", "one_gpu",
        "--cache-root", Path(os.environ["TMPDIR"]) / "compiler-cache",
        "--cpu-pin", ";".join(pins) if arm == "jetspec_plus_plus" else pins[0]]))


SWITCHES = ('SSD_VERIFY_DEVICE', 'JETSPEC_VERIFY_PLAN_REUSE', 'JETSPEC_VERIFY_PLAN_LEAN',
            'JETSPEC_VERIFY_STAGE_HOST', 'JETSPEC_VERIFY_STAGE_EARLY', 'JETSPEC_VERIFY_STAGE_BLOB',
            'JETSPEC_VERIFY_STAGE_BLOB_FAST', 'JETSPEC_VERIFY_INPUT_DIRECT', 'SSD_EAGER_VERIFY_CAUSAL_N1')


def check(arm, cond, expected_row_cap=4):
    env = cond['environment']
    if cond['regime'] != 'graphed' or env['SSD_ATTENTION_BACKEND'] != 'flashinfer':
        raise ValueError(f'{arm} requires graphed execution with FlashInfer')
    if arm == 'ar':
        if cond['recipe'] != 'ar-graphed':
            raise ValueError('Expected original AR')
    elif arm == 'jetspec_plus_plus':
        if (cond['method'] != 'jetspecpp' or env.get('JETSPEC_CHAIN_FIXED_CONFIG') != 'J1-R1'
                or env.get('JETSPEC_ROWS_RULE_CAP') != str(expected_row_cap) or env.get('JETSPEC_VERIFY_DEVICE') != '1'
                or env.get('JETSPEC_CHAIN_GRAPH') != 'seg'):
            raise ValueError('Expected JetSpec++ fast')
    else:
        mode, kind = arm.split('_')
        fast = mode == 'parallel'
        recipe = f'h29-{kind}-8plus4'
        if cond['recipe'] != recipe or env.get('JETSPEC_BLOCKHEAD_GRAPH') != '1':
            raise ValueError((arm, cond['recipe']))
        if not fast and any(env.get('JETSPEC_BLOCKHEAD_' + k, '0') != '0'
                            for k in ('QKV_FUSED', 'GLUE_LEAN', 'ATTN_LEN', 'LMHEAD_KN')):
            raise ValueError(f'{arm} enabled an optimized drafter kernel')
        for key in SWITCHES:
            if env.get(key, '0') != str(int(fast)):
                raise ValueError((arm, key, env.get(key)))


def paper_stats(output, raw, prompts, campaign):
    measured = campaign['reads'][0]['measured']
    condition = campaign['resolved_condition']
    populations = json.loads(Path(f'{output}.populations.json').read_text())['populations']
    rows = per_prompt(condition['method'], raw['outputs'], measured['metrics'], populations,
                      [p['original_index'] for p in prompts], condition['tokens'],
                      condition['eos_token_ids'],
                      chain_lite=measured.get('chain', {}).get('anatomy_lite'))
    if abs(aggregate(rows)['tps_pooled'] / measured['tps_eos_stopped'] - 1) >= 1e-10:
        raise ValueError(f'Native throughput mismatch in {output}')
    return reduce_rows(rows)


def summarize(root):
    """Check request identity, output counts, device and routing before comparing rates."""
    prompt_hash = hashlib.sha256((root / "prompts.json").read_bytes()).hexdigest()
    inputs = json.loads((root / "prompts.json").read_text())
    count, dataset = inputs["count"], inputs["dataset"]
    expected = dict(placement="one_gpu", temperature=0., stop_at_eos="on", count=count,
                    tokens=2048, dataset=dataset, prompts_sha256=prompt_hash,
                    sequential_prompts=True, repeats=1)
    rates, saved, bundles = {}, {}, {}
    devices, targets, caches = set(), set(), set()
    lines = [
        "# Qwen3-8B on one H100 with JetSpec++",
        "",
        f"{count} {dataset} prompts with greedy generation, EOS enabled and a 2,048-token cap. "
        "Speedups use pooled tokens per second after excluding each request's first decode round. "
        "Wall time includes setup and prefill. Acceptance length includes the first round.",
        "",
        "| Method | Wall s | Tokens | Wall tok/s | Paper tok/s | τ | Reuse | × AR | × sequential | × JetSpec++ | Exact AR outputs |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        path = root / f"{arm}.json"
        raw = json.loads(path.read_text())
        campaign = json.loads((root / f"{arm}.json.campaign.json").read_text())
        condition = campaign["resolved_condition"]
        expected_row_cap = 4
        if arm == 'jetspec_plus_plus':
            argv = json.loads((root / f'{arm}.argv').read_text())
            if '--proposal-row-cap' in argv:
                expected_row_cap = int(argv[argv.index('--proposal-row-cap') + 1])
                lines[2] += f" JetSpec++ regular proposal cap: {expected_row_cap}."
        check(arm, condition, expected_row_cap)
        targets.add(condition['artifacts']['target'])
        if arm.startswith(('parallel_', 'sequential_')):
            mode, kind = arm.split('_')
            bundles[arm] = (root / mode / kind if (root / mode / kind).exists()
                            else Path(condition['artifacts']['blockhead']))
        caches.add(condition['cache_root'])
        if arm.startswith('sequential_') and 'W277_BLOCKHEAD_SELF_CHECK' not in path.with_suffix('.log').read_text():
            raise ValueError(f'{arm} missing stock graph parity check')
        for key, value in expected.items():
            if condition[key] != value:
                raise ValueError((arm, key, condition[key], value))
        devices.update(condition["device_uuids"])
        if len(devices) != 1 or "H100" not in raw["device_name"]:
            raise ValueError("GPU mismatch")
        measured = raw["metrics"]["serve_read"]["measured"]
        metrics = measured["metrics"]
        outputs = [row["token_ids"] for row in raw["outputs"]]
        saved[arm] = outputs
        n = sum(map(len, outputs))
        if len(outputs) != count or n - count != measured["decode_tokens"]:
            raise ValueError(f"Incomplete output for {arm}")
        wall = measured["wall_seconds"]
        stats = paper_stats(path, raw, inputs["prompts"], campaign)["values"]
        rates[arm] = decode = stats["tok_s"]
        tau = f"{stats['tau']:.3f}"
        records = metrics.get("blockhead_round_records", [])
        launches = sum(r.get("h29_launched", False) for r in records)
        if bool(launches) != arm.startswith("parallel_"):
            raise ValueError(f"Unexpected routing activity for {arm}")
        if any((r.get('correction_budget'), r.get('bonus_budget')) != (8, 4)
               for r in records if r.get('h29_launched')):
            raise ValueError(f'{arm} expected eight correction branches and four bonus branches')
        hits = sum(r.get("branch_hit", False) for r in records)
        reuse = f"{hits/launches:.2%}" if launches else "—"
        if arm == "ar":
            reference = outputs
        exact = sum(x == y for x, y in zip(outputs, reference))
        seq = "sequential_" + arm.split("_")[-1]
        ratios = " | ".join(f"{rates[arm]/rates[b]:.3f}×" if b in rates and b != arm else "—"
                            for b in ("ar", seq, "jetspec_plus_plus"))
        lines.append(f"| {arm} | {wall:.3f} | {n} | {n / wall:.2f} | {decode:.2f} | "
                     f"{tau} | {reuse} | {ratios} | {exact}/{count} |")
    if len(targets) != 1 or len(caches) != 1:
        raise ValueError('Mismatched target or compiler cache')
    lines.append("\nSpeedups include drafter and verifier changes. Token matches do not grade accuracy.\n")
    for kind in ('dflash', 'dspark'):
        for name in ('config.json', 'model.safetensors'):
            if not (bundles[f'sequential_{kind}']/name).samefile(bundles[f'parallel_{kind}']/name):
                raise ValueError('Different B8 checkpoints')
        matches = sum(a == b for a, b in zip(saved['sequential_'+kind], saved['parallel_'+kind]))
        lines.append(f'- {kind} matched on {matches} of {count} prompts.')
    return "\n".join(lines) + "\n"
