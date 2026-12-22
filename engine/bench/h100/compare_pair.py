"""Measure JetSpec++ proposal caps on one H100 or a pair of H100s."""
import json
import os
import subprocess
import sys
from pathlib import Path

from bench.h100 import benchmark as b


def main(dataset, count, cap=None):
    devices = os.environ['CUDA_VISIBLE_DEVICES']
    placement = 'pair' if cap is None else 'one_gpu'
    caps = (4, 12) if cap is None else (cap,)
    device_count = 2 if placement == 'pair' else 1
    if any(c not in (4, 12) for c in caps):
        raise ValueError('Supported proposal caps are 4 and 12')
    if len(set(devices.split(','))) != device_count or os.environ.get('LOCAL_H100_FLASHINFER_GATE') != 'passed':
        raise ValueError(f'{placement} requires {device_count} qualified H100 device(s)')
    folder = b.HERE / 'data/results' / os.environ['SLURM_JOB_ID'] / dataset
    folder.mkdir(parents=True)
    prompts = folder / 'prompts.json'
    count = b.export_suite(dataset, prompts, count)
    rows = json.loads(prompts.read_text())['prompts']
    (folder / 'host.json').write_text(b.host_values())
    pins = b.rank_pins(devices.split(',')[0])
    results = {}
    for cap in caps:
        output = folder / f'cap{cap}.json'
        cmd = b.command('jetspec_plus_plus', folder, devices, pins, dataset, count)
        for flag, value in [('--placement', placement), ('--proposal-row-cap', str(cap)), ('--output-json', str(output))]:
            cmd[cmd.index(flag) + 1] = value
        cmd.extend(['--child-wall-seconds', '7200'])
        (folder / f'cap{cap}.argv').write_text(json.dumps(cmd))
        print(f'Starting {dataset} with {count} prompts and proposal cap {cap}', flush=True)
        with (folder / f'cap{cap}.log').open('w') as log:
            subprocess.run(cmd, cwd=b.ENGINE, stdout=log, stderr=subprocess.STDOUT, check=True)
        campaign = json.loads(Path(str(output) + '.campaign.json').read_text())
        condition = campaign['resolved_condition']
        b.check('jetspec_plus_plus', condition, cap)
        raw = json.loads(output.read_text())
        assert condition['placement'] == placement and len(set(condition['device_uuids'])) == device_count
        assert condition['count'] == len(raw['outputs']) == count
        stats = b.paper_stats(output, raw, rows, campaign)
        results[cap] = stats
        (folder / 'summary.json').write_text(json.dumps(results, indent=2))
        print(cap, stats, flush=True)


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]), *(int(arg) for arg in sys.argv[3:]))
