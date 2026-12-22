"""AR as shipped, fast JetSpec++ and H29, and December stock B8 controls."""
import json
import os
import subprocess
import sys
from bench.h100 import benchmark as b

def launch(arm, folder, gpu, pins, dataset, count, child_wall_seconds=None):
    cmd = b.command(arm, folder, gpu, pins, dataset, count)
    if child_wall_seconds is not None:
        cmd.extend(["--child-wall-seconds", str(child_wall_seconds)])
    engine = b.ENGINE
    options = {'ICE_PACKED_B8': '1'} if arm.startswith('parallel_') else {}
    env = dict(os.environ, PYTHONPATH=str(engine))
    env.pop('ICE_PACKED_B8', None)
    env.update(options)
    (folder / f'{arm}.argv').write_text(json.dumps(cmd))
    (folder / f'{arm}.launch.json').write_text(json.dumps(dict(engine=str(engine), options=options), indent=2))
    print('Starting', arm, options, flush=True)
    with (folder / f'{arm}.log').open('w') as log:
        rc = subprocess.run(cmd, cwd=engine, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    print(arm, rc, flush=True)
    return rc


def main(dataset, count, single_arm=None):
    if os.environ.get('LOCAL_H100_FLASHINFER_GATE') != 'passed':
        raise RuntimeError('Use the Slurm launcher to check the H100 runtime')
    folder = b.HERE / 'data/results' / os.environ['SLURM_JOB_ID'] / dataset
    folder.mkdir(parents=True, exist_ok=False)
    count = b.export_suite(dataset, folder / 'prompts.json', count)
    (folder / 'host.json').write_text(b.host_values())
    gpu = os.environ['CUDA_VISIBLE_DEVICES']
    pins = b.rank_pins(gpu)
    if single_arm is not None:
        if single_arm not in b.ARMS or single_arm == "jetspec_plus_plus":
            raise ValueError(f"Unknown AR/B8 benchmark arm: {single_arm}")
        if launch(single_arm, folder, gpu, pins, dataset, count, child_wall_seconds=12600):
            raise RuntimeError(f"See {folder / (single_arm + '.log')}")
        return
    arms = b.ARMS[2:] + b.ARMS[:2]
    if os.getenv("ICE_SMOKE"):
        subprocess.run([sys.executable, "-m", "bench.h100.test_packed"], check=True)
        arms = ("parallel_dflash", "sequential_dflash", "parallel_dspark", "sequential_dspark", "ar", "jetspec_plus_plus")
    for arm in arms:
        if launch(arm, folder, gpu, pins, dataset, count):
            raise RuntimeError(f"See {folder / (arm + '.log')}")
    report = b.summarize(folder)
    (folder / 'results.md').write_text(report)
    print(report)


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]), *sys.argv[3:])
