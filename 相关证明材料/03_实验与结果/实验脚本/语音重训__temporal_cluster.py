"""提交并查询时序 KWS 重训作业。"""
import argparse
import json
import re
import shlex
from pathlib import Path

import paramiko

p = argparse.ArgumentParser()
p.add_argument('mode', choices=['submit', 'status'])
p.add_argument('--repo', type=Path)
args = p.parse_args()
base = Path(__file__).resolve().parent
account_dir = Path('D:/Desktop/超算/国家超算中心')
contents = next(account_dir.glob('*第二账号*.md')).read_text(encoding='utf-8-sig')
login = next(line for line in contents.splitlines() if line.startswith('ssh -i '))
port, user, host = re.search(r'-p\s+(\d+)\s+([^\s@]+)@([\w.-]+)', login).groups()
original = json.loads((base / 'wuzhen_job_location.json').read_text(encoding='utf-8-sig'))
revision = json.loads((base / 'wuzhen_balanced_job_location.json').read_text(encoding='utf-8-sig'))
record = base / 'wuzhen_temporal_job_location.json'
quote = shlex.quote

with paramiko.SSHClient() as ssh:
    ssh.load_system_host_keys(str(Path.home() / '.ssh/known_hosts'))
    ssh.connect(host, port=int(port), username=user,
                pkey=paramiko.RSAKey.from_private_key_file(str(base.parent.parent / '05_本机凭据/wuzhen_Pin')),
                allow_agent=False, look_for_keys=False, timeout=8, banner_timeout=8)

    def remote(cmd):
        _, out, err = ssh.exec_command(cmd, timeout=15)
        data = out.read().decode('utf-8', 'replace').strip()
        details = err.read().decode('utf-8', 'replace').strip()
        if out.channel.recv_exit_status():
            raise RuntimeError(details.replace(user, '[account]') or data.replace(user, '[account]'))
        return data

    if args.mode == 'submit':
        if record.exists():
            raise RuntimeError('Temporal comparison has already been submitted')
        partition = remote(f"sacct -j {revision['job']} -X -n -P -o Partition").splitlines()[0].rstrip('|')
        work = remote('mktemp -d "$HOME/epv32-kws-pool-20261202.XXXXXX"')
        o, v = original['work'], revision['work']
        batch = f'''#!/usr/bin/env bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export PYTHONPATH={quote(o + '/deps')}
py={quote(original['python'])}
train={quote(o + '/data/train')}
test={quote(o + '/data/test')}
initial={quote(v + '/balanced/model.pt')}
for bins in 1 2; do
    root="pool${{bins}}"
    mkdir -p "$root"
    echo "HPC_POOL_TRAIN bins=$bins"
    "$py" tools/train_kws.py train --data-root "$train" --initialize "$initial" \\
        --pool-bins "$bins" --balance-classes --cache-features --workers 24 \\
        --epochs 40 --lr 0.0005 --state-out "$root/model.pt" --metrics-out "$root/train.json" \\
        --remote-hpc --hpc-job-id "$SLURM_JOB_ID"
    "$py" tools/train_kws.py quantize --state "$root/model.pt" --data-root "$train" \\
        --full-calibration --out "$root/max_range" --remote-hpc --hpc-job-id "$SLURM_JOB_ID"
    "$py" tools/kws_calibrate.py --train "$train" --test "$test" \\
        --checkpoint "$root/model.pt" --original "$root/max_range" --out "$root/selected"
    echo "HPC_POOL_READY bins=$bins"
done
'''
        remote(f'mkdir {quote(work + "/tools")}')
        for folder in ('flow', 'results'):
            remote(f'ln -s {quote(v + "/" + folder)} {quote(work + "/" + folder)}')
        remote(f'ln -s {quote(v + "/tools/kws_data.py")} {quote(work + "/tools/kws_data.py")}')
        with ssh.open_sftp() as sftp:
            for name in ('kws_model.py', 'train_kws.py', 'kws_calibrate.py'):
                sftp.put(str(args.repo / 'tools' / name), work + '/tools/' + name)
            with sftp.open(work + '/temporal.sh', 'w') as file:
                file.write(batch)
        job = remote(f'cd {quote(work)} && sbatch --parsable --job-name=epv32-pool --partition={quote(partition)} --cpus-per-task=32 --time=00:35:00 temporal.sh').split(';')[0]
        record.write_text(json.dumps({'job': job, 'work': work}), encoding='utf-8')
        print('Submitted', job, partition, flush=True)

    info = json.loads(record.read_text(encoding='utf-8'))
    job, work = info['job'], info['work']
    out = quote(work + '/slurm-' + job + '.out')
    result = remote(f"squeue --start -j {job} -h -o '%i %P %T %S %R'; squeue -j {job} -h -o '%i %P %T %M %C %R'; sacct -j {job} -X -n -o JobID,State,Elapsed,ExitCode; if test -f {out}; then grep -E '^HPC_POOL_(TRAIN|READY)|^CAL_RESULT' {out} || true; tail -4 {out}; fi")
    print(result.replace(user, '[account]'), flush=True)
    for bins in (1, 2):
        if f'HPC_POOL_READY bins={bins}' not in result:
            continue
        sub = f'pool{bins}'
        dest = base.parent / f'wuzhen_{job}_temporal' / sub
        dest.mkdir(parents=True, exist_ok=True)
        with ssh.open_sftp() as sftp:
            for name in ('model.pt', 'train.json'):
                sftp.get(f'{work}/{sub}/{name}', str(dest / name))
            for name in sftp.listdir(f'{work}/{sub}/selected'):
                sftp.get(f'{work}/{sub}/selected/{name}', str(dest / name))
            for name in ('quant.json', 'quantized.npz'):
                if not (dest / name).exists():
                    sftp.get(f'{work}/{sub}/max_range/{name}', str(dest / name))
        evaluation = json.loads((dest / 'eval.json').read_text(encoding='utf-8'))
        print('Retrieved', sub, evaluation['samples'], evaluation['top1'], evaluation['top1_int8'], flush=True)
