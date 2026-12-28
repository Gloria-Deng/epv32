"""提交并查询超算上的 KWS 校准作业。"""
import argparse
import json
import re
import shlex
from pathlib import Path

import paramiko

p = argparse.ArgumentParser()
p.add_argument('mode', choices=['submit', 'status'])
args = p.parse_args()
base = Path(__file__).resolve().parent
account_dir = Path('D:/Desktop/超算/国家超算中心')
contents = next(account_dir.glob('*第二账号*.md')).read_text(encoding='utf-8-sig')
line = next(line for line in contents.splitlines() if line.startswith('ssh -i '))
port, user, host = re.search(r'-p\s+(\d+)\s+([^\s@]+)@([\w.-]+)', line).groups()
original = json.loads((base / 'wuzhen_job_location.json').read_text(encoding='utf-8-sig'))
revision = json.loads((base / 'wuzhen_balanced_job_location.json').read_text(encoding='utf-8-sig'))
record = base / 'wuzhen_calibration_job_location.json'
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
            raise RuntimeError('Calibration job already submitted')
        partition = remote(f"sacct -j {revision['job']} -X -n -P -o Partition").splitlines()[0].rstrip('|')
        work = remote('mktemp -d "$HOME/epv32-kws-calibration-20261202.XXXXXX"')
        o, v = original['work'], revision['work']
        invoke = shlex.join([original['python'], './calibrate_search.py', '--train', o + '/data/train',
                             '--test', o + '/data/test', '--checkpoint', v + '/balanced/model.pt',
                             '--original', v + '/balanced', '--out', './selected'])
        batch = ('#!/usr/bin/env bash\nset -euo pipefail\ncd "$SLURM_SUBMIT_DIR"\n'
                 'export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1\n'
                 f'export PYTHONPATH={quote(o + "/deps")}\n{invoke}\n')
        for folder in ('tools', 'flow', 'results'):
            remote(f'ln -s {quote(v + "/" + folder)} {quote(work + "/" + folder)}')
        with ssh.open_sftp() as sftp:
            sftp.put(str(base / 'calibrate_search.py'), work + '/calibrate_search.py')
            with sftp.open(work + '/calibration.sh', 'w') as f:
                f.write(batch)
        job = remote(f'cd {quote(work)} && sbatch --parsable --job-name=epv32-kws-cal --partition={quote(partition)} --cpus-per-task=32 --time=00:30:00 calibration.sh').split(';')[0]
        record.write_text(json.dumps({'job': job, 'work': work}), encoding='utf-8')
        print('Submitted', job, partition, flush=True)

    info = json.loads(record.read_text(encoding='utf-8'))
    job, work = info['job'], info['work']
    out = quote(work + '/slurm-' + job + '.out')
    result = remote(f"squeue --start -j {job} -h -o '%i %P %T %S %R'; squeue -j {job} -h -o '%i %P %T %M %C %R'; sacct -j {job} -X -n -o JobID,State,Elapsed,ExitCode; if test -f {out}; then tail -8 {out}; fi")
    print(result.replace(user, '[account]'), flush=True)
    if 'CAL_RESULT ' in result and 'COMPLETED' in result:
        dest = base.parent / f'wuzhen_{job}_calibration'
        dest.mkdir(exist_ok=True)
        with ssh.open_sftp() as sftp:
            for name in sftp.listdir(work + '/selected'):
                sftp.get(work + '/selected/' + name, str(dest / name))
        print('Retrieved', dest.name, flush=True)
