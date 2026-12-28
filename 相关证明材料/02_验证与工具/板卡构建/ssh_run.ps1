param(
    [string]$BoardAddress = '192.168.2.99',
    [int[]]$Sample = @(3, 9),
    [string]$ArtifactDirectory,
    [switch]$Upload,
    [switch]$AutoTile,
    [switch]$PaddedInput,
    [switch]$CompareFusion,
    [switch]$PrepackRgb,
    [switch]$LiveImage,
    [string]$LiveImageFolder,
    [string[]]$KwsWav,
    [string]$KwsTestRoot,
    [string]$KwsStreamWav,
    [switch]$KwsMicrophone,
    [string]$KwsTriggerProfile,
    [double]$ClockMHz = 12.5,
    [ValidateSet('native', 'software')]
    [string]$Fallback,
    [string]$CredentialPath
)

$ErrorActionPreference = 'Stop'
if ($PaddedInput -and !$AutoTile) { throw '-PaddedInput requires -AutoTile.' }
if ($CompareFusion -and (!$AutoTile -or $PaddedInput)) { throw '-CompareFusion requires -AutoTile and compact RGB input.' }
if ($PrepackRgb -and (!$AutoTile -or $PaddedInput)) { throw '-PrepackRgb requires -AutoTile and compact RGB input.' }
if ($LiveImage -and (!$AutoTile -or $PaddedInput)) { throw '-LiveImage requires -AutoTile and compact RGB input.' }
if ($LiveImageFolder -and (!$LiveImage -or $LiveImageFolder -notmatch '^epv32-cifar-live-[a-z0-9-]+$')) {
    throw '-LiveImageFolder expects an epv32-cifar-live-* folder and requires -LiveImage.'
}
$sourceCount = @([bool]$KwsWav, [bool]$KwsTestRoot, [bool]$KwsStreamWav, [bool]$KwsMicrophone).Where({$_}).Count
$kwsMode = $sourceCount -gt 0
if ($sourceCount -gt 1) { throw 'Choose one keyword audio source.' }
if ($KwsTriggerProfile -and !($KwsStreamWav -or $KwsMicrophone)) { throw '-KwsTriggerProfile requires streaming audio.' }
if ($kwsMode -and ($AutoTile -or $PSBoundParameters.ContainsKey('Sample'))) { throw 'Keyword replay selects audio instead of CIFAR samples.' }
if ($Fallback -and ($AutoTile -or $kwsMode -or $PSBoundParameters.ContainsKey('Sample'))) { throw '-Fallback selects a single convolution workload.' }
if ($Fallback) { $Fallback = $Fallback.ToLowerInvariant() }
$boardFolder = if ($kwsMode) { 'epv32-kws' } elseif ($CompareFusion) { 'epv32-autotile-fusion' } elseif ($PaddedInput) { 'epv32-autotile-padded' } elseif ($AutoTile) { 'epv32-autotile' } else { 'epv32-pynq' }
if ($PrepackRgb) { $boardFolder += '-prepack' }
if ($LiveImage) { $boardFolder = 'epv32-cifar-live' }
if ($Fallback) { $boardFolder = "epv32-fallback-$Fallback" }
$clockSuffix = if ($ClockMHz -ne 12.5) { $ClockMHz.ToString('G', [Globalization.CultureInfo]::InvariantCulture) + 'mhz' }
if ($clockSuffix) { $boardFolder += "-$clockSuffix" }
if ($LiveImageFolder) { $boardFolder = $LiveImageFolder }
if (!$ArtifactDirectory) {
    $buildFolder = if ($kwsMode) { 'epv32_kws' } elseif ($CompareFusion) { 'epv32_autotile_fusion' } elseif ($PaddedInput) { 'epv32_autotile_padded' } elseif ($AutoTile) { 'epv32_autotile_compare' } else { 'epv32_bram' }
    if ($PrepackRgb) { $buildFolder += '_prepack' }
    if ($LiveImage) { $buildFolder = 'epv32_cifar_live' }
    if ($Fallback) { $buildFolder = "epv32_fallback_$Fallback" }
    if ($clockSuffix) { $buildFolder += "_$clockSuffix" }
    $workDirectory = $env:EPV32_PYNQ_WORKSPACE
    if (!$workDirectory) {
        $workDirectory = Join-Path $PSScriptRoot '../../../03_实验与结果/experiments/PYNQ-Z2'
    }
    $ArtifactDirectory = [IO.Path]::GetFullPath((Join-Path $workDirectory $buildFolder))
}
[object[]]$inputs = if ($KwsTestRoot) {
    @('--test-root', (Resolve-Path -LiteralPath $KwsTestRoot).Path)
} elseif ($KwsStreamWav) {
    @('--stream-wav', (Resolve-Path -LiteralPath $KwsStreamWav).Path)
} elseif ($KwsMicrophone) {
    @('--stream-mic')
} elseif ($KwsWav) {
    foreach ($wav in $KwsWav) { (Resolve-Path -LiteralPath $wav).Path }
} else {
    $Sample
}
if ($KwsTriggerProfile) { $inputs = @($inputs) + @('--trigger-profile', (Resolve-Path -LiteralPath $KwsTriggerProfile).Path) }
$credentialFile = & (Join-Path $PSScriptRoot 'resolve_board_credential.ps1') -CredentialPath $CredentialPath
$credential = Import-Clixml -LiteralPath $credentialFile
$env:EPV32_PYNQ_SSH_PASSWORD = $credential.GetNetworkCredential().Password

try {
    @'
import base64
import os
from pathlib import Path
import re
import shlex
import sys
import time

import paramiko


board, user, artifact_directory, upload, board_folder, script_directory, *inputs = sys.argv[1:]
secret = os.environ.pop('EPV32_PYNQ_SSH_PASSWORD')
destination = f'/home/{user}/{board_folder}'
kws_mode = board_folder.startswith('epv32-kws')
packed = None
streaming = False
stream_wav = None
trigger_profile = None
if board_folder.startswith('epv32-fallback-'):
    arguments = ['--fallback', board_folder.split('-')[2]]
elif kws_mode:
    sys.path.insert(0, str(Path(script_directory).resolve().parents[2] / '02_验证与工具/工具脚本'))
    from kws_data import CLASSES, collect_split, features_from_wav

    arguments = []
    if inputs[0] == '--test-root':
        rows = collect_split(inputs[1], 'test', inputs[1])
        if not rows:
            raise SystemExit('No WAV files in the keyword test set')
        packed = b''.join(features_from_wav(wav).tobytes(order='C') for wav, _ in rows)
        print(f'KWS_TEST_SAMPLES={len(rows)}', flush=True)
        arguments = ['--kws-feature-file', destination + '/test_features.bin']
    elif inputs[0] in ('--stream-wav', '--stream-mic'):
        streaming = True
        stream_wav = inputs[1] if inputs[0] == '--stream-wav' else None
        if '--trigger-profile' in inputs:
            trigger_profile = inputs[-1]
        sys.path.insert(0, str(Path(script_directory).resolve()))
        from kws_stream import stream_keywords
        arguments = ['--kws-stream']
    else:
        for index, wav in enumerate(inputs):
            start = time.perf_counter_ns()
            features = features_from_wav(wav).tobytes(order='C')
            feature_us = (time.perf_counter_ns() - start) // 1000
            print(f"KWS_LOCAL_CLIP={index} WAV={Path(wav).name} FEATURE_US={feature_us}", flush=True)
            arguments += ['--kws-features', base64.b64encode(features).decode('ascii')]
else:
    arguments = [str(int(sample)) for sample in inputs]
sample_args = shlex.join(arguments)

with paramiko.SSHClient() as connection:
    connection.load_system_host_keys(str(Path.home() / '.ssh' / 'known_hosts'))
    connection.connect(board, username=user, password=secret, allow_agent=False, look_for_keys=False, timeout=8)
    if upload == 'True':
        _, status, errors = connection.exec_command(f'mkdir -p {destination}', timeout=10)
        if status.channel.recv_exit_status():
            raise SystemExit(errors.read().decode().strip())
    if upload == 'True' or packed is not None or streaming:
        with connection.open_sftp() as files:
            if upload == 'True':
                for name in ('epv32_pynq.bit', 'epv32_pynq.hwh'):
                    files.put(str(Path(artifact_directory) / name), f'{destination}/{name}')
                if board_folder.startswith('epv32-cifar-live'):
                    manifest = Path(artifact_directory) / 'cifar_input.txt'
                    if manifest.is_file():
                        files.put(str(manifest), f'{destination}/{manifest.name}')
                    else:
                        with files.open(f'{destination}/cifar_input.txt', 'w') as config:
                            config.write('8 24\n')
            files.put(str(Path(script_directory) / 'run_epv32.py'), f'{destination}/run_epv32.py')
            if packed is not None:
                with files.open(destination + '/test_features.bin', 'wb') as feature_file:
                    feature_file.write(packed)

    board_script = (
        "source /etc/profile.d/pynq_venv.sh && source /etc/profile.d/xrt_setup.sh && "
        f'python3 {destination}/run_epv32.py {sample_args} && '
        "cat /sys/class/fpga_manager/fpga0/state"
    )
    command = 'sudo -S -p "" bash -lc ' + shlex.quote(board_script)
    password_input, output, errors = connection.exec_command(command, timeout=60)
    password_input.write(secret + '\n')
    password_input.flush()
    if streaming:
        try:
            stream_keywords(password_input, output, stream_wav, trigger_profile)
        except Exception:
            sys.stderr.write(errors.read().decode(errors='replace'))
            raise
        for line in output:
            sys.stdout.write(line)
        transcript = ''
    elif packed is not None:
        for line in output:
            sys.stdout.write(line)
        transcript = ''
    else:
        transcript = output.read().decode(errors='replace')
        sys.stdout.write(transcript)
    result = output.channel.recv_exit_status()
    if not result and kws_mode and packed is None and not streaming:
        for index, prediction in enumerate(re.findall(r'^MODE EPV cycles=\d+ top1=(\d+)$',
                                                       transcript, re.M)):
            print(f'KWS_RESULT clip={index} predicted={CLASSES[int(prediction)]}')
    sys.stderr.write(errors.read().decode(errors='replace'))
    sys.exit(result)
'@ | python -u - $BoardAddress $credential.UserName $ArtifactDirectory ([string]$Upload.IsPresent) $boardFolder $PSScriptRoot @inputs
    if ($LASTEXITCODE -ne 0) {
        throw "The board command returned $LASTEXITCODE."
    }
} finally {
    Remove-Item Env:EPV32_PYNQ_SSH_PASSWORD -ErrorAction SilentlyContinue
}
