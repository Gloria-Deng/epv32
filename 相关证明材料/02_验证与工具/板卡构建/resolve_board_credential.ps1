param([string]$CredentialPath)

if (!$CredentialPath) {
    $folder = Get-Item -LiteralPath $PSScriptRoot
    while ($folder) {
        $candidate = Join-Path $folder.FullName '05_本机凭据/board-ssh.xml'
        if (!(Test-Path -LiteralPath $candidate -PathType Leaf)) {
            $candidate = Join-Path $folder.FullName '04_本机运行/本机配置/board-ssh.xml'
        }
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            $CredentialPath = $candidate
            break
        }
        $folder = $folder.Parent
    }
    if (!$CredentialPath) {
        $CredentialPath = Join-Path $env:LOCALAPPDATA 'EPV32-PYNQ-Z2/board-ssh.xml'
    }
}

if (!(Test-Path -LiteralPath $CredentialPath -PathType Leaf)) {
    throw '请按 PYNQ-Z2 首次连接说明保存板卡登录信息，或通过 -CredentialPath 指定已有文件。'
}
(Resolve-Path -LiteralPath $CredentialPath).Path
