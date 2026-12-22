# Run from an elevated PowerShell to allow read-only PostgreSQL retrieval from
# the current private Wi-Fi subnet. Generated credentials stay under storage/.
[CmdletBinding()]
param(
    [string]$LanIp = '10.10.130.111',
    [string]$LanSubnet = '10.10.130.0/24',
    [switch]$CheckOnly
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$pgBin = 'C:\Program Files\PostgreSQL\18\bin'
$psql = Join-Path $pgBin 'psql.exe'
$dataDir = 'C:\Program Files\PostgreSQL\18\data'
$hba = Join-Path $dataDir 'pg_hba.conf'
$secretsDir = Join-Path $repo 'storage\network'
$credentialPath = Join-Path $secretsDir 'rag_lan_reader.json'
$caPath = Join-Path $secretsDir 'rag_lan_ca.crt'
$errorLog = Join-Path $secretsDir 'setup_error.log'
$hbaRule = "hostssl rag_system rag_lan_reader $LanSubnet scram-sha-256"
trap {
    if (Test-Path -LiteralPath $secretsDir) {
        $_.Exception.Message | Add-Content -LiteralPath $errorLog
    }
    Remove-Item Env:PGPASSWORD -ErrorAction SilentlyContinue
    Remove-Item Env:PGSSLMODE -ErrorAction SilentlyContinue
    Remove-Item Env:PGSSLROOTCERT -ErrorAction SilentlyContinue
    break
}
$env:PGPASSWORD = & python -c "import sys; sys.path.insert(0, r'$repo'); from backend.config import get_backend_config; print(get_backend_config().db_password)"
if ($LASTEXITCODE -ne 0 -or -not $env:PGPASSWORD) {
    throw 'Could not load the local PostgreSQL password from backend/.env.'
}

function Invoke-Sql([string]$Statement, [string]$Database = 'rag_system') {
    $result = ($Statement + "`n") | & $psql -X -w -v ON_ERROR_STOP=1 -A -t `
        -h 127.0.0.1 -p 5432 -U postgres -d $Database
    if ($LASTEXITCODE -ne 0) { throw 'PostgreSQL command failed.' }
    return ($result | Out-String).Trim()
}

if (-not (Test-Path -LiteralPath $psql) -or -not (Test-Path -LiteralPath $hba)) {
    throw 'Expected PostgreSQL 18 files are missing.'
}
$addresses = @(Get-NetIPAddress -InterfaceAlias 'Wi-Fi' -AddressFamily IPv4 -ErrorAction Stop |
    Select-Object -ExpandProperty IPAddress)
if ($LanIp -notin $addresses) { throw "Wi-Fi does not currently have $LanIp." }
if ((Invoke-Sql 'SHOW listen_addresses') -ne '*') {
    throw 'PostgreSQL is not listening on the LAN; inspect listen_addresses first.'
}
if ((Invoke-Sql 'SHOW password_encryption') -ne 'scram-sha-256') {
    throw 'PostgreSQL is not configured for SCRAM password storage.'
}
$service = Get-CimInstance Win32_Service -Filter "Name='postgresql-x64-18'"
if (-not $service -or $service.State -ne 'Running') { throw 'PostgreSQL 18 service is not running.' }
Write-Host "Preflight: PostgreSQL 18 on $LanIp; clients $LanSubnet; Wi-Fi only."
if ($CheckOnly) {
    Remove-Item Env:PGPASSWORD -ErrorAction SilentlyContinue
    return
}
if (-not ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'Run this script in an elevated PowerShell.'
}

New-Item -ItemType Directory -Force -Path $secretsDir | Out-Null
$currentSid = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value
& icacls.exe $secretsDir /inheritance:r /grant:r `
    "*${currentSid}:(OI)(CI)F" '*S-1-5-32-544:(OI)(CI)F' '*S-1-5-18:(OI)(CI)F' | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'Could not restrict credential directory ACL.' }

& python (Join-Path $PSScriptRoot 'generate_postgres_lan_tls.py') `
    --data-dir $dataDir --secrets-dir $secretsDir --ip $LanIp
if ($LASTEXITCODE -ne 0) { throw 'TLS certificate generation failed.' }
& icacls.exe (Join-Path $dataDir 'server.key') /inheritance:r /grant:r `
    '*S-1-5-20:R' '*S-1-5-18:F' '*S-1-5-32-544:F' | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'Could not restrict PostgreSQL server key ACL.' }

if (Test-Path -LiteralPath $credentialPath) {
    $password = (Get-Content -LiteralPath $credentialPath -Raw | ConvertFrom-Json).password
} else {
    $random = New-Object byte[] 36
    $rng = [Security.Cryptography.RandomNumberGenerator]::Create()
    try { $rng.GetBytes($random) } finally { $rng.Dispose() }
    $password = [Convert]::ToBase64String($random).TrimEnd('=').Replace('+','-').Replace('/','_')
}
if ($password -notmatch '^[A-Za-z0-9_-]{40,}$') { throw 'Invalid generated password.' }
$roleExists = Invoke-Sql "SELECT count(*) FROM pg_roles WHERE rolname='rag_lan_reader'"
if ($roleExists -eq '0') {
    Invoke-Sql "CREATE ROLE rag_lan_reader LOGIN PASSWORD '$password' NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION CONNECTION LIMIT 10;" | Out-Null
} else {
    Invoke-Sql "ALTER ROLE rag_lan_reader PASSWORD '$password';" | Out-Null
}
Invoke-Sql @'
ALTER ROLE rag_lan_reader SET default_transaction_read_only = on;
GRANT CONNECT ON DATABASE rag_system TO rag_lan_reader;
GRANT USAGE ON SCHEMA public TO rag_lan_reader;
GRANT SELECT ON public.rag_documents, public.rag_chunks,
    public.rag_embeddings, public.rag_sparse_segments TO rag_lan_reader;
GRANT EXECUTE ON FUNCTION public.rag_bm25(text,text,integer,double precision,double precision),
    public.rag_dense_search(vector,text,integer),
    public.rag_hybrid_search(text,vector,text,integer) TO rag_lan_reader;
'@ | Out-Null
foreach ($table in @('rag_images','rag_image_chunk_map','rag_image_embeddings')) {
    if (Invoke-Sql "SELECT to_regclass('public.$table')" ) {
        Invoke-Sql "GRANT SELECT ON public.$table TO rag_lan_reader;" | Out-Null
    }
}

if ((Invoke-Sql 'SHOW ssl') -ne 'on') {
    Invoke-Sql "ALTER SYSTEM SET ssl = 'on';" | Out-Null
}
if (-not ((Get-Content -LiteralPath $hba) -contains $hbaRule)) {
    $backup = Join-Path $secretsDir ("pg_hba_" + (Get-Date -Format yyyyMMdd_HHmmss) + '.conf')
    Copy-Item -LiteralPath $hba -Destination $backup
    Add-Content -LiteralPath $hba -Encoding ascii -Value "`n# RAG read-only LAN access`n$hbaRule"
    Write-Host "Saved pg_hba.conf backup: $backup"
}
if ((Invoke-Sql 'SELECT pg_reload_conf()') -ne 't') { throw 'PostgreSQL config reload failed.' }
if ((Invoke-Sql 'SELECT count(*) FROM pg_hba_file_rules WHERE error IS NOT NULL') -ne '0') {
    throw 'PostgreSQL reports an invalid pg_hba.conf rule.'
}
if ((Invoke-Sql 'SHOW ssl') -ne 'on') { throw 'PostgreSQL TLS did not activate.' }

$credentials = [ordered]@{
    host = $LanIp; port = 5432; database = 'rag_system'; user = 'rag_lan_reader'
    password = $password; sslmode = 'verify-full'; sslrootcert = $caPath
}
$credentials | ConvertTo-Json | Set-Content -LiteralPath $credentialPath -Encoding utf8

if (-not (Get-NetFirewallRule -Name 'RAG-PostgreSQL-LAN' -ErrorAction SilentlyContinue)) {
    New-NetFirewallRule -Name 'RAG-PostgreSQL-LAN' -DisplayName 'RAG PostgreSQL Wi-Fi LAN' `
        -Direction Inbound -Action Allow -Protocol TCP -LocalPort 5432 `
        -LocalAddress $LanIp -RemoteAddress $LanSubnet -InterfaceAlias 'Wi-Fi' `
        -Profile Private | Out-Null
}

try {
    $env:PGPASSWORD = $password
    $env:PGSSLMODE = 'verify-full'
    $env:PGSSLROOTCERT = $caPath
    $test = & $psql -X -w -A -t -h $LanIp -p 5432 -U rag_lan_reader -d rag_system `
        -c "SELECT current_user,(SELECT ssl FROM pg_stat_ssl WHERE pid=pg_backend_pid()),has_table_privilege(current_user,'public.rag_chunks','SELECT'),has_table_privilege(current_user,'public.rag_chunks','INSERT');"
    if ($LASTEXITCODE -ne 0 -or ($test | Out-String).Trim() -ne 'rag_lan_reader|t|t|f') {
        throw "LAN TLS/read-only test failed: $test"
    }
} finally {
    Remove-Item Env:PGPASSWORD -ErrorAction SilentlyContinue
    Remove-Item Env:PGSSLMODE -ErrorAction SilentlyContinue
    Remove-Item Env:PGSSLROOTCERT -ErrorAction SilentlyContinue
}
Write-Host "Verified TLS read-only login at $LanIp`:5432."
Write-Host "Client credentials: $credentialPath"
Write-Host "Client CA certificate: $caPath"
