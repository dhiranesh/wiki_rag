# Run in an elevated PowerShell AFTER stopping the RAG API/ingestion processes.
# This relocates the rag_system database's default tablespace, not the PG cluster/WAL.
[CmdletBinding()]
param([string]$StoragePath = 'D:\PostgreSQL\rag_system_tablespace',
      [string]$BackupPath = 'D:\PostgreSQL\backups',
      [string]$PgBin = 'C:\Program Files\PostgreSQL\18\bin',
      [int]$Port = 5432)
$ErrorActionPreference = 'Stop'
if (-not ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'Run this script in an elevated PowerShell.'
}
$StoragePath = [IO.Path]::GetFullPath($StoragePath)
$BackupPath = [IO.Path]::GetFullPath($BackupPath)
if ($StoragePath -notmatch '^D:\\' -or $BackupPath -notmatch '^D:\\' -or $StoragePath -eq 'D:\' -or $BackupPath -eq 'D:\' -or $StoragePath -eq $BackupPath) {
    throw 'Use separate dedicated D: directories.'
}
$psql = Join-Path $PgBin 'psql.exe'
$dump = Join-Path $PgBin 'pg_dump.exe'
$restore = Join-Path $PgBin 'pg_restore.exe'
function Sql([string]$Statement) {
    $result = & $psql -X -h 127.0.0.1 -p $Port -U postgres -d postgres -v ON_ERROR_STOP=1 -At -c $Statement
    if ($LASTEXITCODE -ne 0) { throw 'PostgreSQL command failed.' }
    return $result
}
$server = Sql "SHOW server_version_num"
if ([int]$server -lt 180000 -or [int]$server -ge 190000) { throw 'Port is not PostgreSQL 18.' }
$current = Sql "SELECT pg_tablespace_location(dattablespace) FROM pg_database WHERE datname='rag_system'"
$expected = $StoragePath.Replace('\','/')
if ($current -eq $expected) { Write-Host 'Database already moved.'; return }
if ($current) { throw 'Database already uses a different tablespace; review manually.' }
$sessions = Sql "SELECT count(*) FROM pg_stat_activity WHERE datname='rag_system'"
if ([int]$sessions -ne 0) { throw 'Stop the RAG API and close all rag_system connections, then retry.' }
$custom = Sql "SELECT count(*) FROM pg_tablespace WHERE spcname='rag_system_d'"
if ([int]$custom -ne 0) {
    $existing = Sql "SELECT pg_tablespace_location(oid) FROM pg_tablespace WHERE spcname='rag_system_d'"
    if ($existing -ne $expected) { throw 'Existing tablespace points somewhere else.' }
}
# Backup before changing database placement.
New-Item -ItemType Directory -Force -Path $BackupPath | Out-Null
$backup = Join-Path $BackupPath ("rag_system_" + (Get-Date -Format yyyyMMdd_HHmmss) + ".dump")
& $dump -h 127.0.0.1 -p $Port -U postgres -Fc -f $backup rag_system
if ($LASTEXITCODE -ne 0) { throw 'Backup failed; database not moved.' }
& $restore -l $backup | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'Backup archive could not be read.' }
if ([int]$custom -eq 0) {
    New-Item -ItemType Directory -Force -Path $StoragePath | Out-Null
    if (Get-ChildItem -LiteralPath $StoragePath -Force) { throw 'Tablespace directory is not empty.' }
    $service = Get-CimInstance Win32_Service -Filter "Name='postgresql-x64-18'"
    if (-not $service -or -not $service.StartName) { throw 'PostgreSQL 18 service account not found.' }
    $account = $service.StartName
    if ($account -eq 'LocalSystem') { $account = 'NT AUTHORITY\SYSTEM' }
    & icacls.exe $StoragePath /grant "${account}:(OI)(CI)M"
    if ($LASTEXITCODE -ne 0) { throw 'Tablespace ACL setup failed.' }
    $escaped = $expected.Replace("'","''")
    Sql "CREATE TABLESPACE rag_system_d LOCATION '$escaped'"
}
Sql "ALTER DATABASE rag_system SET TABLESPACE rag_system_d"
Sql "SELECT datname,pg_tablespace_location(dattablespace) FROM pg_database WHERE datname='rag_system'"
& $psql -X -h 127.0.0.1 -p $Port -U postgres -d rag_system -v ON_ERROR_STOP=1 -c "SELECT (SELECT count(*) FROM rag_embeddings) AS dense,(SELECT count(*) FROM rag_sparse_segments) AS sparse,(SELECT count(*) FROM rag_chunks) AS chunks;"
if ($LASTEXITCODE -ne 0) { throw 'Database move completed but verification failed; inspect before restarting.' }
Write-Host "Backup: $backup"
Write-Host 'Database tables and default indexes moved. PostgreSQL instance and WAL remain on C:.'
