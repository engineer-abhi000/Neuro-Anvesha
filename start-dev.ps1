#Requires -Version 5.1
<#
.SYNOPSIS
Starts the installed NeuroAnvesha demo stack, or reuses matching healthy services.
.DESCRIPTION
Never kills a process or rewrites database/model artifacts. Logs are kept under
backend/var/dev-startup. Database passwords exist only in process memory and the
backend child process environment; they are never put in commands or log files.
#>
[CmdletBinding()]
param(
    [ValidateRange(15, 600)][int]$TimeoutSeconds = 180,
    [switch]$NoBrowser
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$repoRoot = $PSScriptRoot
$identity = 'f57ecac7-39a3-4508-80ea-c291be455f4e'
$checkpointHash = 'df810631be9def78ff531d16473258e90b154597c1558ca7ddb8b8e3369b7fd0'
$checkpoint = Join-Path $env:USERPROFILE 'NeuroAnvesha-Experiments\objective1\efficientnet_b0_baseline\serving\obj1-efficientnet-b0-real-20261113-resume-v2-serving-v1.pt'
$python = Join-Path $repoRoot 'ai-service\.venv\Scripts\python.exe'
$dbName = 'neuroanvesha_demo_test'
$dbUser = 'neuro'
$dbPassword = $null
$phase = 'Preflight'
$logRoot = Join-Path $repoRoot ('backend\var\dev-startup\' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + $PID)
$started = @()
$catalogPath = Join-Path $repoRoot 'ai-service\configs\demo-serving.json'
$catalog = Get-Content -Raw -LiteralPath $catalogPath | ConvertFrom-Json

function Get-Json([string]$Url) {
    Invoke-RestMethod -Uri $Url -TimeoutSec 5 -ErrorAction Stop
}

function Test-Port([int]$Port) {
    foreach ($address in @('127.0.0.1', '::1')) {
        $client = [Net.Sockets.TcpClient]::new()
        try {
            $task = $client.ConnectAsync($address, $Port)
            if ($task.Wait(500) -and $client.Connected) { return $true }
        } catch { } finally { $client.Dispose() }
    }
    # Binding all interfaces also detects listeners that do not answer HTTP.
    $listener = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Any, $Port)
    $listener.ExclusiveAddressUse = $true
    try { $listener.Start(); return $false }
    catch [Net.Sockets.SocketException] { return $true }
    finally { $listener.Stop() }
}

function Assert-Ai {
    $s = Get-Json 'http://127.0.0.1:8000/api/v1/model/status'
    if ($s.loaded -ne $true -or $s.inference_available -ne $true -or
        $s.model_name -ne 'efficientnet_b0' -or $s.device -ne 'cpu') {
        throw 'FastAPI is not ready with EfficientNet-B0 on CPU.'
    }
    # Older status APIs intentionally fail this check: architecture alone is insufficient.
    if (-not $s.PSObject.Properties['model_version_id'] -or
        -not $s.PSObject.Properties['checkpoint_sha256'] -or
        $s.model_version_id -ne $identity -or $s.checkpoint_sha256 -ne $checkpointHash) {
        throw 'FastAPI model UUID or checkpoint SHA-256 does not match the verified serving artifact.'
    }
    if (($s.class_names -join ',') -ne 'glioma,meningioma,pituitary_tumor,no_tumor' -or
        ($s.input_dimensions -join ',') -ne '3,224,224') {
        throw 'FastAPI class order or input dimensions do not match.'
    }
    if (-not $s.PSObject.Properties['models']) { throw 'FastAPI is not running the multi-model serving catalog.' }
    foreach ($entry in $catalog.models) {
        $matches = @($s.models | Where-Object { $_.model_version_id -eq $entry.model_version_id })
        if ($matches.Count -ne 1) { throw "FastAPI is missing model $($entry.architecture)." }
        $model = $matches[0]
        if (-not $model.loaded -or -not $model.inference_available -or $model.device -ne 'cpu' -or
            $model.model_name -ne $entry.architecture -or $model.checkpoint_sha256 -ne $entry.sha256 -or
            ($model.class_names -join ',') -ne 'glioma,meningioma,pituitary_tumor,no_tumor' -or
            ($model.input_dimensions -join ',') -ne '3,224,224') { throw "FastAPI catalog mismatch: $($entry.architecture)." }
    }
}

function Assert-Models([string]$BaseUrl) {
    $response = Get-Json "$BaseUrl/api/v1/models"
    foreach ($entry in $catalog.models) {
    $rows = @($response.items | Where-Object { $_.id -eq $entry.model_version_id })
    if ($rows.Count -ne 1) { throw 'Expected model UUID is absent from the models API.' }
    $row = $rows[0]
    if ($row.status -ne 'active' -or $row.architecture -ne $entry.architecture -or
        $row.version -ne $entry.version -or
        $row.checkpointReference -ne [Environment]::ExpandEnvironmentVariables($entry.checkpoint) -or
        $row.preprocessingVersion -ne 'objective1-exif-rgb-bilinear224-mean0.5-std0.5-v1' -or
        $row.classMapping.glioma -ne '0' -or $row.classMapping.meningioma -ne '1' -or
        $row.classMapping.pituitary_tumor -ne '2' -or $row.classMapping.no_tumor -ne '3') {
        throw 'Registry row is inactive or does not match the verified serving configuration.'
    }
    }
}

function Assert-Frontend {
    $page = Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:5173/' -TimeoutSec 5
    if ($page.StatusCode -ne 200 -or $page.Content -notmatch '/@vite/client' -or
        $page.Content -notmatch '/src/main.jsx') {
        throw 'Port 5173 is not serving the expected React/Vite entry page.'
    }
    Assert-Models 'http://127.0.0.1:5173'
}

function Show-LogTail([string]$Name) {
    foreach ($suffix in @('stdout', 'stderr')) {
        $path = Join-Path $logRoot "$Name.$suffix.log"
        if (Test-Path -LiteralPath $path) {
            Write-Host "--- $path ---"
            Get-Content -LiteralPath $path -Tail 20 | ForEach-Object {
                $line = [string]$_
                if ($dbPassword) { $line = $line.Replace($dbPassword, '[REDACTED]') }
                Write-Host $line
            }
        }
    }
}

function Start-Logged([string]$Name, [string]$File, [string[]]$Arguments,
                      [string]$Directory, [hashtable]$Environment) {
    $old = @{}
    try {
        foreach ($key in $Environment.Keys) {
            $old[$key] = [Environment]::GetEnvironmentVariable($key, 'Process')
            [Environment]::SetEnvironmentVariable($key, $Environment[$key], 'Process')
        }
        $process = Start-Process -FilePath $File -ArgumentList $Arguments -WorkingDirectory $Directory `
            -WindowStyle Hidden -RedirectStandardOutput (Join-Path $logRoot "$Name.stdout.log") `
            -RedirectStandardError (Join-Path $logRoot "$Name.stderr.log") -PassThru
        Write-Host "Started $Name (PID $($process.Id)). Logs: $logRoot\$Name.*.log"
        return $process
    } finally {
        foreach ($key in $old.Keys) { [Environment]::SetEnvironmentVariable($key, $old[$key], 'Process') }
    }
}

function Ensure-App([string]$Name, [int]$Port, [scriptblock]$Check, [scriptblock]$Launch) {
    if (Test-Port $Port) {
        try {
            & $Check
            Write-Host "Reusing healthy $Name on port $Port (no new service logs created)."
            $previousLog = Get-ChildItem -LiteralPath (Join-Path $repoRoot 'backend\var\dev-startup') `
                -Filter "$Name.stderr.log" -Recurse -ErrorAction SilentlyContinue |
                Sort-Object LastWriteTime -Descending | Select-Object -First 1
            if ($previousLog) { Write-Host "Latest launcher logs for ${Name}: $($previousLog.DirectoryName)\$Name.*.log" }
            else { Write-Host 'This process was started elsewhere; its logs remain with its original launcher.' }
            return
        }
        catch {
            throw "Port conflict: $Name port $Port is occupied but fails its expected checks: $($_.Exception.Message) No process was stopped. Stop or reconfigure that process yourself, then rerun."
        }
    }
    $process = & $Launch
    $script:started += "$Name (PID $($process.Id))"
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    $lastError = 'No response yet.'
    do {
        try { & $Check; Write-Host "$Name is ready on port $Port."; return }
        catch { $lastError = $_.Exception.Message }
        $process.Refresh()
        if ($process.HasExited) {
            Show-LogTail $Name
            throw "$Name exited with code $($process.ExitCode). $lastError"
        }
        Start-Sleep -Seconds 1
    } while ((Get-Date) -lt $deadline)
    Show-LogTail $Name
    throw "$Name did not become ready within $TimeoutSeconds seconds. $lastError"
}

function Invoke-DbCheck([AllowNull()][string]$Password) {
    $oldPreference = $ErrorActionPreference
    $oldPassword = [Environment]::GetEnvironmentVariable('PGPASSWORD', 'Process')
    $oldTimeout = [Environment]::GetEnvironmentVariable('PGCONNECT_TIMEOUT', 'Process')
    try {
        [Environment]::SetEnvironmentVariable('PGPASSWORD', $Password, 'Process')
        $env:PGCONNECT_TIMEOUT = '5'
        # Windows PowerShell wraps native stderr as ErrorRecords. Capture it for
        # authentication retry instead of terminating before the exit-code check.
        $ErrorActionPreference = 'Continue'
        $output = & $psql -w -h localhost -p 5432 -U $dbUser -d $dbName -X -A -t `
            -v ON_ERROR_STOP=1 -c "SELECT current_database() || '|' || current_user;" 2>&1
        $ok = $LASTEXITCODE -eq 0
        $message = ($output | ForEach-Object { [string]$_ }) -join "`n"
        if ($Password) { $message = $message.Replace($Password, '[REDACTED]') }
        return @{ Success = $ok -and $message.Trim() -eq "$dbName|$dbUser"; Message = $message }
    } finally {
        $ErrorActionPreference = $oldPreference
        [Environment]::SetEnvironmentVariable('PGPASSWORD', $oldPassword, 'Process')
        [Environment]::SetEnvironmentVariable('PGCONNECT_TIMEOUT', $oldTimeout, 'Process')
    }
}

try {
    New-Item -ItemType Directory -Path $logRoot -Force | Out-Null
    Write-Host "NeuroAnvesha demo startup. Logs: $logRoot"
    foreach ($path in @($python, $checkpoint)) {
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Required file missing: $path" }
    }
    if ((Get-FileHash -LiteralPath $checkpoint -Algorithm SHA256).Hash.ToLowerInvariant() -ne $checkpointHash) {
        throw 'Serving checkpoint SHA-256 mismatch. No service was started.'
    }
    foreach ($entry in $catalog.models) {
        $artifact = [Environment]::ExpandEnvironmentVariables($entry.checkpoint)
        if ((Get-FileHash -LiteralPath $artifact -Algorithm SHA256).Hash.ToLowerInvariant() -ne $entry.sha256) {
            throw "Serving checkpoint hash mismatch: $($entry.architecture)"
        }
    }
    $maven = (Get-Command mvn.cmd -ErrorAction Stop).Source
    $npm = (Get-Command npm.cmd -ErrorAction Stop).Source
    $psql = Join-Path $env:ProgramFiles 'PostgreSQL\17\bin\psql.exe'
    if (-not (Test-Path -LiteralPath $psql)) { throw "Installed PostgreSQL 17 client missing: $psql" }

    $phase = 'PostgreSQL'
    $service = Get-Service -Name 'postgresql-x64-17' -ErrorAction Stop
    if ($service.Status -ne 'Running') {
        Write-Host 'Starting installed service postgresql-x64-17...'
        try {
            Start-Service -Name $service.Name -ErrorAction Stop
            $service.WaitForStatus([ServiceProcess.ServiceControllerStatus]::Running, [TimeSpan]::FromSeconds(30))
        } catch { throw "Cannot start postgresql-x64-17: $($_.Exception.Message) Start it using an authorized Windows service control, then rerun." }
    }
    # Prefer an existing process credential, otherwise the repository's current
    # configured local default. Do not echo, persist, or pass either on a command line.
    $dbPassword = [Environment]::GetEnvironmentVariable('DATABASE_PASSWORD', 'Process')
    if (-not $dbPassword) {
        $configuration = Get-Content -Raw -LiteralPath (Join-Path $repoRoot 'backend\src\main\resources\application.yml')
        $match = [regex]::Match($configuration, 'password:\s*\$\{DATABASE_PASSWORD:([^}]+)\}')
        if ($match.Success) { $dbPassword = $match.Groups[1].Value }
        $configuration = $null
        $match = $null
    }
    $dbCheck = Invoke-DbCheck $dbPassword
    if (-not $dbCheck.Success) {
        if ($dbCheck.Message -notmatch 'password authentication failed|no password supplied') {
            throw "Demo database check failed: $($dbCheck.Message)"
        }
        $securePassword = Read-Host "Password for $dbUser on localhost:5432/$dbName" -AsSecureString
        try { $dbPassword = [Net.NetworkCredential]::new('', $securePassword).Password }
        finally { $securePassword.Dispose(); $securePassword = $null }
        $dbCheck = Invoke-DbCheck $dbPassword
        if (-not $dbCheck.Success) { throw "Demo database check failed: $($dbCheck.Message)" }
    }
    Write-Host "PostgreSQL reachable: localhost:5432/$dbName as $dbUser."

    $phase = 'FastAPI'
    Ensure-App 'FastAPI' 8000 { Assert-Ai } {
        Start-Logged 'FastAPI' $python @('-m','uvicorn','app.main:app','--host','127.0.0.1','--port','8000') `
            (Join-Path $repoRoot 'ai-service') @{
                NEUROANVESHA_MODEL_CHECKPOINT = $checkpoint
                NEUROANVESHA_MODEL_CHECKPOINT_SHA256 = $checkpointHash
                NEUROANVESHA_MODEL_DEVICE = 'cpu'
                NEUROANVESHA_MODEL_REGISTRY = $catalogPath
            }
    }

    $phase = 'Spring Boot'
    Ensure-App 'SpringBoot' 8080 { Assert-Models 'http://127.0.0.1:8080' } {
        Start-Logged 'SpringBoot' $env:ComSpec @('/d','/s','/c', ('""' + $maven + '" -o spring-boot:run"')) `
            (Join-Path $repoRoot 'backend') @{
                DATABASE_URL = 'jdbc:postgresql://localhost:5432/neuroanvesha_demo_test'
                DATABASE_USERNAME = $dbUser
                DATABASE_PASSWORD = $dbPassword
                AI_SERVICE_BASE_URL = 'http://127.0.0.1:8000'
                AI_SERVICE_CONNECT_TIMEOUT = '2s'
                AI_SERVICE_READ_TIMEOUT = '60s'
                MRI_STORAGE_ROOT = (Join-Path $repoRoot 'backend\var\mri')
                FRONTEND_ORIGIN = 'http://127.0.0.1:5173'
                SERVER_PORT = '8080'
            }
    }

    $phase = 'React/Vite'
    Ensure-App 'Frontend' 5173 { Assert-Frontend } {
        Start-Logged 'Frontend' $env:ComSpec @('/d','/s','/c', ('""' + $npm + '" run dev -- --host 127.0.0.1 --port 5173 --strictPort"')) `
            (Join-Path $repoRoot 'frontend') @{ VITE_API_BASE_URL = '/api/v1' }
    }
    Write-Host "Ready: http://127.0.0.1:5173/ (models: $($catalog.models.architecture -join ', '))"
    if (-not $NoBrowser) {
        $phase = 'Browser'
        Start-Process 'http://127.0.0.1:5173/'
    }
} catch {
    $message = $_.Exception.Message
    if ($dbPassword) { $message = $message.Replace($dbPassword, '[REDACTED]') }
    Write-Host "STARTUP FAILED [$phase]: $message" -ForegroundColor Red
    Write-Host "Startup logs: $logRoot"
    if ($started.Count) { Write-Host "Left running (no process killed): $($started -join ', ')" }
    exit 1
} finally {
    $dbPassword = $null
}
