# ResShift on NRP, one run: loader pod -> copy code -> prep+gate -> 5 parallel GPU jobs -> pack -> copy bundle out -> clean up.
# Run from Code (the folder that contains scripts\ and k8s\).
#
#   .\resshift_go.ps1                 everything, in order; safe to re-run (finished work is skipped)
#   .\resshift_go.ps1 -Stage prep     only up to and including the gate
#   .\resshift_go.ps1 -Stage run      only the five GPU jobs (gate must already have passed)
#   .\resshift_go.ps1 -Stage fetch    only pack + copy the bundle out + clean up
#   .\resshift_go.ps1 -Stage status   print where things stand and change nothing
param(
  [ValidateSet("all","prep","run","fetch","status")][string]$Stage = "all",
  [string]$Context = "nautilus",
  [string]$Namespace = "shi-group-ece-advanced"
)
$ErrorActionPreference = "Continue"
$Root = (Get-Location).Path
$Pod  = "fsr-loader"
$GpuJobs = @("fsr-rs-plain","fsr-rs-bp-bsd","fsr-rs-bp-rest","fsr-rs-div2k","fsr-rs-robust")
function K { & kubectl --context $Context -n $Namespace @args }
function Say($m) { Write-Host ("[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $m) }
function Die($m) { Write-Host "STOP: $m" -ForegroundColor Red; exit 1 }
function Exec($cmd) { (($cmd -replace "`r","") + "`n#") | & kubectl --context $Context -n $Namespace exec -i $Pod -- bash -s }

function Ensure-Loader {
  $phase = (K get pod $Pod -o jsonpath="{.status.phase}" 2>$null)
  if ($phase -ne "Running") {
    if ($phase) { K delete pod $Pod --wait=true | Out-Null }
    Say "creating the loader pod"
    K apply -f "$Root\k8s\1-setup\01-loader-pod.yaml" | Out-Null
    K wait --for=condition=Ready pod/$Pod --timeout=300s | Out-Null
  }
  Say "loader pod is running"
}

function Check-Volume {
  Say "checking /work on the volume"
  $out = Exec 'for d in BSD100 Urban100 Set5 Set14 DIV2K_valid_HR; do echo "$d $(find /work/data/$d -name "*.png" 2>/dev/null | wc -l)"; done; ls -d /work/faithful-sr/scripts 2>&1; df -h /work | tail -1'
  $out | ForEach-Object { Write-Host "   $_" }
  if (($out | Where-Object { $_ -match "^(BSD100|Urban100|Set5|Set14|DIV2K_valid_HR) 0$" }) ) { Die "a dataset folder is empty under /work/data. Tell me which one; do not continue." }
  if (-not ($out | Where-Object { $_ -match "faithful-sr/scripts" })) { Die "/work/faithful-sr/scripts does not exist on the volume. Tell me; the repo has to be copied first." }
}

function Copy-Code {
  Say "copying the ResShift scripts into /work/faithful-sr/scripts (line endings made Unix)"
  $stage = Join-Path $Root "_rs_stage"
  if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
  New-Item -ItemType Directory $stage | Out-Null
  $files = "nrp_run.sh","resshift_setup.sh","resshift_on_device.py","run_resshift.py","run_resshift_dial.py","resshift_gate.py","lr_exact.py"
  foreach ($f in $files) {
    $src = Join-Path $Root "scripts\$f"
    if (-not (Test-Path $src)) { Die "missing $src (did the package unzip into this folder?)" }
    $txt = [IO.File]::ReadAllText($src) -replace "`r`n","`n"
    [IO.File]::WriteAllText((Join-Path $stage $f), $txt, (New-Object Text.UTF8Encoding($false)))
  }
  Push-Location $stage
  try { foreach ($f in $files) { K cp $f "${Pod}:/work/faithful-sr/scripts/$f" | Out-Null; if ($LASTEXITCODE) { Die "kubectl cp failed for $f" } } }
  finally { Pop-Location }
  Remove-Item $stage -Recurse -Force
  Exec "chmod +x /work/faithful-sr/scripts/*.sh; ls -la /work/faithful-sr/scripts | grep -i resshift" | ForEach-Object { Write-Host "   $_" }
}

function Job-State($name) {
  $s = (K get job $name -o jsonpath="{.status.succeeded}/{.status.failed}/{.status.active}" 2>$null)
  if (-not $s) { return "absent" }
  $p = $s.Split("/")
  if ($p[0] -eq "1") { return "done" }
  $bo = (K get job $name -o jsonpath="{.spec.backoffLimit}")
  $cond = (K get job $name -o jsonpath="{.status.conditions[?(@.type=='Failed')].status}" 2>$null)
  if ($cond -eq "True") { return "failed" }
  return "running"
}

function Start-Job-Fresh($yaml, $name) {
  K delete job $name --ignore-not-found --wait=true | Out-Null
  K apply -f "$Root\k8s\8-resshift\$yaml" | Out-Null
  Say "started $name"
}

function Wait-Jobs($names) {
  while ($true) {
    $st = @{}; foreach ($n in $names) { $st[$n] = Job-State $n }
    Say (($names | ForEach-Object { "$_=$($st[$_])" }) -join "  ")
    if (($st.Values | Where-Object { $_ -eq "failed" })) { return $st }
    if (-not ($st.Values | Where-Object { $_ -ne "done" })) { return $st }
    Start-Sleep -Seconds 120
  }
}

function Gate-Verdict {
  $v = Exec "cat /work/results/gate_ResShiftD/gate_verdict.json 2>/dev/null"
  return ($v -join "`n")
}

function Do-Prep {
  Ensure-Loader; Check-Volume; Copy-Code
  $v = Gate-Verdict
  if ($v -match '"gate": "PASS"') { Say "gate already passed on a previous run; skipping prep"; return }
  Start-Job-Fresh "80-prep.yaml" "fsr-rs-prep"
  $st = Wait-Jobs @("fsr-rs-prep")
  $v = Gate-Verdict
  Write-Host $v
  if ($st["fsr-rs-prep"] -ne "done" -or $v -notmatch '"gate": "PASS"') {
    Say "---- last lines of the prep log ----"
    Exec "tail -n 40 /work/logs/resshift-gate_ResShiftD.log 2>/dev/null; tail -n 25 /work/logs/resshift-setup_ResShiftD.log 2>/dev/null" | ForEach-Object { Write-Host "   $_" }
    Die "the gate did not pass. Nothing expensive was started. Send me the lines above."
  }
  Say "GATE PASSED"
}

function Do-Run {
  Ensure-Loader
  if ((Gate-Verdict) -notmatch '"gate": "PASS"') { Die "no passed gate on the volume. Run: .\resshift_go.ps1 -Stage prep" }
  $y = @{ "fsr-rs-plain"="81-plain.yaml"; "fsr-rs-bp-bsd"="82-bp-bsd100.yaml"; "fsr-rs-bp-rest"="83-bp-rest.yaml"; "fsr-rs-div2k"="84-div2k.yaml"; "fsr-rs-robust"="85-robust.yaml" }
  foreach ($n in $GpuJobs) { if ((Job-State $n) -ne "done") { Start-Job-Fresh $y[$n] $n } else { Say "$n already done" } }
  $st = Wait-Jobs $GpuJobs
  if ($st.Values | Where-Object { $_ -eq "failed" }) { Say "a job failed. Re-running this stage resumes it (finished images are skipped). Logs: /work/logs on the volume." ; Die "at least one job failed: $(($st.GetEnumerator() | Where-Object {$_.Value -eq 'failed'} | ForEach-Object {$_.Key}) -join ', ')" }
  Say "all five GPU jobs finished"
}

function Do-Fetch {
  Ensure-Loader
  Start-Job-Fresh "86-pack.yaml" "fsr-rs-pack"
  $st = Wait-Jobs @("fsr-rs-pack")
  if ($st["fsr-rs-pack"] -ne "done") { Die "pack job failed" }
  $dest = Join-Path $Root "..\Results\raw"
  New-Item -ItemType Directory -Force $dest | Out-Null
  Push-Location $dest
  try {
    K cp "${Pod}:/work/out/ResShiftD_bundle.tgz" "ResShiftD_bundle.tgz" | Out-Null
    if ($LASTEXITCODE -or -not (Test-Path "ResShiftD_bundle.tgz")) { Die "copy of the bundle failed" }
    $mb = [math]::Round((Get-Item "ResShiftD_bundle.tgz").Length / 1MB, 1); Say "bundle copied: $mb MB"
    if (Test-Path "ResShiftD_final") { Remove-Item "ResShiftD_final" -Recurse -Force }
    New-Item -ItemType Directory "ResShiftD_final" | Out-Null
    tar -xzf "ResShiftD_bundle.tgz" -C "ResShiftD_final"
    if ($LASTEXITCODE) { Die "unpacking failed" }
    $n = (Get-ChildItem "ResShiftD_final\results\final_ResShiftD" -Recurse -Filter *.json | Measure-Object).Count
    Say "unpacked: $n result files under Results\raw\ResShiftD_final"
  } finally { Pop-Location }
  Say "cleaning up on the cluster"
  foreach ($n in $GpuJobs + @("fsr-rs-prep","fsr-rs-pack")) { K delete job $n --ignore-not-found --wait=false | Out-Null }
  K delete pod $Pod --ignore-not-found --wait=false | Out-Null
  Say "jobs and loader pod deleted (the volume and its files stay). Done."
}

function Do-Status {
  K get pods,jobs 2>&1 | ForEach-Object { Write-Host $_ }
  foreach ($n in $GpuJobs + @("fsr-rs-prep")) { Say "$n : $(Job-State $n)" }
  if ((K get pod $Pod -o jsonpath="{.status.phase}" 2>$null) -eq "Running") {
    Say "gate: $((Gate-Verdict) -replace '\s+',' ' | Select-Object -First 1)"
    Exec 'for d in /work/results/final_ResShiftD/*/*; do echo "$d $(ls $d | wc -l)"; done 2>/dev/null' | ForEach-Object { Write-Host "   $_" }
  }
}

switch ($Stage) {
  "status" { Do-Status }
  "prep"   { Do-Prep }
  "run"    { Do-Run }
  "fetch"  { Do-Fetch }
  "all"    { Do-Prep; Do-Run; Do-Fetch }
}
