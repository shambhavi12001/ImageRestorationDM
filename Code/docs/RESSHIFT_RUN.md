# ResShift at full equivalence: one NRP run

What it produces: pretrained ResShift (bicsr x4, 4 steps) on the same protocol as A and Av.
- Strength dial s = 0.25, 0.5, 0.75, 1.0 (NFE 1 to 4; s = 0 is bicubic, written for both arms). s = 1.0 is ResShift's own chain.
- Plain arm and back-projection arm ("ResShift + bp (latent, with a final pixel projection)"; not identical to ours).
- BSD100, Urban100, Set5, Set14, DIV2K (crop 1024, 20 images), 5 seeds.
- Robustness: 50 BSD100 images, 3 seeds, s = 0.5 and 1.0, both arms, blur1.0 / noise10 / jpeg30.
- Seconds measured on the cluster GPU (GPU-synchronised, model loading excluded).

Chain: loader pod -> copy scripts -> setup + gate -> (gate passes) five parallel GPU jobs -> pack -> copy out -> clean up.
If the gate fails, nothing expensive starts.

## 1. Unpack into your Shubhan folder (the one that has code\ and k8s\)

```powershell
cd C:\Users\shubh\Downloads\Shubhan
Expand-Archive .\resshift_pkg.zip -DestinationPath . -Force
Remove-Item .\resshift_pkg.zip
Get-ChildItem . -Recurse -Directory -Filter __pycache__ | Remove-Item -Recurse -Force
Get-ChildItem . -Recurse -Directory -Filter _rs_stage | Remove-Item -Recurse -Force
```

This overwrites code\scripts\nrp_run.sh with the same file plus five new stages (nothing else in it changed).
New files: code\scripts\resshift_*.py, run_resshift*.py, lr_exact.py, resshift_setup.sh, k8s\8-resshift\, resshift_go.ps1.

## 2. Run it (tomorrow)

```powershell
Set-ExecutionPolicy -Scope Process Bypass
kubectl --context nautilus -n shi-group-ece-advanced get pvc fsr-data      # must say Bound
.\resshift_go.ps1
```

It prints the data counts under /work first and stops if a dataset folder is empty or the repo is missing.
Stages one at a time, if you prefer: `-Stage prep`, then `-Stage run`, then `-Stage fetch`.
Look at progress any time (changes nothing): `.\resshift_go.ps1 -Stage status`.
If your laptop sleeps or the script is closed, the jobs keep running on the cluster. Start it again with `-Stage run` (waits and resumes: finished images are skipped) and then `-Stage fetch`.

Decision points:
- Gate fails: the script prints the failing checks and the log tail. Send them to me. Do not work around it.
- Evening of Dec 7: if bp is not validated, drop the bp arm (the plain jobs are independent).
- End of Dec 8: if the run is not finished and checked, submit without it. The report already says ResShift was run at s = 1 only.

GPU time estimates (not measured): plain 1-3 h, bp 3-8 h, robustness under 1 h, five jobs in parallel.

## 3. Placement after the fetch

`-Stage fetch` already unpacks into Results\raw\ResShiftD_final. Put the Mac bundle in as well (the 4th reference), if it is not there:

```powershell
cd C:\Users\shubh\Downloads\Shubhan
New-Item -ItemType Directory -Force Results\raw\ResShift_final | Out-Null
tar -xzf <path to>\ResShift_bundle.tgz -C Results\raw\ResShift_final
```

## 4. Analysis

```powershell
python code\scripts\resshift_dial.py Results/raw --out Results\analysis\resshift_dial
python code\scripts\final_analysis.py Results/raw --out Results\analysis\final
```

resshift_dial.py runs integrity checks first (all files present, 5 seeds, s = 0 equals our s = 0, bp raises LR consistency, s = 1 agrees with the Mac run) and exits nonzero if one fails.
Then send me Results\analysis\resshift_dial (the report .md, tables, figures) and I update Final.tex and the figures.

## 5. Cleanup afterwards

```powershell
cd C:\Users\shubh\Downloads\Shubhan
Remove-Item .\resshift_pkg.zip -ErrorAction SilentlyContinue
Remove-Item .\_rs_stage -Recurse -Force -ErrorAction SilentlyContinue
Get-ChildItem . -Recurse -Directory -Filter __pycache__ | Remove-Item -Recurse -Force
Remove-Item .\Results\raw\ResShiftD_bundle.tgz -ErrorAction SilentlyContinue    # after ResShiftD_final is unpacked and checked
kubectl --context nautilus -n shi-group-ece-advanced get pods,jobs                  # should list nothing of ours
```

`-Stage fetch` already deletes the jobs and the loader pod. The volume and its files stay.
