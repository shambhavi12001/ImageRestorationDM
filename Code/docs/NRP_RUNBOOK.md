# NRP runbook: from nothing to a trained model and a sweep

The steps used to set up NRP, train a model and run the first pilot. The runs for the final
report were launched from the same pieces; what was run and the job numbering are in
`FINAL_RUNS.md`. Every command is PowerShell, run from the project root. Where it says
`YOURNAMESPACE`, type your real NRP namespace name with no brackets (ours is
`shi-group-ece-advanced`).

This assumes you have nothing: no data, no checkpoints, no code on NRP.

---

## What you will have at the end of each stage

| Stage | You have | Send to the team |
|---|---|---|
| 1. Setup | kubectl works, a volume, the code on it | nothing |
| 2. Data + gates 0, 1, 2 | data on the volume, three green gates | the three gate outputs |
| 3. Gate 3 | proof the model can learn | the Gate 3 output |
| 4. Training | `/work/ckpt_A/latest.pt` growing | a screenshot or line of the log now and then |
| 5. Pilot | `A_bundle.tgz` | the bundle |
| 6. Final | full sweeps | see `FINAL_RUNS.md` |

---

## Stage 1. One-time setup (about 30 minutes)

**1.1 Install kubectl.**
```powershell
winget install -e --id Kubernetes.kubectl
kubectl version --client
```
Close and reopen PowerShell if `kubectl` is not found afterwards.

**1.2 Get your NRP config file.** Log in to the NRP Nautilus portal, click **Get Config**
(top right), and save the file as `config` (no extension) in `%USERPROFILE%\.kube`.
```powershell
mkdir $HOME\.kube
# then move the downloaded file to  $HOME\.kube\config
```
Use the same login provider every time. A different provider with the same email makes a
separate account with different namespaces.

**1.3 Get a namespace.** A new account is a "guest". A namespace admin has to add you as a
user; ask in the NRP Matrix chat if you do not have one. The Namespaces page in the portal
shows what you belong to. Then:
```powershell
kubectl get pods -n YOURNAMESPACE
kubectl config set-context --current --namespace=YOURNAMESPACE
kubectl get pods
```
"No resources found" is success: it means you are connected and the namespace is empty.
If you get an OIDC or login error, log in to the portal again and re-download the config.

**1.4 Create the volume and the loader pod.** Run these from the project root (it contains `k8s\`). `code.tgz` is made from the `code\` folder.
```powershell
kubectl apply -f k8s\1-setup\00-pvc.yaml
kubectl get pvc                      # wait until STATUS is Bound
kubectl apply -f k8s\1-setup\01-loader-pod.yaml
kubectl wait --for=condition=Ready pod/fsr-loader --timeout=300s
```
If the PVC stays Pending, run `kubectl get storageclass`, and put a ReadWriteMany class
from that list into `storageClassName` in `k8s\1-setup\00-pvc.yaml`, then delete and re-apply.

**1.5 Put the code on the volume.**
```powershell
kubectl cp code.tgz fsr-loader:/work/code.tgz
kubectl exec fsr-loader -- rm -rf /work/faithful-sr
kubectl exec fsr-loader -- tar xzf /work/code.tgz -C /work
kubectl exec fsr-loader -- ls /work/faithful-sr
```
The last command must list `configs`, `scripts`, `src` and `requirements.txt`. Use the same
four commands any time you are given new code.

---

## Stage 2. Data and Gates 0, 1, 2

**2.1 Download** (about 6 GB; it retries by itself and resumes if cut off).
```powershell
kubectl apply -f k8s\1-setup\10-download-job.yaml
kubectl get pods                                  # wait for STATUS Completed
kubectl exec fsr-loader -- tail -n 25 /work/logs/download_A.log
```
The end of the log must say: DIV2K_train_HR 800, DIV2K_valid_HR 100, Set5 5, Set14 14,
BSD100 100, Urban100 100, and `edsr_x4.pt` about 165,000,000 bytes, then `Done.`.
If it says `Some downloads failed`, run `kubectl delete job fsr-download` and apply it
again; it picks up where it stopped.

Read logs from the volume (as above), not with `kubectl logs`, once a job has finished:
`kubectl logs` often returns nothing after completion.

**2.2 Gate 0, the self-checks** (CPU job).
```powershell
kubectl delete job fsr-download
kubectl apply -f k8s\2-checks\20-selftest-job.yaml
kubectl get pods
kubectl exec fsr-loader -- tail -n 15 /work/logs/selftest_A.log
```
Pass: `21/21 checks passed`, `15/15 checks passed`, then `task selftest finished OK`.

**2.3 Gate 1, bicubic reproduces the published numbers** (CPU job).
```powershell
kubectl apply -f k8s\2-checks\21-gate1-job.yaml
kubectl exec fsr-loader -- tail -n 30 /work/logs/gate1_A.log
```
Pass: `Gate 1 passed`. Set5 bicubic should be about 28.42 dB, within 0.15. If it fails,
**stop and send the log**. Nothing else is worth running until this passes.

**2.4 Gate 2, EDSR reproduces the published numbers** (needs a GPU).
```powershell
kubectl apply -f k8s\2-checks\22-gate2-job.yaml
kubectl get pods                       # may sit Pending until a GPU is free
kubectl exec fsr-loader -- tail -n 30 /work/logs/gate2_A.log
```
Pass: `Gate 2 passed`. Set5 EDSR should be about 32.46 dB.

---

## Stage 3. Gate 3, can the model learn? (about an hour of GPU)

A multi-day run with a hidden bug looks healthy for hours and then gives nothing. This
catches that in an hour.
```powershell
kubectl delete job fsr-selftest fsr-gate1 fsr-gate2
kubectl apply -f k8s\2-checks\23-gate3-job.yaml
kubectl exec fsr-loader -- tail -n 30 /work/logs/gate3_A.log
```
It trains for 3000 steps on 10 images, then samples from those same images and compares
with plain bicubic.

* `Gate 3 PASS`: go to Stage 4.
* `Gate 3 MARGINAL`: edit `GATE3_STEPS` in `k8s\2-checks\23-gate3-job.yaml` from `"3000"` to
  `"6000"`, `kubectl delete job fsr-gate3`, apply again.
* `Gate 3 FAIL`: **do not start training.** Send the whole log.

The pass threshold (+1 dB over bicubic) is a rule of thumb that has not been calibrated on
a real run. Read the per-image numbers too, not just the verdict.

---

## Stage 4. The long run

```powershell
kubectl delete job fsr-gate3
kubectl apply -f k8s\3-train\30-train-a.yaml
kubectl get pods
kubectl exec fsr-loader -- tail -n 5 /work/logs/train_A.log
```
You should see lines like `step 100 loss 0.7 ... it/s eta ...h`. Check the `it/s`: on an
A10 it measured about 0.55 it/s steady, which is roughly 47,000 steps per day and about
six days for the full 300,000. Your card may differ. 300,000 is the target, not a
requirement: the learning rate is constant, so you can stop at any point and use the newest
checkpoint. A checkpoint is written every 5,000 steps (`step_*.pt`, last five kept, plus
`latest.pt`).

If the pod is evicted the Job restarts it and training resumes from `latest.pt`. You do not
need to do anything. If the pod stays `Pending` for more than about an hour, see
Troubleshooting.

Do not start a second GPU pod while this runs. One GPU per person.

---

## Stage 5. Pilot experiments for the midterm (once `latest.pt` is at 20,000+ steps)

Two small experiments on the partial model: the **plain sweep** and the **back-projection
sweep**, both on the same checkpoint. They run **inside the training pod** so training never
stops. They slow training a little while they run.

```powershell
kubectl exec job/fsr-train-a -- bash /work/faithful-sr/scripts/nrp_run.sh bg pilot
kubectl exec fsr-loader -- tail -n 20 /work/logs/pilot_A.log
```
It copies the newest checkpoint, runs Gate 4, then both sweeps (10 BSD100 images and 5
Urban100 images, 3 seeds, strengths 0 to 1 in steps of 0.2), then writes the tables and
figures. Time depends on your GPU; the sweep prints its progress, so read the log for the
time per image group and judge from that. It is finished when the log ends with `pilot done`.

Gate 4 says whether strength 1 of the knob behaves like normal full sampling. It should say
`Gate 4 PASS`. If it does not, tell the team; it does not stop the pilot.

Results land in `/work/results/pilot_A_stepNNNN` and `/work/analysis/pilot_A_stepNNNN`
(`report.md`, `summary.csv`, `curves.png`, `tradeoff.png`, `strips\`).

**Send the bundle to Shlok:**
```powershell
kubectl apply -f k8s\_templates\70-pack-job.yaml
kubectl exec fsr-loader -- ls -la /work/out
kubectl cp fsr-loader:/work/out/A_bundle.tgz A_bundle.tgz
kubectl delete job fsr-pack
```
Use a relative name for the local file (as written). A path starting with `C:\` confuses
`kubectl cp`. Then also send the first lines of `/work/analysis/pilot_A_stepNNNN/report.md`
as text in the chat so the team can see the headline numbers straight away.

If you want to look at the figures yourself, unpack the bundle: `tar xzf A_bundle.tgz`.

---

## Stage 6. Final experiments

Freeze the checkpoint, then run the sweeps, analysis and packing exactly as described in
`FINAL_RUNS.md` (sections 4 and 5). Do not use `k8s\_templates` for the final runs: the
per-run job files in `k8s\5-final`, `6-extra` and `7-symmetry` are the ones that were used.

---

## Rules that protect everyone's GPU time

* Delete anything you are not using: `kubectl delete job NAME`, `kubectl delete pod fsr-loader`
  when you are not copying files. Do not run a GPU pod that sits idle.
* Never edit the degradation code (`src/data/degradation.py`) or `configs/base.yaml`. Every
  number in the project depends on them being identical on all three machines.
* Never delete `/work/ckpt_A`.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| Pod `Pending` for more than an hour | No GPU free of the listed types. `kubectl describe pod NAME` shows why. `kubectl get nodes -L nvidia.com/gpu.product` lists the real card names; edit the `values:` list in the manifest to match. A name that does not exist leaves the pod Pending forever without an error. |
| `ImagePullBackOff` | Wrong image tag or Docker Hub rate limit. `kubectl describe pod NAME`. Try again later. |
| `No such file` for `/work/faithful-sr/scripts/nrp_run.sh` | The code is not on the volume. Redo step 1.5. |
| `\r: command not found` or `bad interpreter` | A script got Windows line endings, usually because a file was edited and saved in Notepad. Use `code.tgz` as shipped. |
| `kubectl logs` shows nothing for a finished job | Normal. Read `/work/logs/<task>_A.log` through `fsr-loader`. |
| `kubectl cp` fails with a path error | Use a relative local file name, run from this folder. |
| Log shows `FATAL: no CUDA device` | The GPU request did not take. Check `resources:` in the manifest is unchanged. |
| `FATAL: this torch build cannot run on ...` | The card is too new for the image. Remove that card name from the `values:` list. |
| Login or OIDC errors from kubectl | Log in to the portal, download the config again, replace `~/.kube/config`. |
| Pod `Evicted` or `OOMKilled` during training | The Job restarts it and training resumes. If it repeats, send the log. |
| `Bus error` in the data loader | `/dev/shm` too small; the manifests already mount 8 GB. Do not remove that volume. |
| Pilot says `no latest.pt yet` | Training has not reached its first checkpoint (5,000 steps). Wait. |
