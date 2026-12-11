# faithful-sr

4x diffusion super-resolution with a strength dial s and optional back-projection (bp). ECE 285, UC San Diego. Shlok Bagmar, Shubhan Mital, Shambhavi Singh.

    Code\        src\, scripts\, k8s\, docs\, configs\base.yaml, resshift_go.ps1
    Results\     raw\ (per-image results, one folder per run), analysis\ (tables and figures)

The 239 HR test images (BSD100, Urban100, Set5, Set14, DIV2K validation subset), the training data and the model checkpoints are not included. The analysis scripts below run from the results in this repo and need no images.

Do not rename the *_final folders in Results\raw; the analysis finds them by name.

Install with `pip install -r requirements.txt`, then re-run the analysis from the repo root:

    python Code\scripts\final_analysis.py Results\raw --out Results\analysis\final
    python Code\scripts\resshift_dial.py Results\raw --out Results\analysis\resshift_dial
    python Code\scripts\adjacent_tests.py Results\raw --out Results\analysis\adjacent

ResShift on NRP: Code\docs\RESSHIFT_RUN.md (run resshift_go.ps1 from Code). The ResShift code and weights are not kept here; a copy is in /work/resshift on the NRP volume fsr-data.

Notes: the ResShift bp arm is a latent variant, not identical to ours. Cluster GPU types vary between jobs (A10, RTX 3090); each result file records its GPU. The Av family mixes two recipes (one warm-started run, two from scratch).
