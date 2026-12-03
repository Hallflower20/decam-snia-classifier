#!/bin/bash
# DECam-v1 training launcher (TWIG-GPU, 1 GPU per job; run at most two jobs at a time).
#
#   MODE=tf      sbatch scripts/sbatch_snana_v1.sh   # SeqTransformerV1: SSL pretrain -> fine-tune -> predict
#   MODE=snn     sbatch scripts/sbatch_snana_v1.sh   # SuperNNova-on-v1 (gru2x32 + lstm4x64_randlen) + predict
#   MODE=frozen  sbatch scripts/sbatch_snana_v1.sh   # frozen Zenodo GPResNet21 / M10 / M6 predictions
#   MODE=eval    sbatch scripts/sbatch_snana_v1.sh   # common evaluation (CPU is enough)
#
# Environment overrides: PROC_DIR (processed sims), RUN (run name), EXTRA (extra args for the python script),
# TF_ARGS (Transformer budget args).
#SBATCH -A phy220048p
#SBATCH -p TWIG-GPU
#SBATCH --gres=gpu:a100-40:1
#SBATCH -c 24
#SBATCH --mem=160G
#SBATCH -t 24:00:00
#SBATCH -J snana_v1
#SBATCH -o artifacts/snana_decam_v1/slurm-%x-%j.out
set -euo pipefail
REPO=/hildafs/projects/phy220048p/xhall/GitHub/decam-snia-classifier
# torch 2.5.1+cu121 venv over the base env (twig's driver is CUDA 12.3; the base env's torch is built for cu132)
PY=${PY:-/hildafs/projects/phy220048p/share/envs/decam-snia-cu121/bin/python}
cd "$REPO"
PROC_DIR=${PROC_DIR:-$REPO/data/processed/snana_decam_v1}
RUN=${RUN:-tfv1}
MODE=${MODE:-tf}
EXTRA=${EXTRA:-}
export OMP_NUM_THREADS=4
mkdir -p artifacts/snana_decam_v1
nvidia-smi --query-gpu=name,memory.total --format=csv || true
case "$MODE" in
  tf)
    TF_ARGS=${TF_ARGS:-"--epochs-pretrain 2 --epochs-ft 6 --hours-pretrain 6 --hours-ft 14 --bs 256 --workers 20"}
    $PY scripts/train_snana_seq.py --proc-dir "$PROC_DIR" --run-name "$RUN" --stage all $TF_ARGS $EXTRA ;;
  snn)
    for V in gru2x32 lstm4x64_randlen; do
      $PY scripts/train_snana_snn.py --proc-dir "$PROC_DIR" --run-name "$RUN" --variant "$V" $EXTRA
    done ;;
  frozen)
    $PY scripts/predict_frozen_gp_v1.py --proc-dir "$PROC_DIR" --run-name "$RUN" --workers 20 $EXTRA ;;
  eval)
    $PY scripts/eval_snana_v1.py --run-dir "artifacts/snana_decam_v1/$RUN" $EXTRA ;;
  *) echo "unknown MODE=$MODE"; exit 2 ;;
esac
