#!/bin/bash
# Slurm wrapper for scripts/sims/run_snana_jobs.py.
#
# Single allocation:   sbatch scripts/sims/run_snana_jobs.sbatch PLAN.json
# Job array (sharded): sbatch --array=0-9 scripts/sims/run_snana_jobs.sbatch PLAN.json
#   (each array task runs jobs with index % SLURM_ARRAY_TASK_COUNT == SLURM_ARRAY_TASK_ID and writes
#    <PATH_SNDATA_SIM>/manifests/<plan>.shardIIIofNNN.json; merge with --merge-manifests afterwards)
# Override resources on the sbatch command line, e.g. --cpus-per-task=28 --time=12:00:00.
#SBATCH --account=phy220048p
#SBATCH --partition=RM
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=2000M
#SBATCH --time=24:00:00
#SBATCH --job-name=snana_sims
#SBATCH --output=/hildafs/projects/phy220048p/xhall/sn-classifier/snana/logs/slurm/%x_%A_%a.out

set -euo pipefail
PLAN="${1:?usage: sbatch run_snana_jobs.sbatch PLAN.json [extra run_snana_jobs.py args]}"
shift
REPO="${REPO:-/hildafs/projects/phy220048p/xhall/GitHub/decam-snia-classifier}"
export SNANA_ENV_QUIET=1
# shellcheck source=/dev/null
source "$REPO/scripts/sims/snana_env.sh"
echo "host=$(hostname) job=${SLURM_JOB_ID:-} array=${SLURM_ARRAY_TASK_ID:-}/${SLURM_ARRAY_TASK_COUNT:-} cpus=${SLURM_CPUS_PER_TASK:-}"
# SLURM_ARRAY_TASK_COUNT is set by Slurm >= 18; run_snana_jobs.py picks up the shard automatically.
exec /usr/bin/env python3 "$REPO/scripts/sims/run_snana_jobs.py" "$PLAN" \
     --max-parallel "${SLURM_CPUS_PER_TASK:-8}" --skip-done "$@"
