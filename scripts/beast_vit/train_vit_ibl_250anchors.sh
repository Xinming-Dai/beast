#!/bin/bash
#SBATCH -A bfsr-delta-gpu
#SBATCH -p gpuA100x4,gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH -t 24:00:00
#SBATCH -J beast_vit_ibl
#SBATCH -o /u/xdai3/project3d/SBALE_repo/beast/scripts/beast_vit/train_vit_ibl_250anchors_%j.log
#SBATCH --export=ALL

# Train BEAST ViT-MAE on the staged IBL 250-anchor frames. Resumable: if OUTPUT_DIR already holds
# a last.ckpt (written every training.last_ckpt_every_n_epochs epochs), training continues from it,
# so this script is simply resubmitted by hand, one 24 h job at a time, until num_epochs is
# reached. A finished run exits immediately at max_epochs, so an extra submission is harmless.

exec 2>&1
source ~/.bashrc
conda activate beast

REPO_ROOT="/u/xdai3/project3d/SBALE_repo/beast"
CONFIG="${CONFIG:-$REPO_ROOT/configs/vit_ibl_250anchors.yaml}"
OUTPUT_DIR="${OUTPUT_DIR:-/work/nvme/bkcr/xdai3/beast/beast_vit_ibl_250anchors}"
STAGED_DATA="/work/nvme/bkcr/xdai3/beast/ibl_video_250anchors_png"

# wandb: log online if the node can reach it, otherwise log offline and sync later from the
# login node with `wandb sync $OUTPUT_DIR/wandb/offline-run-*`
if [ "${WANDB_MODE:-}" != "offline" ] && ! curl -s --max-time 10 -o /dev/null https://api.wandb.ai; then
    echo "wandb.ai unreachable from $(hostname); falling back to WANDB_MODE=offline"
    export WANDB_MODE=offline
fi

mkdir -p "$OUTPUT_DIR"
cd "$REPO_ROOT"

RESUME_ARGS=()
if compgen -G "$OUTPUT_DIR/tb_logs/version_*/checkpoints/last.ckpt" > /dev/null; then
    echo "found last.ckpt in $OUTPUT_DIR; resuming"
    RESUME_ARGS=(--resume last)
else
    echo "no last.ckpt in $OUTPUT_DIR; starting a fresh run"
fi

beast train --config "$CONFIG" --output "$OUTPUT_DIR" "${RESUME_ARGS[@]}"

echo "training finished. Delete the staged data copy when you no longer need it:"
echo "  rm -rf $STAGED_DATA"
