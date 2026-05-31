#!/bin/bash
# Poll until all 6 C1 checkpoints exist, then submit C1c.
# Run in background: nohup bash scripts_phase10d_watch_submit_C1c.sh &
LIBAA="/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA"
CKPTS=(
  "$LIBAA/ckpts_phase10d/motion_blurbasket_C1.pt"
  "$LIBAA/ckpts_phase10d/motion_blurgirl_C1.pt"
  "$LIBAA/ckpts_phase10d/motion_blurparterre_C1.pt"
  "$LIBAA/ckpts_phase10d/defocus_defocuscups_C1.pt"
  "$LIBAA/ckpts_phase10d/defocus_defocussausage_C1.pt"
  "$LIBAA/ckpts_phase10d/defocus_defocusseal_C1.pt"
)

echo "[$(date)] Watching for C1 checkpoints..."
while true; do
  all_done=1
  for c in "${CKPTS[@]}"; do
    if [ ! -f "$c" ]; then
      all_done=0
      break
    fi
  done
  if [ "$all_done" -eq 1 ]; then
    echo "[$(date)] All 6 C1 ckpts found. Submitting C1c..."
    cd "$LIBAA"
    bash scripts_phase10d_submit_C1c.sh
    echo "[$(date)] C1c submitted."
    exit 0
  fi
  sleep 120
done
