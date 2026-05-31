#!/bin/bash
# Authoritative watcher for the full MCD s2r16 2x2 ablation.
# deblur-OFF: 169110 no_deblur, 169111 baseline (scale_factor=1, unaffected)
# deblur-ON : 169135 full,      169136 no_fakesharp (multi_scale=False default
#             -> single-scale paper-faithful; must NOT crash at line ~657)
set -o pipefail
cd /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM
declare -A V=( [169110]=no_deblur [169111]=baseline [169135]=full [169136]=no_fakesharp )
JIDS='169110|169111|169135|169136'
crashflag=""
while true; do
  inq=$(squeue -u qzhang -h -o '%i' 2>/dev/null | grep -cE "^(${JIDS})$")
  ts=$(date '+%m-%d %H:%M:%S')
  # fast crash check on the deblur-ON pair while they run
  for j in 169135 169136; do
    if [ -f "logs/mcd_ablation_${j}.err" ] && \
       grep -qE 'images_tensor|RuntimeError|KeyError|Traceback' "logs/mcd_ablation_${j}.err" 2>/dev/null; then
      [ "$crashflag" != *"$j"* ] && echo "[$ts] WARN deblur-ON job $j (${V[$j]}) shows an error in .err" && crashflag="$crashflag $j"
    fi
  done
  [ "$inq" -eq 0 ] && { echo "[$ts] all 4 ablation jobs left the queue"; break; }
  echo "[$ts] $inq/4 ablation jobs still queued/running"
  sleep 240
done

echo "============ PER-JOB STATUS ============"
for j in 169110 169111 169135 169136; do
  read st ec er < <(sacct -j "$j" -X -n -o State,ExitCode,ElapsedRaw 2>/dev/null | head -1 | awk '{print $1,$2,$3}')
  er=${er:-0}
  if [ "$st" = "COMPLETED" ] && [ "${er:-0}" -ge 600 ]; then
    echo "  ${V[$j]} ($j): $st ${er}s -> OK"
  else
    echo "  ${V[$j]} ($j): $st ec=$ec elapsed=${er}s -> SUSPECT/FAILED"
    echo "    --- logs/mcd_ablation_${j}.err (tail) ---"
    tail -n 6 "logs/mcd_ablation_${j}.err" 2>/dev/null | sed 's/^/    /'
  fi
done
echo "============ MCD s2r16 2x2 ABLATION RESULTS ============"
python3 scripts/agg_mcd_ablation.py 2>&1
echo "MCD_ABLATION_FINAL_DONE"
