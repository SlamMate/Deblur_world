#!/bin/bash
# Submit the 4 MCD s2r16 ablation jobs (libGL fix applied) and watch them
# crash-aware: a job that leaves the queue in < 10 min almost certainly
# failed at import, not finished a multi-hour SLAM run. Only aggregate
# after real completion; otherwise surface each failed job's error tail.
set -o pipefail
cd /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM

: > /tmp/mcd_ablation_jids.txt
for v in full no_fakesharp no_deblur baseline; do
  jid=$(sbatch --parsable run_ablation_all6000.sbatch "configs/MCD_ablation/${v}.yaml")
  echo "$jid $v" | tee -a /tmp/mcd_ablation_jids.txt
done
JIDS=$(awk '{print $1}' /tmp/mcd_ablation_jids.txt | tr '\n' '|' | sed 's/|$//')
echo "[$(date '+%H:%M:%S')] submitted: $(tr '\n' ' ' < /tmp/mcd_ablation_jids.txt)"
echo "[$(date '+%H:%M:%S')] all6000 2-job cap -> ~2 run at a time; full SLAM is multi-hour"

while true; do
  n=$(squeue -u qzhang -h -o '%i' 2>/dev/null | grep -cE "^(${JIDS})$")
  ts=$(date '+%H:%M:%S')
  [ "$n" -eq 0 ] && { echo "[$ts] all 4 ablation jobs left the queue"; break; }
  echo "[$ts] $n/4 still in queue"
  sleep 300
done

echo "============ PER-JOB STATUS ============"
crashed=0; ok=0
while read jid v; do
  read st ec er < <(sacct -j "$jid" -X -n -o State,ExitCode,ElapsedRaw 2>/dev/null | head -1 | awk '{print $1, $2, $3}')
  er=${er:-0}
  if [ "$st" = "COMPLETED" ] && [ "${er:-0}" -ge 600 ]; then
    echo "  $v ($jid): $st in ${er}s  -> OK"
    ok=$((ok+1))
  else
    echo "  $v ($jid): $st ec=$ec elapsed=${er}s  -> SUSPECT/FAILED"
    echo "    --- logs/mcd_ablation_${jid}.err (tail) ---"
    tail -n 8 "logs/mcd_ablation_${jid}.err" 2>/dev/null | sed 's/^/    /'
    crashed=$((crashed+1))
  fi
done < /tmp/mcd_ablation_jids.txt

echo "============ MCD s2r16 ABLATION RESULTS ($ok ok / $crashed suspect) ============"
python3 scripts/agg_mcd_ablation.py 2>&1
