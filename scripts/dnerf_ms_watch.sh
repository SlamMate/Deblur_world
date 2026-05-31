#!/bin/bash
# Watch the 42 Deblur-NeRF multi-vs-single jobs; crash-aware; then aggregate.
set -o pipefail
cd /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM
JF=/tmp/dnerf_ms_jids.txt
JIDS=$(awk '{print $1}' "$JF" | tr '\n' '|' | sed 's/|$//')
while true; do
  inq=$(squeue -u qzhang -h -o '%i' 2>/dev/null | grep -cE "^(${JIDS})$")
  ts=$(date '+%m-%d %H:%M:%S')
  [ "$inq" -eq 0 ] && { echo "[$ts] all 42 dnerf_ms jobs left the queue"; break; }
  echo "[$ts] $inq/42 dnerf_ms jobs still queued/running"
  sleep 300
done

echo "============ PER-JOB STATUS (crash-aware) ============"
ok=0; bad=0
while read jid v s; do
  read st ec er < <(sacct -j "$jid" -X -n -o State,ExitCode,ElapsedRaw 2>/dev/null | head -1 | awk '{print $1,$2,$3}')
  er=${er:-0}
  rj="output_ms_${v}/${s}/psnr/after_refine/final_result.json"
  if [ "$st" = "COMPLETED" ] && [ "${er:-0}" -ge 300 ] && [ -f "$rj" ]; then
    ok=$((ok+1))
  else
    bad=$((bad+1))
    echo "  FAIL ${v}/${s} ($jid): st=$st ec=$ec elapsed=${er}s result=$([ -f "$rj" ] && echo yes || echo no)"
    tail -n 4 "logs/dnerf_ms_${jid}.err" 2>/dev/null | sed 's/^/      /'
  fi
done < "$JF"
echo "  -> $ok ok / $bad failed of 42"

echo "============ DEBLUR-NERF MULTI vs SINGLE + RESTORATION CHECK ============"
python3 scripts/agg_ms_compare.py 2>&1
echo "DNERF_MS_DONE"
