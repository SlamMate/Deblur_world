#!/bin/bash
# Orchestrate the MCD s2r16 ablation end-to-end:
#   1. wait for the mamba smoke-test on all6000 (sm_89) to finish
#   2. if SMOKE PASS  -> submit the 4 ablation jobs to all6000, wait, aggregate
#      if SMOKE FAIL  -> stop with a clear blocker (don't waste the all6000 quota)
set -uo pipefail
cd /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM
SMOKE_JID=$(cat /tmp/smoke_jid.txt)

inq () { squeue -u qzhang -h -o '%i' 2>/dev/null | grep -qx "$1"; }

echo "[$(date '+%H:%M:%S')] waiting on smoke job $SMOKE_JID ..."
while inq "$SMOKE_JID"; do sleep 30; done
SOUT="logs/mamba_smoke_${SMOKE_JID}.out"
echo "[$(date '+%H:%M:%S')] smoke finished. verdict:"
grep -E 'SMOKE (PASS|FAIL)|device=|nvidia-smi' "$SOUT" 2>/dev/null | tail -5

if ! grep -q 'SMOKE PASS' "$SOUT" 2>/dev/null; then
  echo "============================================================"
  echo "BLOCKER: mamba CUDA kernel is UNUSABLE on all6000 (RTX 6000 Ada, sm_89)."
  echo "48 GB is only reachable via all6000 for this account, and the"
  echo "prebuilt mamba_ssm/causal_conv1d wheels have no sm_89 kernel."
  echo "Ablation NOT submitted (avoids burning the 2-job all6000 quota)."
  echo "Options: (a) rebuild mamba_ssm from source for sm_89 (needs nvcc),"
  echo "         (b) run the ablation on 24GB rtx_3090 (sm_86, validated)"
  echo "             and accept possible OOM / reduced refine iters."
  echo "============================================================"
  exit 1
fi

echo "[$(date '+%H:%M:%S')] SMOKE PASS -> submitting 4 ablation jobs to all6000"
: > /tmp/mcd_ablation_jids.txt
for v in full no_fakesharp no_deblur baseline; do
  jid=$(sbatch --parsable run_ablation_all6000.sbatch "configs/MCD_ablation/${v}.yaml")
  echo "$jid $v" | tee -a /tmp/mcd_ablation_jids.txt
done
JIDS=$(awk '{print $1}' /tmp/mcd_ablation_jids.txt | tr '\n' '|' | sed 's/|$//')
echo "[$(date '+%H:%M:%S')] submitted: $(tr '\n' ' ' < /tmp/mcd_ablation_jids.txt)"

while true; do
  n=$(squeue -u qzhang -h -o '%i' 2>/dev/null | grep -cE "^(${JIDS})$")
  ts=$(date '+%H:%M:%S')
  [ "$n" -eq 0 ] && { echo "[$ts] all 4 ablation jobs done"; break; }
  echo "[$ts] $n/4 ablation jobs still in queue (all6000 cap serializes ~2 at a time)"
  sleep 180
done

echo "============ MCD s2r16 ABLATION RESULTS ============"
python3 scripts/agg_mcd_ablation.py 2>&1
