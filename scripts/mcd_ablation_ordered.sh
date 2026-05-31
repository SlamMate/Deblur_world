#!/bin/bash
# Rerun the MCD s2r16 2x2 with corrected composite_blur (code+config).
# The sharp cache (output/sharp/mcd/<scene>) is shared by dataset+scene across
# variants, so to keep the fake_sharp on/off ablation clean we ORDER it:
#   phase 1: fake_sharp=OFF  (baseline, no_fakesharp)  -- empty cache, no writes
#   phase 2: fake_sharp=ON   (full,     no_deblur)     -- generate+use sharp
# all6000 2-job cap => 2 run at a time, which matches each phase.
set -o pipefail
cd /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM
SB=run_ablation_all6000.sbatch
: > /tmp/mcd_ab2_jids.txt

submit_phase () { # $@ = variant names
  local ids=()
  for v in "$@"; do
    jid=$(sbatch --parsable "$SB" "configs/MCD_ablation/${v}.yaml")
    echo "$jid $v" >> /tmp/mcd_ab2_jids.txt
    ids+=("$jid")
    echo "[$(date '+%H:%M:%S')] submitted $v -> $jid"
  done
  local re=$(IFS='|'; echo "${ids[*]}")
  while squeue -u qzhang -h -o '%i' 2>/dev/null | grep -qE "^(${re})$"; do
    echo "[$(date '+%H:%M:%S')] phase[$*] still running..."; sleep 240
  done
  echo "[$(date '+%H:%M:%S')] phase[$*] left the queue"
}

echo "===== PHASE 1: fake_sharp=OFF (clean empty cache) ====="
submit_phase baseline no_fakesharp
echo "===== PHASE 2: fake_sharp=ON ====="
submit_phase full no_deblur

echo "============ PER-JOB STATUS (crash-aware) ============"
declare -A NM
while read jid v; do NM[$jid]=$v; done < /tmp/mcd_ab2_jids.txt
ok=0; bad=0
while read jid v; do
  read st ec er < <(sacct -j "$jid" -X -n -o State,ExitCode,ElapsedRaw 2>/dev/null | head -1 | awk '{print $1,$2,$3}')
  er=${er:-0}
  rj="output/MCD_ablation/${v}/mcd_hcd_sync_s2r16"
  if [ "$st" = "COMPLETED" ] && [ "${er:-0}" -ge 600 ]; then
    echo "  $v ($jid): $st ${er}s -> OK"; ok=$((ok+1))
  else
    echo "  $v ($jid): $st ec=$ec elapsed=${er}s -> SUSPECT/FAILED"; bad=$((bad+1))
    tail -n 6 "logs/mcd_ablation_${jid}.err" 2>/dev/null | sed 's/^/      /'
  fi
done < /tmp/mcd_ab2_jids.txt
echo "  -> $ok ok / $bad bad"
echo "============ MCD s2r16 2x2 (composite_blur=False, corrected) ============"
python3 scripts/agg_mcd_ablation.py 2>&1
echo "MCD_AB2_DONE"
