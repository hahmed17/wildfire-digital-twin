#!/usr/bin/env bash
# One-screen health check for the run_arms --revision run.
# Usage (from the repo root):  bash tools/health_check.sh
# Read-only: it changes nothing.

LOG=${1:-outputs/revision_arms.log}
ROOT=outputs/Border_2_Revision

echo "== CPU =="
echo "cores (nproc):        $(nproc)        <- want 12"
echo "load average:         $(cut -d' ' -f1-3 /proc/loadavg)   <- want about 12 or less"
if [ -r /sys/fs/cgroup/cpu.pressure ]; then
  echo "cpu pressure avg60:   $(awk '/some/{print $3}' /sys/fs/cgroup/cpu.pressure)   <- want well under 50"
fi
if [ -r /sys/fs/cgroup/cpu.stat ]; then
  echo "throttled periods:    $(awk '/nr_throttled/{print $2}' /sys/fs/cgroup/cpu.stat)   <- should not keep rising"
fi

echo
echo "== Processes =="
echo "run_arms processes:   $(pgrep -fc 'orchestrator.run_arms')   <- about 14 (one launch); about 28 = two launches"
echo "FARSITE processes:    $(pgrep -fc TestFARSITE)   <- about 24 (12 workers x wrapper+binary); 0 = run stopped"
echo "FARSITE CPU% (top 5):"
top -bn1 | awk '/TestFARSITE/{printf "   %s%%", $9} END{print ""}' | head -c 200; echo "   <- each near 100"

echo
echo "== Current ensemble =="
python3 - "$LOG" <<'EOF'
import re, sys
t = open(sys.argv[1], errors='ignore').read()
seg = t[t.rfind('Running ensemble:   0%'):]
bars = re.findall(r'(\d+)/300 \[([0-9:]+)<[^,]*, *([0-9.]+)s/it', seg)
fails = seg.count('FARSITE output None')
steps = re.findall(r'at step \d+/(\d+)', seg)
cyc = {'52': 'cycle 1', '14': 'cycle 2', '88': 'cycle 3'}.get(steps[-1] if steps else '', '?')
if bars:
    n, el, sit = bars[-1]
    n = int(n)
    pct = 100 * fails / n if n else 0
    print(f"members done:         {n}/300   ({cyc}, elapsed {el}, {float(sit):.0f} s/it)")
    print(f"member failures:      {fails}  ({pct:.0f}%)   <- under ~15% fine; over ~30% stop and investigate")
else:
    print("no progress bar found yet")
print("last line of log:    ", t.strip().splitlines()[-1][-120:] if t.strip() else "(empty)")
EOF

echo
echo "== Arms =="
done=$(ls -d $ROOT/*/ 2>/dev/null | while read d; do [ -f "$d/metrics.json" ] && echo x; done | wc -l)
echo "arms complete:        $done"
echo "arm in progress:      $(for d in $ROOT/*/; do [ -f "$d/metrics.json" ] || basename "$d"; done)"
grep -q "EXIT CODE" "$LOG" && echo "run finished:         $(grep 'EXIT CODE' "$LOG" | tail -1)"

echo
echo "== Disk =="
df -h /tmp | awk 'NR==2{print "/tmp used:            "$5"   <- keep under ~90%"}'
