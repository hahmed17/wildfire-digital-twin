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
python3 - "$LOG" "$(pgrep -fc 'orchestrator.run_arms|run_baseline_seeds|baseline_s[0-9]+\.py')" <<'EOF'
import re, sys
t = open(sys.argv[1], errors='ignore').read()
# revision_arms.log is appended to by every launch: read only the latest one.
# run_arms prints "N arm(s), roughly ..." when it starts; a baseline log has no
# such line and is rewritten per seed, so it is read whole.
start = t.rfind(' arm(s), roughly ')
if start != -1:
    t = t[t.rfind('\n', 0, start) + 1:]
# An ensemble starts at its "| 0/N" bar. Matching "0%" alone is wrong: tqdm
# also prints 0% for the first few members (1/300, 2/300 round down).
START = re.compile(r'Running ensemble:\s+0%\|[^|]*\| 0/\d+')
starts = [m.start() for m in START.finditer(t)]
seg = t[starts[-1]:] if starts else t
# tqdm prints "12.3s/it" when slow and "3.50it/s" when fast; read both.
bars = re.findall(r'(\d+)/(\d+) \[([0-9:]+)<[^,\]]*, *([0-9.]+)(s/it|it/s)', seg)
fails = seg.count('FARSITE output None')
# Cycle = how many ensembles this arm has started. run_arms prints "  RUN  <arm>"
# as each arm begins; the baseline notebook runs one arm, so its whole log counts.
arm = t[t.rfind('  RUN  '):] if '  RUN  ' in t else t
n_ens = len(START.findall(arm))
cyc = f"cycle {n_ens} of 3" if 1 <= n_ens <= 3 else "cycle ?"
if bars:
    n, tot, el, rate, unit = bars[-1]
    n, tot = int(n), int(tot)
    sit = float(rate) if unit == 's/it' else (1 / float(rate) if float(rate) else 0)
    pct = 100 * fails / n if n else 0
    print(f"members done:         {n}/{tot}   ({cyc}, elapsed {el}, {sit:.1f} s/it)")
    print(f"member failures:      {fails}  ({pct:.0f}%)   <- under ~15% fine; over ~30% stop and investigate")
else:
    print(f"no progress bar found yet ({cyc})")
print("last line of log:    ", t.strip().splitlines()[-1][-120:] if t.strip() else "(empty)")
ends = re.findall(r'EXIT CODE \d+', t)
alive = int(sys.argv[2]) if len(sys.argv) > 2 else 0
if ends:
    print(f"run finished:         {ends[-1]}   (this launch)")
elif alive:
    print("run finished:         not yet, still running")
else:
    print("run finished:         NO exit code and nothing running -- the run was killed or the server restarted")
EOF

echo
echo "== Arms =="
done=$(ls -d $ROOT/*/ 2>/dev/null | while read d; do [ -f "$d/metrics.json" ] && echo x; done | wc -l)
echo "arms complete:        $done"
echo "arm in progress:      $(for d in $ROOT/*/; do [ -f "$d/metrics.json" ] || basename "$d"; done)"

echo
echo "== Disk =="
df -h /tmp | awk 'NR==2{print "/tmp used:            "$5"   <- keep under ~90%"}'