#!/bin/sh
# Heartbeat for the 10C queues: exits early on a failure signal or when both queues finished, otherwise after
# MAX_MIN minutes with a status line. Read-only (never touches workers).
cd "$(dirname "$0")/../.." || exit 1
L=results/temporal_features_experiment10_2026-12-15/logs/10c
MAX_MIN=${1:-110}
seen_tb=$(cat $L/*.out 2>/dev/null | grep -c Traceback)
seen_fail=$(cat $L/queue_*.log 2>/dev/null | grep -c "exit [1-9]")
i=0
while [ $i -lt $((MAX_MIN * 2)) ]; do
  tb=$(cat $L/*.out 2>/dev/null | grep -c Traceback)
  fail=$(cat $L/queue_*.log 2>/dev/null | grep -c "exit [1-9]")
  fin=$(cat $L/queue_*.log 2>/dev/null | grep -c "finished")
  if [ "$tb" -gt "$seen_tb" ] || [ "$fail" -gt "$seen_fail" ]; then echo "ALERT: new failure"; break; fi
  if [ "$fin" -ge 2 ]; then echo "BOTH QUEUES FINISHED"; break; fi
  if grep -q "below the registered threshold" $L/*.out 2>/dev/null; then echo "ALERT: disk guard"; break; fi
  i=$((i + 1)); sleep 30
done
echo "done fold tasks: $(grep -h 'done primary' $L/*.out | wc -l | tr -d ' ')"
tail -n 2 $L/queue_A.log; tail -n 2 $L/queue_B.log
sysctl -n vm.swapusage; df -h . | tail -1 | awk '{print "free disk " $4}'
memory_pressure | tail -1
