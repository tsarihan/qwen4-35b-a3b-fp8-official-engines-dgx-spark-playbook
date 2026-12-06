#!/bin/bash
# usage: bench.sh TAG <docker run args after --name ...>   -> ladder 1..128 + decode, logs in results-tune/
TAG=$1; shift
cd "$(dirname "$0")/.."   # = scripts/
mkdir -p results-tune
N=q4bench-$TAG
docker rm -f $N >/dev/null 2>&1
docker run -d --name $N "$@" >/dev/null || { echo "$TAG RUNFAIL"; exit 1; }
( while docker ps -q -f name=$N | grep -q .; do a=$(awk "/MemAvailable/{print int(\$2/1048576)}" /proc/meminfo); if [ "$a" -lt 6 ]; then echo "WATCHDOG $TAG avail=${a}G $(date)" >> results-tune/watchdog.log; docker stop $N; fi; sleep 5; done ) &
WD=$!
ok=0; for i in $(seq 1 120); do curl -sf localhost:8888/v1/models >/dev/null && { ok=1; break; }; docker ps -q -f name=$N | grep -q . || break; sleep 10; done
if [ $ok = 1 ]; then
  export API=http://localhost:8888 TAG=$TAG
  python3 -u qwen4_tests.py decode > /dev/null 2>&1   # warmup
  python3 -u qwen4_tests.py sweep ${LADDER:-1,2,4,8,16,32,64,128} 2>&1 | grep -E "^conc"
  python3 -u qwen4_tests.py decode 2>&1 | grep -E "^decode"
  cp results/sweep-$TAG.json results/decode-$TAG.json results-tune/ 2>/dev/null
else echo "$TAG BOOTFAIL"; fi
docker logs $N > results-tune/$TAG.log 2>&1
grep -iE "max_total_num_tokens|KV cache size|Maximum concurrency|accept" results-tune/$TAG.log | tail -3 | cut -c1-220
kill $WD 2>/dev/null; docker stop $N >/dev/null; docker rm $N >/dev/null
