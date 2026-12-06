#!/bin/bash
# usage: long.sh TAG <docker run args>  -> NIAH 4K..245K, 1M needle (cold+cached), logs in results-long/
TAG=$1; shift
cd "$(dirname "$0")/.."   # = scripts/
mkdir -p results-long
N=q4long-$TAG
docker rm -f $N >/dev/null 2>&1
docker run -d --name $N "$@" >/dev/null || { echo "$TAG RUNFAIL"; exit 1; }
( while docker ps -q -f name=$N | grep -q .; do a=$(awk "/MemAvailable/{print int(\$2/1048576)}" /proc/meminfo); if [ "$a" -lt 6 ]; then echo "WATCHDOG $TAG avail=${a}G $(date)" >> results-long/watchdog.log; docker stop $N; fi; sleep 5; done ) &
WD=$!
ok=0; for i in $(seq 1 120); do curl -sf localhost:8888/v1/models >/dev/null && { ok=1; break; }; docker ps -q -f name=$N | grep -q . || break; sleep 10; done
if [ $ok = 1 ]; then
  export API=http://localhost:8888 TAG=$TAG
  [ -z "$SKIP_NIAH" ] && python3 -u qwen4_tests.py niah 4096,32768,131072,245000 2>&1 | grep -E "^niah"
  [ -z "$SKIP_1M" ] && timeout 3600 python3 -u qwen4_tests.py needle1m glm-5.3-flash-fp4-local-1m-2x-dgx-spark-playbook/scripts/needle-1m.txt 2>&1 | grep -E "^pass|exact|Error"
  cp results/niah-$TAG.json results/needle-1m-$TAG.json results-long/ 2>/dev/null
else echo "$TAG BOOTFAIL"; fi
docker logs $N > results-long/$TAG.log 2>&1
kill $WD 2>/dev/null; docker stop $N >/dev/null; docker rm $N >/dev/null
