#!/usr/bin/env bash
set -euo pipefail
umask 077
cd /home/crc_unity/jw_studio/audio_recognition
test "$(id -un)" = crc_unity
test "$(pwd -P)" = "$PWD"
source ./env.sh
cd "$AUDIO_ROOT/runs/huge-jamo-age3-balance-20261224"
test "$(pwd -P)" = "$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=917
exec 9>pipeline.lock
flock -n 9 || exit 90
echo $$ > pipeline.pid
phase=start
arm=all
state() {
    printf '%s %s %s %s\n' "$(date -Is)" "$1" "$phase" "$arm" >pipeline.tmp
    mv pipeline.tmp pipeline.state
}
trap 'state "error-$?"' ERR
trap 'state interrupted; exit 1' HUP INT TERM
test -s preflight.json
test ! -e pause.request
test ! -e comparison.json
for phase in train test; do
    for arm in speaker age both; do
        goal="$arm/endpoint.json"
        if [ "$phase" = test ]; then goal="$arm/result.json"; fi
        if [ -s "$goal" ]; then continue; fi
        opts=()
        if [ "$phase" = train ] && [ -e "$arm" ]; then
            if [ "$#" -ne 1 ] || [ "$1" != --resume ]; then state review; exit 1; fi
            if [ -s "$arm/checkpoints/committed.json" ]; then opts+=(--resume); fi
        fi
        test ! -e pause.request
        test ! -e "$arm/pause.request"
        state running
        echo "$(date -Is) $phase $arm"
        python -Bu tools/trial.py "$arm" "$phase" "${opts[@]}" >> "logs/$arm-$phase.log" 2>&1
        test -s "$goal"
    done
done
phase=compare
arm=all
state running
python -Bu tools/analysis.py > logs/comparison.log 2>&1
test -s comparison.json
state complete
