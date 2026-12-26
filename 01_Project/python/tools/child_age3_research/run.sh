#!/usr/bin/env bash
# Run from the study root. One checkpoint owner, one experiment at a time.
set -euo pipefail
umask 077
study="$(pwd -P)"
root="$(dirname "$(dirname "$study")")"
test "$(id -un)" = crc_unity
test "$root" = /home/crc_unity/jw_studio/audio_recognition
test -s preflight.json
test -s deadline.txt
cd "$root"
. ./env.sh
cd "$study"
test "$AUDIO_ROOT" = "$root"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=917
exec 9>pipeline.lock
flock -n 9 || exit 90
test ! -e comparison.json
echo $$ > pipeline.pid
phase=init
arm=all
state() {
    printf '%s %s %s %s\n' "$(date -Is)" "$1" "$phase" "$arm" >pipeline.tmp
    mv pipeline.tmp pipeline.state
}
trap 'state "error-$?"' ERR
trap 'state interrupted; exit 1' HUP INT TERM
mkdir -p logs
deadline=$(tr -d '\r\n' <deadline.txt)
[[ "$deadline" =~ ^[0-9]+$ ]]
for phase in train test; do
    for arm in speed speed10 zero3; do
        goal="$arm/endpoint.json"
        if [ "$phase" = test ]; then goal="$arm/result.json"; fi
        if [ -s "$goal" ]; then continue; fi
        opts=()
        if [ "$phase" = train ] && [ -s "$arm/checkpoints/committed.json" ]; then
            opts+=(--resume)
        fi
        if [ -e pause.request ] || [ -e "$arm/pause.request" ]; then state paused; exit 2; fi
        if [ "$(date +%s)" -ge "$deadline" ]; then state deadline; exit 3; fi
        state running
        echo "$(date -Is) $phase $arm"
        python -Bu engine/trial.py "$arm" "$phase" "${opts[@]}" >> "logs/$arm-$phase.log" 2>&1
        test -s "$goal"
    done
done
phase=compare
arm=all
state running
python -Bu tools/endpoints.py > logs/comparison.log 2>&1
test -s comparison.json
state complete
