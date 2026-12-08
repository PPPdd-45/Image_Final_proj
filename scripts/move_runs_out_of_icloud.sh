#!/usr/bin/env bash
# Move outputs/runs to ~/fer_finetune_data/runs (outside iCloud) and leave a symlink.
# Waits for training / evaluation jobs that read outputs/runs to finish first.
set -uo pipefail
cd "$(dirname "$0")/.."
SRC=outputs/runs; DST=$HOME/fer_finetune_data/runs
fetch() {  # bring back every offloaded (dataless) file
  for i in $(seq 1 60); do
    files=$(find $SRC -type f -exec ls -lO {} + | awk '/dataless/{print $NF}')
    [ -z "$files" ] && return 0
    for f in $files; do brctl download "$f"; done
    sleep 10
  done
  echo "still dataless:"; echo "$files"; return 1
}
fetch && echo "prefetch ok $(date +%H:%M)"
while pgrep -f "train.py|compare_data_aug|ladder_metrics|ladder_timing" >/dev/null || [ ! -f outputs/ladder_timing.md ]; do sleep 60; done
fetch || exit 1
rsync -a $SRC/ $DST/ || exit 1
a=$(find $SRC -type f | wc -l); b=$(find $DST -type f | wc -l)
sa=$(find $SRC -type f -exec stat -f %z {} + | awk '{s+=$1} END {print s}')
sb=$(find $DST -type f -exec stat -f %z {} + | awk '{s+=$1} END {print s}')
echo "files $a -> $b, bytes $sa -> $sb"
[ "$a" = "$b" ] && [ "$sa" = "$sb" ] || { echo "MISMATCH, original left in place"; exit 1; }
mv $SRC outputs/runs_icloud_old && ln -s $DST $SRC && rm -rf outputs/runs_icloud_old
ls -la outputs | grep runs
echo MOVE_DONE $(date +%H:%M)
