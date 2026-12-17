#!/usr/bin/env bash
# Copy of the C3F store from <local-raid> of one V100 to <local-raid> of the other (26 October: part A on <host> and <host>, SAME
# store), going through shared storage in pieces of 32 shards (~242 GB): on shared storage always >= 300 GB free (quota). Two jobs:
#   src (node with the store): for each piece md5 + copy into <stage>/p<k>, then READY; waits for dst to consume it
#   dst (destination node):    for each piece copy to <local-raid>, md5 against the one of src, delete <stage>/p<k>, DONE
# index.npz and manifest.json last (the store is complete only with both: train_body.sh checks them).
#   bash experiments/backbone_ablation/store_copy.sh src|dst <stage>        (inside a job on the right node)
set -euo pipefail
MODE="${1:?src|dst}" STAGE="${2:?stage on shared storage}"
STORE="${BB_STORE:-<local-raid>/$USER/forma_v3_store_c3f}" P=32 NS=64   # BB_STORE: only for the test
mkdir -p "$STAGE"
for (( k = 0; k * P < NS; k++ )); do
  d="$STAGE/p$k" sh=$(seq -f "shards/shard_%03g" $(( k * P )) $(( (k + 1) * P - 1 )) | sed 's/$/.bin/;p;s/\.bin$/.json/' | sort)
  if [[ "$MODE" == src ]]; then
    [[ -f "$d/DONE" ]] && continue
    until [[ ! -d "$STAGE/p$(( k - 1 ))" || -f "$STAGE/p$(( k - 1 ))/DONE" ]]; do sleep 30; done   # one piece at a time
    rm -rf "$STAGE/p$(( k - 1 ))"
    mkdir -p "$d/shards"
    (cd "$STORE" && md5sum $sh) > "$d/md5.txt"
    (cd "$STORE" && printf '%s\n' $sh | xargs -P 8 -I{} cp {} "$d/{}")
    touch "$d/READY"; echo "$(date +%T) src: piece $k ready ($(du -sh "$d" | cut -f1))"
  else
    until [[ -f "$d/READY" ]]; do sleep 30; done
    mkdir -p "$STORE/shards"
    (cd "$d" && printf '%s\n' $sh | xargs -P 8 -I{} cp {} "$STORE/{}")
    (cd "$STORE" && md5sum -c --quiet "$d/md5.txt") || { echo "ERROR: md5 of piece $k" >&2; exit 1; }
    rm -rf "$d/shards"; touch "$d/DONE"; echo "$(date +%T) dst: piece $k copied and verified"
  fi
done
if [[ "$MODE" == src ]]; then
  until [[ -f "$STAGE/p$(( k - 1 ))/DONE" ]]; do sleep 30; done
  rm -rf "$STAGE/p$(( k - 1 ))"
  (cd "$STORE" && md5sum index.npz manifest.json) > "$STAGE/md5_index.txt"
  cp "$STORE/index.npz" "$STORE/manifest.json" "$STAGE/" && touch "$STAGE/READY_INDEX"
  echo "$(date +%T) src: index ready"
else
  until [[ -f "$STAGE/READY_INDEX" ]]; do sleep 30; done
  cp "$STAGE/index.npz" "$STORE/index.tmp.npz" && cp "$STAGE/manifest.json" "$STORE/manifest.tmp.json"
  mv "$STORE/index.tmp.npz" "$STORE/index.npz" && mv "$STORE/manifest.tmp.json" "$STORE/manifest.json"
  (cd "$STORE" && md5sum -c --quiet "$STAGE/md5_index.txt") || { echo "ERROR: md5 of the index" >&2; exit 1; }
  rm -rf "$STAGE"; echo "$(date +%T) dst: store complete in $STORE ($(du -sh "$STORE" | cut -f1))"
fi
