#!/usr/bin/env bash
# Launch line at the default: today's experiments/scaling_pilot/launch.sh and the one of the given commit (HEAD) pass to sbatch
# the same arguments and the same STREAM_* variables for every earlier arm (STREAM_BACKBONE absent, so
# massive_node.sh does not add --backbone); the backbone arms (dgcnn, pointnet, _pure, S_nodiff, S_nograd)
# add ONLY STREAM_BACKBONE and their width.
#   experiments/backbone_ablation/test_launch_env.sh [commit]          (frontend; no job: fake sbatch)
set -euo pipefail
cd "$(dirname "$0")/../.."
REF="${1:-HEAD}"
T=$(mktemp -d)
OLD=experiments/scaling_pilot/.launch_ref_$$.sh
trap 'rm -rf "$T" "$OLD"' EXIT
git show "$REF:experiments/scaling_pilot/launch.sh" > "$OLD"
chmod +x "$OLD"
mkdir "$T/bin"
cat > "$T/bin/sbatch" <<'EOF'
#!/usr/bin/env bash
{ printf '%s\n' "$@"; env | grep -E '^(STREAM|SP|FORMA|EXPERIMENTS)_' | sort; } > "$DUMP"
echo 4242
EOF
chmod +x "$T/bin/sbatch"
dump() {   # script mode arm -> file
  DUMP="$4" PATH="$T/bin:$PATH" STREAM_OUT="$T/out" "$1" "$2" "$3" 40000 2-00:00:00 > /dev/null
}
for arm in S M L XL Scrop Sexpr; do
  for mode in smoke run; do
    dump "$OLD" "$mode" "$arm" "$T/old"
    dump experiments/scaling_pilot/launch.sh "$mode" "$arm" "$T/new"
    diff "$T/old" "$T/new" > /dev/null || { echo "DIFFERENT: $mode $arm"; diff "$T/old" "$T/new"; exit 1; }
  done
  echo "equal: $arm (smoke and run)"
done
dump experiments/scaling_pilot/launch.sh run S "$T/S"
for arm in dgcnn pointnet dgcnn_pure pointnet_pure S_nodiff S_identity S_nograd; do
  dump experiments/scaling_pilot/launch.sh run "$arm" "$T/$arm"
  d=$( (diff "$T/S" "$T/$arm" || true) | grep -E '^[<>]' | sed 's/^> /+/;s/^< /-/' | sort | xargs)
  echo "$arm vs S: $d"
done
echo OK
