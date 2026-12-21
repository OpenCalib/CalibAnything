#!/usr/bin/env bash
# Headless CalibAnything demo on the authors' processed sample data.
#  1. KITTI example with the authors' calib.json (5 frames, initial guess = axis permutation)
#  2. nuScenes example with the authors' calib.json (initial guess = ground truth)
#  3. KITTI with DEMO_PERTURB_RUNS initial guesses = GT perturbed by DEMO_ROT_DEG / DEMO_TRANS_M
# PASS criterion (fixed before the first run): on KITTI, run 1 and the mean of runs 3
# have rotation error <= 0.35 deg and translation error <= 0.214 m (2x Table I of the
# paper: 0.174 deg, 10.7 cm).
set -uo pipefail

DATA_ROOT=${DATA_ROOT:-/data}
RUNS=${DEMO_PERTURB_RUNS:-5}
ROT=${DEMO_ROT_DEG:-3}
TRANS=${DEMO_TRANS_M:-0.1}
SEED=${DEMO_SEED:-0}
OUT=${DEMO_OUT:-$(mktemp -d)}
TOOLS=/calibanything/docker/calib_tools.py
ROT_MAX=0.35
TRANS_MAX=0.214

if [ ! -f "$DATA_ROOT/kitti/calib.json" ]; then
    echo "[demo] no data at $DATA_ROOT (expected kitti/calib.json)"; echo "[demo] RESULT: FAIL"; exit 1
fi

run_calib() {  # $1 = json, $2 = output dir, $3 = tag
    mkdir -p "$2"
    ( cd "$2" && run_lidar2camera "$1" ) > "$2/stdout.log" 2>&1
    local rc=$?
    grep -E "Point cloud num|Loss decreases|Error\(|Total calib time" "$2/stdout.log" | sed "s/^/[$3] /"
    if [ $rc -ne 0 ] || [ ! -f "$2/extrinsic.txt" ]; then
        echo "[demo] $3 run_lidar2camera failed (rc=$rc)"; return 1
    fi
    python3 -I "$TOOLS" error "$1" --tag "$3-init"
    python3 -I "$TOOLS" error "$1" "$2/extrinsic.txt" --tag "$3-final" | tee "$2/error.txt"
}

status=0
echo "[demo] output dir: $OUT"
echo "[demo] === 1. KITTI, authors' calib.json ==="
run_calib "$DATA_ROOT/kitti/calib.json" "$OUT/kitti" kitti || status=1
echo "[demo] === 2. nuScenes, authors' calib.json ==="
run_calib "$DATA_ROOT/nuscenes/calib.json" "$OUT/nuscenes" nuscenes || status=1
echo "[demo] === 3. KITTI, $RUNS perturbed initial guesses (rot ${ROT} deg, trans ${TRANS} m) ==="
for i in $(seq 1 "$RUNS"); do
    d="$OUT/kitti_perturbed_$i"
    python3 -I "$TOOLS" make-config "$DATA_ROOT/kitti/calib.json" "$d" --seed $((SEED + i)) \
        --rot-deg "$ROT" --trans-m "$TRANS" > /dev/null
    run_calib "$d/calib.json" "$d" "pert$i" || status=1
done

python3 -I - "$OUT" "$RUNS" "$ROT_MAX" "$TRANS_MAX" "$status" <<'PY'
import re
import sys

out, runs, rot_max, trans_max, status = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])


def read(path):
    try:
        with open(path) as f:
            s = f.read()
    except OSError:
        return None
    return float(re.search(r"rot_angle_deg=([\d.]+)", s).group(1)), float(re.search(r"trans_m=([\d.]+)", s).group(1))


k = read(out + "/kitti/error.txt")
n = read(out + "/nuscenes/error.txt")
p = [read("%s/kitti_perturbed_%d/error.txt" % (out, i)) for i in range(1, runs + 1)]
p = [x for x in p if x is not None]
ok = status == 0 and k is not None and len(p) == runs
msg = []
if k:
    msg.append("kitti rot=%.3fdeg trans=%.3fm" % k)
    ok = ok and k[0] <= rot_max and k[1] <= trans_max
if n:
    msg.append("nuscenes rot=%.3fdeg trans=%.3fm" % n)
if p:
    mr = sum(x[0] for x in p) / len(p)
    mt = sum(x[1] for x in p) / len(p)
    msg.append("kitti perturbed x%d mean rot=%.3fdeg trans=%.3fm (max %.3f / %.3f)"
               % (len(p), mr, mt, max(x[0] for x in p), max(x[1] for x in p)))
    ok = ok and mr <= rot_max and mt <= trans_max
msg.append("paper Table I KITTI: 0.174deg 0.107m; threshold %.3fdeg %.3fm" % (rot_max, trans_max))
print("[demo] RESULT: %s (%s)" % ("PASS" if ok else "FAIL", "; ".join(msg)))
sys.exit(0 if ok else 1)
PY
