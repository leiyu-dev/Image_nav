set -o pipefail
mkdir -p runs/repro
for case in 0 1; do
  bash scripts/run_go2_sim.sh --headless --seed 9101 --case "$case" \
    | tee "runs/repro/default-case-$case.log"
done
bash scripts/run_go2_sim.sh --headless --seed 9101 --case 0 \
  --goal assets/examples/doorway/goal.png
