#!/usr/bin/env bash
set -u
PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
source /root/miniconda3/etc/profile.d/conda.sh
conda activate llm_test
source /usr/local/Ascend/cann-8.5.0/set_env.sh >/dev/null 2>&1 || true

ROOT=/root/probing_test_kingsley
SCRIPT=$ROOT/scripts/ascend16_ddp_compare_long_profiler.py
RUN_DIR=$ROOT/logs/ascend16_long_full_profiler_$(date +%Y%m%d_%H%M%S)
mkdir -p "$RUN_DIR"
echo "$RUN_DIR" > "$ROOT/logs/latest_ascend16_long_full_profiler_dir.txt"

export PYTHONPATH=/root/probing_src/python:$ROOT/scripts:${PYTHONPATH:-}
export ASCEND16_STEPS=${ASCEND16_STEPS:-100}
export ASCEND16_WARMUP=${ASCEND16_WARMUP:-10}
export ASCEND16_POST_SLEEP=0

run_mode() {
  local mode=$1
  local port=$2
  local out_dir="$RUN_DIR/$mode"
  mkdir -p "$out_dir"
  export ASCEND16_MODE="$mode"
  export ASCEND16_OUT_DIR="$out_dir"
  unset LD_PRELOAD
  unset PROBING

  if [ "$mode" = "probing" ]; then
    local shim_dir
    shim_dir=$(python -m probing.hccl --shim-dir)
    export PROBING=2
    export PROBING_LOGLEVEL=warn
    export PROBING_HCCL_PROFAPI_REAL=/usr/local/Ascend/cann-8.5.0/aarch64-linux/lib64/libprofapi.so
    export LD_LIBRARY_PATH="$shim_dir:/usr/local/Ascend/cann-8.5.0/aarch64-linux/lib64:${LD_LIBRARY_PATH:-}"
    export LD_PRELOAD="$shim_dir/libprofapi.so"
    export ASCEND16_POST_SLEEP=60
  else
    export ASCEND16_POST_SLEEP=0
  fi

  cd "$ROOT"
  echo "RUN_MODE=$mode OUT=$out_dir STEPS=$ASCEND16_STEPS WARMUP=$ASCEND16_WARMUP" | tee "$out_dir/run.info"
  torchrun --nproc_per_node=16 --master_port="$port" "$SCRIPT" >"$out_dir/train.log" 2>"$out_dir/train.err" &
  local launcher=$!
  echo "$launcher" > "$out_dir/launcher.pid"

  if [ "$mode" = "probing" ]; then
    sleep 45
    pgrep -af ascend16_ddp_compare_long_profiler.py > "$out_dir/pgrep.txt" || true
    local pid
    pid=$(grep -- "ascend16_ddp_compare_long_profiler.py" "$out_dir/pgrep.txt" | grep -v torchrun | awk '{print $1; exit}')
    echo "$pid" > "$out_dir/target_pid.txt"
    if [ -n "${pid:-}" ]; then
      PROBING=0 probing -t "$pid" query -f csv "SELECT op_name, count(*) AS n FROM hccl.collectives GROUP BY op_name" > "$out_dir/hccl_collectives_by_op.csv" 2>"$out_dir/hccl_collectives_by_op.err" || true
      PROBING=0 probing -t "$pid" query -f csv "SELECT name, phase, record_type, count(*) AS n FROM python.trace_event GROUP BY name, phase, record_type LIMIT 50" > "$out_dir/trace_event_counts.csv" 2>"$out_dir/trace_event_counts.err" || true
    fi
  fi

  wait "$launcher"
  echo "$?" > "$out_dir/status.txt"
}

run_mode baseline 29821
run_mode probing 29822
run_mode torch_profiler_full 29823

echo "RUN_DIR=$RUN_DIR"
