#!/usr/bin/env bash
set -u

PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
source /root/miniconda3/etc/profile.d/conda.sh
conda activate llm_test
source /usr/local/Ascend/cann-8.5.0/set_env.sh >/dev/null 2>&1 || true

export PYTHONPATH=/root/probing_src/python:/root/probing_test_kingsley/scripts:${PYTHONPATH:-}
SHIM_DIR=$(python -m probing.hccl --shim-dir)
export PROBING_HCCL_PROFAPI_REAL=/usr/local/Ascend/cann-8.5.0/aarch64-linux/lib64/libprofapi.so
export PROBING_HCCL_SHIM_LOG=1
export PROBING_LOGLEVEL=info
export LD_LIBRARY_PATH="$SHIM_DIR:/usr/local/Ascend/cann-8.5.0/aarch64-linux/lib64:${LD_LIBRARY_PATH:-}"
export LD_PRELOAD="$SHIM_DIR/libprofapi.so${LD_PRELOAD:+:$LD_PRELOAD}"
export PROBING=2
export ASCEND_DDP_STEPS=12
export ASCEND_POST_TRAIN_SLEEP=45

D=/root/probing_test_kingsley/logs/hccl_shim_$(date +%Y%m%d_%H%M%S)
mkdir -p "$D"
echo "$D" > /root/probing_test_kingsley/logs/latest_hccl_shim_dir.txt
env | sort > "$D/env.txt"

cd /root/probing_test_kingsley
torchrun --nproc_per_node=2 --master_port=29655 scripts/mini_ddp_train_ascend.py >"$D/train.log" 2>"$D/train.err" &
TPID=$!
echo "$TPID" > "$D/torchrun.pid"

sleep 18
pgrep -af mini_ddp_train_ascend.py > "$D/pgrep.txt" || true
PID=$(grep -- "-u scripts/mini_ddp_train_ascend.py" "$D/pgrep.txt" | awk '{print $1; exit}')
if [ -z "${PID:-}" ]; then
  PID=$(awk '/python/ && !/torchrun/ {print $1; exit}' "$D/pgrep.txt")
fi
echo "$PID" > "$D/target_pid.txt"

if [ -n "${PID:-}" ]; then
  PROBING=0 probing -t "$PID" tables > "$D/tables.txt" 2>&1 || true
  PROBING=0 probing -t "$PID" query "SELECT * FROM hccl.collectives LIMIT 30" > "$D/hccl_collectives.txt" 2>&1 || true
  PROBING=0 probing -t "$PID" query "SELECT * FROM hccl.tasks LIMIT 30" > "$D/hccl_tasks.txt" 2>&1 || true
  PROBING=0 probing -t "$PID" query "SELECT row_source, count(*) AS n FROM hccl.collectives GROUP BY row_source" > "$D/hccl_collectives_count.txt" 2>&1 || true
  PROBING=0 probing -t "$PID" query "SELECT op_name, count(*) AS n FROM hccl.collectives GROUP BY op_name" > "$D/hccl_collectives_by_op.txt" 2>&1 || true
  PROBING=0 probing -t "$PID" query "SELECT op_name, count, data_type, duration_ns FROM hccl.collectives LIMIT 30" > "$D/hccl_collectives_selected.txt" 2>&1 || true
  PROBING=0 probing -t "$PID" query "SELECT task_name, local_rank, remote_rank, rank_size, data_size, task_id, stream_id, link_type, transport_type, rdma_type, duration_est_us FROM hccl.tasks LIMIT 30" > "$D/hccl_tasks_selected.txt" 2>&1 || true
  PROBING=0 probing -t "$PID" query "SELECT * FROM python.comm_collective LIMIT 10" > "$D/python_comm_collective.txt" 2>&1 || true
fi

wait "$TPID"
STATUS=$?
echo "$STATUS" > "$D/status.txt"
echo "LOGDIR=$D"
