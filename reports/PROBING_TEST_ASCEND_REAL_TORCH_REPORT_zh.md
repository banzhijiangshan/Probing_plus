# probing-test Ascend/HCCL 真实 torch_npu 训练测试报告

测试时间：2026-07-07  
服务器：`root@10.140.158.149 -p 49285`  
主机：`probing-real-worker-0`  
远端工作目录：`/root/probing_test_kingsley`  
Probing 源码目录：`/root/probing_src`

## 环境结论

新服务器符合 torch_npu 训练测试要求：

- NPU：`npu-smi` 可见 16 张 Ascend 910，状态 OK。
- Python 环境：`/root/miniconda3/envs/llm_test`
- Python：3.10.19
- PyTorch：`torch 2.7.1+cpu`
- torch-npu：`torch_npu 2.7.1.post2`
- NPU 可用性：`torch.npu.is_available() == True`，`torch.npu.device_count() == 16`
- `torchrun`：来自 `llm_test` 环境，可用。

## 已完成准备

- 远端 GitHub 克隆超时，因此使用本地源码包上传：
  - `/root/probing-src.tgz`
  - `/root/probing-test-kingsley.tgz`
- 安装 Rust 1.88 到：
  - `/root/rust188/install`
- 在 `llm_test` 环境中构建并安装 Probing：
  - 版本：`probing 0.2.5`
  - 构建命令核心参数：`MATURIN_FEATURES=extension-module,gpu,kmsg`
  - HCCL shim：`/root/probing_src/python/probing/shim/hccl/libprofapi.so`
- 安装并启用 develop hook：
  - `/root/miniconda3/envs/llm_test/lib/python3.10/site-packages/probing_hook.pth`

## Ascend/HCCL 测试矩阵结果

测试脚本：

```bash
cd /root/probing_test_kingsley
ROOT=/root/probing_test_kingsley \
PROBING_ROOT=/root/probing_src \
VENV=/root/miniconda3/envs/llm_test \
CLI=/root/miniconda3/envs/llm_test/bin/probing \
ASCEND_COLLECT_DELAY=7 \
bash scripts/run_ascend_usecases.sh
```

结果目录：

`/root/probing_test_kingsley/logs/ascend_20260707_143748`

自动报告：

`/root/probing_test_kingsley/logs/ascend_20260707_143748/ASCEND_REPORT.md`

| Case | 状态 | 说明 |
|------|------|------|
| TC01_ascend_tiny_phase | PASS | NPU 单进程 tiny 训练启动，probing tables/backtrace/memory/trace_event 可查询 |
| TC02_ascend_manual_span | PASS | NPU wide 模型训练，manual span、forward/backward/optimizer/train.step、train.metrics 可见 |
| TC03_ascend_grad_accum | PASS | NPU 梯度累积训练，forward/backward 多 micro-step trace 可见 |
| TC04_ascend_hccl_ddp | PASS | `torchrun --nproc_per_node=2` + `backend=hccl` DDP 完成 |

关键证据：

- TC02 输出：`device=npu:0 backend=hccl torch_npu=True probing=True`
- TC02 trace_event 包含：`forward`、`backward`、`optimizer`、`train.step`、`train.metrics`
- TC03 输出：`preset=grad_accum`，多 step loss 与 NPU memory summary 正常
- TC04 输出：`ASCEND_DDP_DONE ... backend=hccl torch_npu=True`
- 测试后 `npu-smi` 显示无残留训练进程

## DDP 专项补充

额外执行了一个 DDP 长停留测试，结果目录：

`/root/probing_test_kingsley/logs/ddp_probe_20260707_144035`

手动查询 rank 进程 `37451` 的结果：

- `trace_event_rank.sql`：包含 `ddp-epoch`、`forward`、`backward`、`optimizer`、`train.step`
- `comm_collective_rank.sql`：表可查询，但当前无行

解释：torch-npu/HCCL DDP 训练成功，probing 的 Python trace_event 能捕捉训练 phase；但 `python.comm_collective` 当前没有记录到 HCCL collective 行，说明这一路 collective hook 可能尚未覆盖 torch-npu/HCCL，或需要额外启用/适配。

## HCCL shim 单测

执行：

```bash
cd /root/probing_src
cargo test -p probing-hccl-profapi --lib -- --test-threads=1
```

结果：

`11 passed; 0 failed`

日志：

`/root/probing_src/cargo_test_hccl_profapi_serial.log`

## 已知问题

1. `gpu.utilization` 查询报错：`table 'probe.gpu.utilization' not found`
   - 原因：Probing 的 GPU utilization 表目前没有识别 Ascend NPU 为该表数据源。
   - 影响：不影响 Python trace_event/backtrace/memory/HCCL DDP 训练验证。

2. `/root/.bashrc` 中引用了不存在的 `/usr/local/Ascend/driver/bin/setenv.bash`
   - 每次 SSH 会打印 warning。
   - 实际测试通过显式 source `/usr/local/Ascend/ascend-toolkit/set_env.sh` 和 `LD_LIBRARY_PATH` 修正。

3. `python.comm_collective` 在 torch-npu/HCCL DDP 中无记录
   - HCCL DDP 训练成功，但 collective SQL 表为空。
   - 后续若要分析 HCCL collective，需要优先验证/启用 HCCL profiling shim 的真实运行链路。

## 重要路径

- 主报告：`/root/probing_test_kingsley/PROBING_TEST_ASCEND_REAL_TORCH_REPORT_zh.md`
- 自动矩阵报告：`/root/probing_test_kingsley/logs/ascend_20260707_143748/ASCEND_REPORT.md`
- 矩阵日志目录：`/root/probing_test_kingsley/logs/ascend_20260707_143748`
- DDP 专项日志目录：`/root/probing_test_kingsley/logs/ddp_probe_20260707_144035`
- Probing 构建日志：`/root/probing_src/make_core_llm_test.log`
- HCCL shim 单测日志：`/root/probing_src/cargo_test_hccl_profapi_serial.log`
