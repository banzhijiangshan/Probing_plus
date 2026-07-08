# probing-test CUDA/NCCL 脚本 Ascend/HCCL 适配测试报告

测试时间：2026-07-07  
远端服务器：`root@10.140.158.149 -p 49285`  
远端目录：`/root/probing_test_kingsley`  
原仓库：`https://github.com/Kingsley-Yoimiya/probing-test`

## 本次改造内容

在不覆盖原 CUDA/NCCL 脚本的前提下，新增 Ascend/HCCL 版本：

- `/root/probing_test_kingsley/scripts/ascend_utils.py`
  - 优先检测 `torch_npu` + `torch.npu`
  - NPU 可用时使用 `npu:{LOCAL_RANK}` 和 `hccl`
  - 否则回退 CUDA/NCCL 或 CPU/Gloo
- `/root/probing_test_kingsley/scripts/mini_ddp_train_ascend.py`
  - 原 `mini_ddp_train.py` 的 Ascend/HCCL 版
  - 将 `backend="nccl"` 改为动态选择，Ascend 下为 `hccl`
  - 将 CUDA device 逻辑改为 NPU 优先
- `/root/probing_test_kingsley/scripts/megatron_train_ascend.py`
  - 原 mini Megatron-style 训练脚本的 Ascend 版
  - 保留 probing span、event、training phase、memory summary 等采集路径
- `/root/probing_test_kingsley/scripts/run_ascend_usecases.sh`
  - Ascend 测试矩阵入口
  - 包含单进程 phase/manual span/grad accum 和 HCCL DDP 四类测试
- `/root/probing_test_kingsley/scripts/generate_ascend_report.py`
  - 自动生成 Markdown 报告

## 远端环境验证

- Ascend/CANN 环境可见：`npu-smi info` 能看到 16 个 Ascend 910 chip，状态 OK。
- Probing 可用：复用 `/root/probing_test/repo/.venv/bin/probing`，版本 `0.2.5`。
- Python：`/root/probing_test/repo/.venv/bin/python`，Python 3.11.6。
- 缺失训练运行时：
  - `torch`: 不存在
  - `torch_npu`: 不存在
  - `numpy`: 不存在
- 本地 wheel 搜索结果：
  - 仅发现 `/usr/local/Ascend/nnal/atb/8.3.RC2/whl/torch_atb-0.0.1-cp311-none-any.whl`
  - 未发现 PyTorch 或 torch-npu wheel

## 测试执行结果

执行命令：

```bash
cd /root/probing_test_kingsley
ROOT=/root/probing_test_kingsley PROBING_ROOT=/root/probing_test/repo \
  bash scripts/run_ascend_usecases.sh
```

生成日志目录：

`/root/probing_test_kingsley/logs/ascend_20260707_040757`

生成报告：

`/root/probing_test_kingsley/logs/ascend_20260707_040757/ASCEND_REPORT.md`

测试矩阵状态：

| Case | 状态 | 原因 |
|------|------|------|
| TC01_ascend_tiny_phase | SKIP | 缺 PyTorch，无法运行 Ascend-aware 单进程训练 |
| TC02_ascend_manual_span | SKIP | 缺 PyTorch，无法运行 manual span 训练 |
| TC03_ascend_grad_accum | SKIP | 缺 PyTorch，无法运行梯度累积训练 |
| TC04_ascend_hccl_ddp | SKIP | 缺 `torch_npu`，无法初始化 HCCL process group |

## 结论

CUDA/NCCL 脚本已经完成 Ascend/HCCL 版本改造，并通过了远端语法检查和环境预检；测试矩阵也已实际执行。

但当前服务器缺少 `torch` 和 `torch_npu`，因此无法真正启动 NPU/HCCL 训练，也无法验证 `hccl.*` 表是否在真实 collective 中产生数据。这个阻断不是脚本语法或 probing 构建问题，而是 Ascend PyTorch 运行时缺失。

## 下一步要求

若要继续完成真实 Ascend/HCCL 训练验证，需要先安装与当前 CANN 8.3.RC2、Python 3.11、aarch64 匹配的：

- PyTorch
- torch-npu
- 必要时安装 numpy

安装完成后可直接复跑：

```bash
cd /root/probing_test_kingsley
ROOT=/root/probing_test_kingsley PROBING_ROOT=/root/probing_test/repo \
  bash scripts/run_ascend_usecases.sh
```

预期可验证：

- `PROBING=1` 下 Ascend 单进程训练的 `python.trace_event`
- `probing memory` 的 host memory 数据
- `torch_npu` 环境下的 NPU memory summary
- `torchrun + backend=hccl` 的 DDP/HCCL 初始化与 collective 路径
- 如启用 HCCL profiling shim，可进一步查询 `hccl.host_ops`、`hccl.collectives`、`hccl.tasks`
