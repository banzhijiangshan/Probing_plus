# Probing 在 Ascend 910C 服务器上的测试报告

测试时间：2026-07-07  
远端服务器：`root@10.140.158.149 -p 49285`  
测试目录：`/root/probing_test`  
仓库版本：`DeepLink-org/probing` commit `4e847db`

## 结论

Probing 的核心 Python/Rust 运行时、SQL 查询、backtrace、memory、site hook、Linux attach 注入，以及 HCCL/NCCL 相关 shim 构建在该 Ascend/aarch64 服务器上基本可运行。

实际 NPU 训练负载未完成验证，原因是服务器当前 Python 环境没有 `torch`/`torch_npu`，仓库自身也没有 Ascend 训练样例；因此只能验证 Probing 工具链和 HCCL shim，而不能验证真实 HCCL collective 事件表是否在训练中产生日志。

## 环境

- OS：openEuler/aarch64，内核 `5.10.0-216.0.0.115.oe2203sp4.shengteng.aarch64`
- NPU：`npu-smi` 可见 16 个 Ascend 910 chip，均为 OK
- CANN：`/usr/local/Ascend/ascend-toolkit/8.3.RC2`
- Python：3.11.6
- 初始缺失：`pip`、`rust/cargo`、`python3-devel`、`maturin`、`torch`、`torch_npu`

## 已处理的问题

1. `npu-smi` 初始缺少 `libdrvdsmi_host.so`
   - 处理：加载 `/usr/local/Ascend/ascend-toolkit/set_env.sh`，并加入 `/usr/local/Ascend/driver/lib64/driver` 到 `LD_LIBRARY_PATH`。

2. 服务器缺少构建工具
   - 处理：通过 `dnf` 安装 `python3-pip python3-devel rust cargo openssl-devel python3-build python3-maturin python3-pytest python3-pyyaml python3-coverage`。

3. openEuler 自带 Rust 1.86 不满足 DataFusion 54 的 MSRV
   - 处理：通过 USTC rustup 镜像安装 Rust 1.88.0。

4. 代码使用 `is_multiple_of`，在 Rust 1.86 上会编译失败
   - 处理：将相关处替换为等价 `% n == 0`。安装 Rust 1.88 后主构建不再依赖该修复，但该补丁提高了旧工具链兼容性。

5. 系统 `maturin 1.1.0` 不支持 `pyproject.toml` 的 `license-files`
   - 处理：测试副本中临时移除该字段后可构建。

6. Linux 默认 Makefile 开启 `gpu-cuda`
   - 处理：Ascend 机器上使用 `MATURIN_FEATURES=extension-module,gpu,kmsg` 构建，避免 CUDA 依赖。

7. develop 安装下 `inject` 推断 `libprobing.so` 路径为 `/usr/bin/libprobing.so`
   - 处理：临时建立 `/usr/bin/libprobing.so -> /root/probing_test/repo/target/debug/libprobing.so` 后，attach 注入可继续验证。

## 测试结果

通过项：

- `make PYTHON=python3 DEBUG=1 MATURIN_FEATURES=extension-module,gpu,kmsg core` 构建成功。
- `.venv/bin/probing --version` 成功，版本 `0.2.5`，rustc `1.88.0`。
- HCCL shim 构建成功：`python/probing/shim/hccl/libprofapi.so`。
- NCCL profiler 库构建成功：`python/probing/libs/libprobing_nccl_profiler.so`。
- `PROBING=1` 进程内启动后：
  - `probing list` 可发现目标 PID。
  - `probing tables` 可列出 `cluster/cpu/gpu/probing/process/python/rdma` 等 schema。
  - `probing backtrace` 可输出 Python 与 Rust/C/C++ 混合调用栈。
  - `probing query "SELECT ... FROM python.backtrace ..."` 可返回 SQL 结果。
  - `probing memory` 可返回 host RSS 和 thread_count。
- `PROBING=2` 示例 hook 测试通过，父进程和子进程均 Loaded=True。
- HCCL shim 单测串行通过：`11 passed`。
- Linux attach 注入：
  - 补齐 `libprobing.so` 路径后，普通 Python 进程可注入。
  - 注入后 SQL 查询 `python.backtrace` 可返回结果。

限制或失败项：

- `gpu.devices` 表在 Ascend 环境下可查询但为空，说明当前 `gpu` 扩展没有把 Ascend NPU 识别为 GPU device 表数据。
- `probing eval` 在该测试目标上返回 `SystemExit: 1`，未能验证 eval 输出。
- attach 后 `probing backtrace` 命令曾出现响应解析错误，但同一目标的 SQL 查询 `python.backtrace` 成功，偏向 CLI 展示层/响应格式问题。
- HCCL shim 单测默认并行运行时 8/11 通过、3 个 writer 测试失败；串行 `--test-threads=1` 全部通过，说明测试存在共享 `PROBING_DATA_DIR` 或全局状态隔离问题。
- Python pytest 使用系统 pytest 7.4.4 时不满足仓库 `pytest>=8.0` 配置；绕过配置跑轻量测试为 6/7 通过，失败用例是用系统 Python 写 `/usr/local/lib64/python3.11/site-packages/probing_hook.pth` 路径不存在，非 `.venv` 正式验证路径。
- 未安装 `torch`/`torch_npu`，无法运行真实 Ascend 训练或 HCCL collective 事件验证。

## 结果文件路径

远端主要结果目录：

- `/root/probing_test/results`
- `/root/probing_test/*.log`
- `/root/probing_test/repo`

关键日志：

- `/root/probing_test/make_core_rust188_no_cuda.log`
- `/root/probing_test/cargo_test_hccl_profapi_serial.log`
- `/root/probing_test/cargo_test_hccl_profapi.log`
- `/root/probing_test/pytest_unit_light_no_config.log`
- `/root/probing_test/dev_pth_install.log`
- `/root/probing_test/rustup_install_1.88_ustc.log`

关键结果：

- `/root/probing_test/results/tables.txt`
- `/root/probing_test/results/backtrace.txt`
- `/root/probing_test/results/query_backtrace.txt`
- `/root/probing_test/results/query_gpu_devices.txt`
- `/root/probing_test/results/memory.txt`
- `/root/probing_test/results/example_test_probing.txt`
- `/root/probing_test/results/inject_plain3_query.txt`

报告文件：

- `/root/probing_test/PROBING_ASCEND910C_TEST_REPORT_zh.md`

## 建议

1. 仓库 `Makefile` 不应在所有 Linux 平台默认开启 `gpu-cuda`，建议检测 CUDA 或提供 Ascend/CPU-only 构建目标。
2. 注入库路径不应从 Python console script 的 `/proc/self/exe` 推断，develop 安装下应优先使用 `_core`/wheel 中实际 `libprobing.so` 路径。
3. HCCL writer 测试需要隔离 `PROBING_DATA_DIR` 和全局 writer 状态，或强制串行。
4. 如需完成真实 Ascend 训练验证，需要先安装与 CANN 8.3.RC2 匹配的 `torch` 和 `torch_npu`，再运行 HCCL collective workload，并查询 `hccl.host_ops/hccl.collectives/hccl.tasks`。
