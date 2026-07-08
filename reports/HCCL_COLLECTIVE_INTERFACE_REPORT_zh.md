# Probing HCCL collective 明细采集接口开发与验证报告

## 实验目标

本次工作的目标是让 Probing 在 Ascend/HCCL 训练中捕捉 collective 明细。参考 Probing 在 NCCL 场景中通过 profiler 插件获得 `nccl.proxy_ops`、`nccl.net_qp` 等底层通信信息的思路，本次重点验证 HCCL 是否有类似可被动接入的接口，并在可行路径上实现 Ascend/HCCL 适配。

## 接口调研结论

CANN/HCCL 没有发现与 NCCL profiler plugin 完全对应的 `proxy_ops`、`net_qp` 这类公开接口。HCCL 暴露的可用路径主要有两类：

1. CANN MSProf `libprofapi.so` report 接口。
   Probing 原本已经有 `libprofapi.so` shim，目标是拦截 `MsprofReportApi`、`MsprofReportCompactInfo`、`MsprofReportAdditionalInfo` 并写入 `hccl.host_ops`、`hccl.collectives`、`hccl.tasks` 等表。

2. HCCL C API 符号。
   HCCL 动态库公开 `HcclAllReduce`、`HcclAllGather`、`HcclBroadcast`、`HcclReduceScatter` 等函数。这些函数可以通过 `LD_PRELOAD` wrapper 拦截，在调用真实 HCCL 函数前后记录 host 侧 collective 调用信息。

实际验证显示，普通 torch-npu DDP 训练虽然会加载 `libprofapi.so`，但不会自动触发 MSProf report 数据上报。因此仅依赖 MSProf report shim，在没有显式开启 CANN profiler 的训练中不能稳定产生 `hccl.tasks` 或 MSProf 来源的 `hccl.collectives`。

## 实现内容

本次实现了两部分增强。

第一部分是修正和补强现有 HCCL MSProf shim：

- 按 CANN 8.x 头文件修正 `MsprofHCCLOPInfo` packed 布局解析。
- 按 CANN 8.x `MsprofAicpuHcclTaskInfo` 修正 HCCL task payload 解析。
- 在 `hccl.tasks` schema 中增加 `task_id` 和 `stream_id` 字段。
- 补全 `libprofapi.so` shim 的符号转发，包括 `MsprofReportData`、`MsprofInit`、`MsprofStart`、`MsprofStop`、`MsprofFinalize`、`MsprofSetConfig`、`MsprofReportEvent` 等，避免替换 `libprofapi.so` 后破坏 torch-npu/CANN 动态链接。

第二部分是新增 HCCL C API wrapper：

- 在同一个 shim 中导出 `HcclAllReduce`、`HcclAllGather`、`HcclBroadcast`、`HcclReduceScatter`、`HcclReduce`。
- 使用 `LD_PRELOAD` 让这些 wrapper 优先于真实 `libhccl.so` 被解析。
- wrapper 调用真实 HCCL 函数，并将 host 侧调用记录写入 `hccl.collectives`。
- 新增的记录使用 `row_source='direct'`，包含 op 名称、data type、host 侧耗时等字段。

## 测试结果

最终验证使用两进程 torch-npu HCCL DDP 训练。训练成功完成 12 step，rank0 输出显示 backend 为 HCCL，设备为 NPU，最终状态为 PASS。

Probing 查询结果显示 worker 进程中出现 `hccl.collectives` 表，并写入 18 条 HCCL collective 记录：

| 来源 | 记录数 |
|---|---:|
| direct | 18 |

按 collective 类型聚合：

| op_name | 记录数 |
|---|---:|
| HcclAllReduce | 13 |
| HcclBroadcast | 4 |
| HcclAllGather | 1 |

明细中可以看到每条记录包含 `op_name`、`data_type` 和 `duration_ns`。例如本次测试中出现了：

- `HcclAllGather`：1 条。
- `HcclBroadcast`：4 条。
- `HcclAllReduce`：13 条。

这说明 Probing 已经能够在普通 torch-npu/HCCL DDP 训练中，通过 HCCL C API wrapper 捕捉实际 collective 调用，而不再只依赖 Python 层 `torch.distributed` hook。

## 结果说明

本次结果说明：

1. HCCL 普通训练路径下，MSProf report 接口不会自动产出 collective 明细；它更适合作为显式 profiler 开启后的采集路径。
2. HCCL C API wrapper 是当前更直接、可落地的普通训练采集路径。
3. 当前实现已经能捕捉 DDP 初始化和训练过程中发生的 `AllGather`、`Broadcast`、`AllReduce`。
4. `python.comm_collective` 仍不能代表 DDP 内部 HCCL 通信，因为 DDP reducer 的 collective 发生在 C++/HCCL 层，不经过 Python `torch.distributed` 函数包装。
5. 新接口目前记录的是 host 侧 HCCL API 调用耗时，不等价于设备侧 kernel/network 完整耗时，也还没有 NCCL `proxy_ops` 那种等待分解信息。

## 当前限制

当前 `hccl.collectives` 的 `direct` 行已经可用，但还不是完整 HCCL profiler：

- `hccl.tasks` 在普通 DDP 测试中仍未出现，因为 MSProf additional info 未被 CANN 自动上报。
- `direct` 行目前无法提供远端 rank、链路类型、RDMA 类型、stream id、task id 等设备侧细节。
- `count` 字段在本次 DDP 场景中未稳定填出，后续需要继续核对 torch-npu 调用 HCCL C API 时的实际 ABI 与参数传递路径。
- 若要获得更接近 NCCL `proxy_ops/net_qp` 的细粒度等待/网络分解，仍需要进一步研究 CANN profiler 开关、HCCL 内部 task report 或设备侧 profiling 数据。

## 本地结果文件

最终测试日志已保存到：

- `reports/hccl_shim_20260708_103139/`

关键文件：

- `train.log`：HCCL DDP 训练输出。
- `tables.txt`：Probing 表清单，包含 `hccl.collectives`。
- `hccl_collectives_count.txt`：按 `row_source` 聚合的记录数。
- `hccl_collectives_by_op.txt`：按 HCCL op 聚合的记录数。
- `hccl_collectives_selected.txt`：HCCL collective 明细样例。

## 结论

本次开发已经打通 Probing 对普通 torch-npu/HCCL DDP collective 的第一版采集接口。相比此前只能确认 HCCL DDP 训练能跑通、但无法看到 collective 明细，现在 Probing 可以通过 `hccl.collectives` 捕捉 HCCL C API 层的 collective 调用。

后续如果要达到 NCCL profiler plugin 的精细程度，需要继续补齐设备侧 task、stream、链路和等待分解数据；但作为 HCCL collective 明细观测的第一步，当前 `LD_PRELOAD + HCCL C API wrapper + hccl.collectives direct rows` 路线已经验证可行。
