# Probing MetaX C550/NCCL 测试最终报告

## 一、实验目标

本次实验围绕 DeepLink-org/probing 工具在沐曦 MetaX C550 GPU 训练场景中的可用性展开，重点是评估它是否能够在真实或接近真实的 MetaX 训练负载中提供有效观测能力。

实验关注三个层面的能力：

1. Probing 本体能力：验证 Probing 的 Python/Rust 运行时、进程发现、SQL 查询、backtrace、memory、trace event、训练 phase hook 等基础能力是否能在 MetaX C550 环境中运行。
2. MetaX/CUDA 兼容训练能力：验证基于 CUDA/NCCL 风格的 PyTorch 训练脚本能否直接在 MetaX C550 上运行，包括单进程训练、梯度累积和 DDP 分布式训练。
3. 真实训练观测能力：在 MetaX C550 训练过程中观察 Probing 是否能捕捉 Python 训练阶段、调用栈、host memory、step 事件和分布式训练相关信息。

最终希望回答的问题是：

- Probing 源码版在 MetaX C550 服务器上能不能构建和运行。
- MetaX C550 是否能承载 CUDA/NCCL 风格的 PyTorch 训练脚本。
- Probing 对 MetaX 单进程训练和 DDP 训练的 Python 层观测是否有效。
- 在 MetaX/NCCL DDP 中，Probing 能观测到哪些信息，哪些信息目前还不能可靠观测。
- 当前结果对后续支持 MetaX 训练诊断、性能分析和 collective 分析有什么意义。

## 二、实验内容

### 1. Probing 基础能力验证

第一阶段针对 Probing 源码版进行验证，覆盖构建、运行、查询和训练进程观测能力。

实验内容包括：

- 构建并安装 Probing 源码版。
- 验证 Probing CLI 能正常启动并返回版本信息。
- 启动带 Probing 的 Python 训练进程，检查 Probing 是否随进程加载。
- 查询 Probing 暴露的数据表，确认 schema 和基础表可见。
- 查询 Python backtrace，确认能得到 Python 与 native 混合调用栈。
- 查询 memory 信息，确认能得到 host RSS、线程数等基础进程内存指标。
- 验证 manual span 和 event 是否能进入 `python.trace_event`。
- 验证训练 phase hook 是否能捕捉 forward、backward、optimizer、train.step 等阶段。
- 验证 DDP rank 进程是否仍可被 Probing 查询。

这一阶段的重点是确认 Probing 的核心观测链路在 MetaX C550 训练进程中是否可运行。

### 2. MetaX 训练测试脚本

第二阶段基于 probing-test 风格新增 MetaX 测试脚本。由于 MetaX PyTorch 通过 CUDA 兼容接口暴露设备，因此脚本保留 CUDA 风格设备选择和 NCCL 分布式后端。

测试脚本覆盖以下用例：

- 单进程 tiny 模型训练。
- 单进程 manual span 训练。
- 梯度累积训练。
- 两卡 NCCL DDP 分布式训练。
- DDP 专项长停留采集，用于观察 rank0 的 trace_event、backtrace、memory 和 collective 表。

测试过程中重点观察：

- 训练是否真实使用 MetaX GPU。
- 单进程训练是否能完成多个 step。
- 梯度累积训练是否能完成。
- DDP 是否能完成初始化、训练和退出。
- Probing 是否能查询到 tables、trace_event、backtrace、memory。
- forward、backward、optimizer、train.step、train.metrics 是否能进入观测数据。
- `python.comm_collective` 是否能记录 MetaX/NCCL collective 明细。
- `gpu.devices`、`gpu.utilization` 是否能反映 MetaX 设备级信息。

## 三、实验结果

### 1. Probing 基础能力结果

Probing 源码版在 MetaX C550 服务器上可以构建、安装并运行。

通过验证的能力包括：

- Probing CLI 可以正常启动，版本为源码版 `0.2.5`。
- `PROBING=1` 模式下，目标训练进程可以加载 Probing。
- `probing tables` 可以列出 cluster、cpu、gpu、probing、process、python、rdma 等 schema。
- `python.backtrace` 可以查询到 Python 与 native 混合调用栈。
- `probing backtrace` 能输出训练进程调用栈。
- `probing memory` 能输出 host RSS 和 thread_count。
- `python.trace_event` 可以记录 manual span、train.metrics event 和训练 phase。
- `attach_training_phases` 能捕捉 forward、backward、optimizer 等训练阶段。
- `probing.step` 可用于记录 step/micro-step 相关坐标。

这些结果说明，Probing 的核心运行机制可以在 MetaX C550 训练进程中工作。对于训练任务的 Python 层状态、调用栈、内存和训练阶段，Probing 能提供实际可用的诊断信息。

### 2. MetaX/CUDA 兼容训练结果

MetaX C550 可以通过 PyTorch CUDA 兼容接口运行本次测试中的训练脚本。

最终测试矩阵结果如下：

| 用例 | 结果 | 说明 |
| --- | --- | --- |
| TC01 MetaX tiny phase | PASS | 单进程 tiny 训练完成，Probing tables、trace_event、backtrace、memory 可查询 |
| TC02 MetaX manual span | PASS | 单进程 wide 模型训练完成，manual span 路径可执行 |
| TC03 MetaX grad accumulation | PASS | 梯度累积训练完成，step 相关逻辑可运行 |
| TC04 MetaX NCCL DDP | PASS | 两卡 NCCL DDP 训练完成 |

训练输出显示：

- 单进程 tiny 训练完成 5 个 step。
- wide/manual span 训练完成 5 个 step。
- 梯度累积训练完成 5 个 step。
- 两卡 DDP 训练完成 4 个 step。
- DDP 专项补充测试完成 8 个 step。
- 训练过程中 loss 正常输出，显存分配值稳定。
- DDP rank0 日志显示 backend 为 NCCL，训练结束标记正常出现。

这些结果说明，MetaX C550 当前训练栈能够承载 CUDA/NCCL 风格的 PyTorch 训练脚本。对于已有 CUDA/NCCL 测试体系，MetaX 环境下不需要重写为新的设备 API，即可完成单卡和两卡 DDP 验证。

### 3. Trace Event 与训练阶段结果

Probing 在 MetaX 训练进程中能够记录训练阶段事件。

在 DDP 专项采集中，rank0 的 `python.trace_event` 能看到：

- `model-init`
- `train-loop`
- `forward`
- `backward`
- `optimizer`
- `train.step`
- `train.metrics`

这些事件中包含 rank、world_size、local_step、global_step、micro_step、micro_batches 等信息。DDP 专项测试中 `world_size` 正确显示为 2，说明 Probing 能够在 MetaX DDP rank 进程中记录训练阶段和 step 坐标。

从 Probing 侧观察到的有效数据包括：

- Python trace event。
- Python backtrace。
- host memory。
- process/env 相关表。
- manual span。
- forward 事件。
- backward 事件。
- optimizer 事件。
- train.step 事件。
- train.metrics 事件。

这些数据表明，Probing 对 MetaX PyTorch 训练进程的 Python 层观测是有效的。它能够帮助定位训练进程当前处于哪个阶段、调用栈走到哪里、训练 step 是否推进、host memory 是否增长，以及自定义 span/event 是否按预期记录。

### 4. DDP/NCCL 结果

MetaX 两卡 NCCL DDP 训练通过，说明当前 MetaX PyTorch 分布式后端可以完成基本 DDP 训练。

在 DDP 专项观察中，Probing 能够看到：

- rank0 训练进程可以被查询。
- rank0 的 `python.trace_event` 中存在 forward、backward、optimizer、train.step、train.metrics。
- rank0 的 memory 信息可查询。
- rank0 的 backtrace 信息可查询。
- trace_event 中包含 `rank=0`、`world_size=2` 等分布式上下文信息。

这说明 Probing 对 MetaX DDP 训练的 Python 执行阶段仍然有效，不会因为多进程分布式训练而失去观测能力。

但 collective 相关观测仍有明显限制：

- `python.comm_collective` 表存在。
- 在 MetaX/NCCL DDP 训练中，该表没有记录到 collective 数据行。

因此，本次实验可以确认**“MetaX NCCL DDP 训练能跑通”和“Python 训练阶段能被 Probing 观测”，但不能确认“每次 NCCL collective 都能被 Probing 记录为 collective 事件”**。

### 5. GPU 设备级观测结果

源码版 Probing 中 `gpu.devices` 表存在，但 MetaX 设备查询结果为空；`gpu.utilization` 表不可用。

这说明 Probing 当前的 GPU schema 尚未真正适配 MetaX。它能注册 GPU 相关表，但没有把 MetaX/MACA 设备枚举、显存利用率、设备利用率等信息写入这些表。

因此，如果目标是做 MetaX 设备级性能分析，仅依赖当前 Probing 的 `gpu.*` 表还不够。后续需要新增或扩展 MetaX 设备采集逻辑，例如对接 `mx-smi`、MACA runtime 或其他稳定的设备指标接口。

## 四、结果说明

### 1. MetaX C550 的训练兼容性验证成功

本次实验最明确的结论是：MetaX C550 可以通过 CUDA 兼容接口运行 PyTorch 训练，并且可以完成两卡 NCCL DDP。

这说明已有 CUDA/NCCL 风格的训练测试体系可以较平滑地迁移到 MetaX C550 环境。对于本次测试脚本而言，单进程训练、manual span、梯度累积和 DDP 均能完成。

### 2. Probing 可以作为 MetaX 训练的 Python 层诊断工具

Probing 在 MetaX C550 训练场景中可以提供有效的 Python 层观测能力。

它能观察到：

- 训练代码执行阶段。
- 自定义 span。
- forward/backward/optimizer 等训练事件。
- train.step 和 train.metrics。
- Python/native 混合调用栈。
- host memory。
- 进程环境和基础元数据。
- DDP rank/world_size/step 相关属性。

这意味着，在 MetaX 训练任务出现卡住、step 不推进、某阶段耗时异常、host memory 增长、rank 行为不一致等问题时，Probing 可以作为诊断工具介入。即使底层设备是 MetaX GPU，它仍能从 Python 运行时和进程层面提供有价值的信息。

### 3. Probing 对 MetaX DDP 的训练阶段观测有效

MetaX NCCL DDP 测试通过，并且 Probing 能看到 DDP 训练中的 Python trace event。这说明多进程分布式训练不会破坏 Probing 对 Python 层训练过程的观测。

对于实际训练诊断来说，这已经有实际价值。例如可以用它判断：

- 每个 rank 是否进入训练循环。
- forward/backward 是否正常出现。
- optimizer 是否执行。
- step 是否推进。
- 某个 rank 是否停在特定 Python 调用栈。

这些信息对排查 MetaX DDP 训练卡住问题很有帮助，尤其是在需要区分“Python 层没有走到 collective”还是“底层 collective 阻塞”时。

### 4. MetaX/NCCL collective 级别观测仍未完全打通

当前实验中，`python.comm_collective` 表虽然存在，但没有记录到 MetaX/NCCL DDP 的 collective 行。

这说明当前版本的 Probing 还不能直接宣称已经支持完整 MetaX/NCCL collective 级别观测。原因可能包括：

- MetaX 的 NCCL 兼容实现没有走到当前 Python hook 覆盖的路径。
- MetaX/MACA 通信库与 NVIDIA NCCL 的调用链存在差异，需要单独适配。
- collective 事件转换链路尚未覆盖该后端。
- 需要额外的 MetaX/MACA 通信 profiling shim 或后端采集支持。

因此，本次实验对 collective 的结论应保持谨慎：MetaX DDP 能跑通，但 collective 明细观测还需要继续开发或验证。

### 5. MetaX 设备级指标仍需专项适配

当前 Probing 对 MetaX 设备级指标支持不足。`gpu.devices` 表存在但没有设备数据，`gpu.utilization` 表不可用。

这说明如果目标是进行 MetaX 设备级性能分析，还需要开发 MetaX/MACA 专项采集能力，将设备列表、显存、利用率、进程占用、健康状态等信息接入 Probing schema。

## 五、总体结论

本次实验总体成功完成了 Probing 在 MetaX C550/NCCL 场景下的可用性验证。

可以确认的结论是：

1. Probing 源码版可以在 MetaX C550 服务器上构建和运行。
2. MetaX C550 可以通过 CUDA 兼容接口运行 PyTorch 训练。
3. MetaX 的 NCCL 兼容分布式后端可用，两卡 DDP 训练通过。
4. Probing 可以随 MetaX 训练进程启动。
5. Probing 可以采集 Python trace_event、backtrace、host memory、manual span 和训练阶段事件。
6. 单进程训练、manual span 训练、梯度累积训练和 NCCL DDP 训练均通过。
7. DDP rank0 的 trace_event 能看到 forward、backward、optimizer、train.step 和 train.metrics。
8. `python.comm_collective` 表存在，但没有 collective 数据行。
9. `gpu.devices` 表存在但 MetaX 设备信息为空，`gpu.utilization` 表不可用。

用一句话概括：Probing 当前已经可以用于 MetaX C550 PyTorch 训练的 Python 层诊断和训练阶段观测，但还不能完整替代面向 MetaX/NCCL 的底层 collective profiler 或 MetaX 设备级性能采集工具。

## 六、后续建议

后续如果要把 Probing 更完整地用于 MetaX 训练诊断，建议优先推进以下工作：

1. 完善 MetaX/NCCL collective hook。

   需要确认 MetaX/NCCL collective 的实际调用路径，并将其映射到 Probing 的 collective 数据模型中。目标是让 DDP、all-reduce、broadcast、all-gather、reduce-scatter 等操作能够稳定出现在 collective 表中。

2. 增加 MetaX/MACA 设备级 schema。

   当前 `gpu.*` 表对 MetaX 支持不足。建议新增或扩展 MetaX 相关表，用于记录设备列表、显存、利用率、进程占用、健康状态等信息。

3. 强化多 rank 报告聚合。

   DDP 场景下每个 rank 都可能有独立 trace、backtrace、memory 和 collective 数据。建议生成按 rank 分组的报告，并提供跨 rank 的事件对齐视图。

4. 将 MetaX/NCCL 测试矩阵纳入回归测试。

   当前四类用例已经覆盖单进程、manual span、梯度累积和 NCCL DDP。后续可以作为 MetaX 支持的基础回归集，持续验证 Probing 在 PyTorch MetaX 栈升级、Probing 自身改动后的兼容性。

5. 区分“训练成功”和“观测成功”。

   本次实验说明 NCCL DDP 训练成功不等于 collective 观测成功。后续报告中建议继续保留这种区分，避免把训练用例 PASS 误读为底层通信采集能力已经完整支持。

## 七、最终判断

本次测试达到预期目标，并完成了 MetaX C550 上的真实 PyTorch/NCCL 训练验证。

当前最有价值的实验结果是：

- Probing 能在 MetaX 训练进程中工作。
- MetaX/NCCL 测试脚本能真实跑通。
- Python 层训练事件可以被有效采集。
- DDP 训练可以完成。
- collective 级别观测和 MetaX 设备级指标仍是后续主要缺口。

因此，Probing 当前适合用于 MetaX 训练的 Python 层行为诊断、训练阶段追踪和基础进程观测；如果要进一步用于 MetaX/NCCL 通信性能分析和设备性能分析，还需要继续补齐 collective 采集和 MetaX 设备指标采集能力。
