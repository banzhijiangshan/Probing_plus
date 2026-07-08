# Probing Ascend/HCCL 测试最终报告

## 一、实验目标

本次实验围绕 DeepLink-org/probing 工具在 Ascend NPU 训练场景中的可用性展开，重点是评估它是否能够在真实或接近真实的 Ascend 训练负载中提供有效观测能力。

实验关注三个层面的能力：

1. Probing 本体能力：验证 Probing 的 Python/Rust 运行时、进程发现、SQL 查询、backtrace、memory、trace event、site hook、attach 注入等基础能力是否能在 Ascend/aarch64 环境中运行。
2. Ascend/HCCL 适配能力：将原本面向 CUDA/NCCL 的测试脚本改造成 Ascend/HCCL 版本，验证训练脚本、设备选择、分布式后端选择、报告生成流程是否能适配 NPU。
3. 真实训练观测能力：在具备 torch-npu 的服务器上运行单进程训练、manual span、梯度累积、HCCL DDP 等用例，观察 Probing 是否能捕捉 Python 训练阶段、调用栈、内存和分布式训练相关信息。

最终希望回答的问题是：

- Probing 在 Ascend 机器上能不能构建和运行。
- Probing 对普通 Python 进程和训练进程的观测是否有效。
- 由 CUDA/NCCL 迁移到 Ascend/HCCL 后，测试脚本能否启动真实 NPU 训练。
- 在 HCCL DDP 训练中，Probing 能观测到哪些信息，哪些信息目前还不能可靠观测。
- 当前结果对后续支持 Ascend 训练诊断、性能分析、collective 分析有什么意义。

## 二、实验内容

### 1. Probing 基础能力验证

第一阶段针对 Probing 仓库本身进行验证，覆盖构建、运行、查询和注入能力。

实验内容包括：

- 构建 Probing Python 扩展和核心 Rust 组件。
- 验证 Probing CLI 能正常启动并返回版本信息。
- 验证 HCCL profiling shim 和 NCCL profiler 相关库能完成构建。
- 启动带 Probing 的 Python 进程，检查是否能够被 Probing 发现。
- 查询 Probing 暴露的数据表，确认 schema 和基础表可见。
- 查询 Python backtrace，确认能得到 Python 与 Rust/C/C++ 混合调用栈。
- 查询 memory 信息，确认能得到 host RSS、线程数等基础进程内存指标。
- 验证 `PROBING=1` 进程内观测模式。
- 验证 `PROBING=2` site hook 方式对父进程和子进程的注入效果。
- 验证 Linux attach 注入普通 Python 进程后的 SQL 查询能力。
- 验证 HCCL shim 的单元测试。

这一阶段的重点是确认 Probing 的核心观测链路在 Ascend 服务器上是否可运行，而不是验证具体训练框架。

### 2. CUDA/NCCL 脚本的 Ascend/HCCL 适配

第二阶段基于 Kingsley-Yoimiya/probing-test 风格的测试脚本，新增 Ascend/HCCL 版本，而不是直接覆盖原有 CUDA/NCCL 脚本。

适配内容包括：

- 新增设备选择逻辑，优先检测 torch-npu 和 `torch.npu`。
- 在可用 NPU 环境下使用 `npu:{LOCAL_RANK}` 作为训练设备。
- 将分布式后端从固定 NCCL 改为动态选择，在 Ascend 环境下使用 HCCL。
- 保留 CUDA/NCCL 或 CPU/Gloo 的回退路径，方便脚本在不同环境中做预检。
- 新增 Ascend 版 mini DDP 训练脚本。
- 新增 Ascend 版 Megatron-style 小模型训练脚本。
- 保留 manual span、training phase、trace event、memory summary、step metric 等 Probing 采集点。
- 新增 Ascend 测试矩阵入口脚本。
- 新增自动生成 Markdown 报告的脚本。

这一阶段的重点是验证“测试体系”能否从 CUDA/NCCL 迁移到 Ascend/HCCL。适配后的脚本具备四类用例：

- 单进程 tiny phase 训练。
- 单进程 manual span 训练。
- 梯度累积训练。
- HCCL DDP 分布式训练。

### 3. 无 torch-npu 环境下的阻断验证

中间阶段曾在一台能够看到 Ascend NPU 但缺少 torch/torch-npu 的服务器上执行适配后的测试矩阵。

结果显示：

- Ascend NPU 可以被系统工具识别。
- Probing 本体可以构建和运行。
- Ascend/HCCL 版本测试脚本可以完成语法检查和环境预检。
- 但由于缺少 PyTorch 和 torch-npu，真实 NPU 训练无法启动。
- HCCL DDP 用例也无法初始化，因为没有 torch-npu 提供 HCCL backend。

这个结果说明，脚本适配本身不是主要阻断点；真正阻断真实训练测试的是 Ascend PyTorch 运行时缺失。该阶段因此没有继续强行推进训练结果，而是将结论收敛为“工具链和脚本已准备好，训练运行时缺失导致无法验证真实 HCCL collective”。

### 4. 真实 torch-npu 训练测试

最后阶段切换到具备 torch-npu 能力的服务器后，重新执行 Ascend/HCCL 测试矩阵。

实际运行的测试覆盖：

- TC01：Ascend tiny phase 单进程训练。
- TC02：Ascend manual span 单进程训练。
- TC03：Ascend 梯度累积训练。
- TC04：Ascend HCCL DDP 分布式训练。

测试过程中重点观察：

- 训练是否真实使用 NPU。
- torch-npu 是否可用。
- HCCL DDP 是否能完成初始化和训练。
- Probing 是否能查询到 Python trace event。
- Probing 是否能查询到 Python backtrace。
- Probing 是否能查询到 host memory。
- Probing 是否能列出相关 schema 和数据表。
- manual span、forward、backward、optimizer、train.step、train.metrics 等训练阶段是否能进入观测数据。
- 分布式 collective 相关表是否有数据。

## 三、实验结果

### 1. Probing 基础能力结果

Probing 的核心能力在 Ascend 服务器上基本可运行。

通过验证的能力包括：

- Probing 可以完成核心构建。
- CLI 可以正常启动并返回版本信息。
- HCCL shim 可以构建。
- NCCL profiler 库可以构建。
- `PROBING=1` 模式下，目标 Python 进程可以被发现。
- `probing tables` 可以列出 cluster、cpu、gpu、probing、process、python、rdma 等 schema。
- `python.backtrace` 可以查询到 Python 与 native 混合调用栈。
- `probing backtrace` 能输出训练或 Python 进程的调用栈信息。
- `probing memory` 能输出 host memory 信息，例如 RSS 和线程数。
- SQL 查询能力可用，可以直接查询 Probing 暴露的数据表。
- site hook 方式可在父子进程中生效。
- attach 注入普通 Python 进程后，仍可通过 SQL 查询到 backtrace。
- HCCL shim 单测在串行模式下全部通过。

这些结果说明，Probing 的核心运行机制并不依赖 CUDA 才能工作。在 Ascend/aarch64 机器上，只要构建依赖和 Python 扩展安装正确，Probing 仍然可以作为 Python 进程观测工具使用。

### 2. Ascend/HCCL 脚本适配结果

CUDA/NCCL 测试脚本已经成功改造成 Ascend/HCCL 版本。

适配后的脚本能够做到：

- 自动识别 NPU 设备。
- 在 Ascend 环境下选择 HCCL 分布式后端。
- 在单进程训练中使用 NPU。
- 在 DDP 训练中使用 torchrun 启动多进程。
- 保留 Probing 的训练阶段标注。
- 保留 manual span。
- 保留 forward/backward/optimizer/train.step 等事件记录。
- 生成自动化 Markdown 测试报告。

在缺少 torch-npu 的服务器上，测试矩阵按预期跳过真实训练；在具备 torch-npu 的服务器上，测试矩阵可以真实执行并通过。

这说明适配脚本本身具备跨环境判断能力：当训练运行时缺失时，不会产生误导性的“假通过”；当 torch-npu 可用时，可以启动真实 Ascend 训练。

### 3. 真实训练矩阵结果

最终真实训练矩阵结果如下：

| 用例 | 结果 | 说明 |
| --- | --- | --- |
| TC01 Ascend tiny phase | PASS | 单进程 NPU tiny 训练可以启动，Probing tables/backtrace/memory/trace_event 可查询 |
| TC02 Ascend manual span | PASS | manual span、forward、backward、optimizer、train.step、train.metrics 可见 |
| TC03 Ascend grad accumulation | PASS | 梯度累积训练可运行，多 micro-step 的训练事件可见 |
| TC04 Ascend HCCL DDP | PASS | torch-npu + HCCL DDP 可以完成两进程分布式训练 |

测试输出显示训练进程使用 NPU，并且 torch-npu 可用。HCCL DDP 用例能够完成，说明分布式进程组初始化、rank 间通信和训练流程在测试规模下是通的。

从 Probing 侧观察到的有效数据包括：

- Python trace event。
- Python backtrace。
- host memory。
- process/env 相关表。
- training phase。
- manual span。
- forward 事件。
- backward 事件。
- optimizer 事件。
- train.step 事件。
- train.metrics 事件。

这些数据表明，Probing 对 Ascend torch-npu 训练进程的 Python 层观测是有效的。它能够帮助定位训练进程当前在执行什么阶段、调用栈走到哪里、训练 step 是否推进、host 内存是否增长，以及自定义 span 是否按预期记录。

### 4. DDP/HCCL 结果

HCCL DDP 训练用例通过，说明 Ascend 版 DDP 脚本能够使用 HCCL backend 完成基本分布式训练。

在 DDP 专项观察中，Probing 能够看到：

- DDP epoch 相关事件。
- forward 事件。
- backward 事件。
- optimizer 事件。
- train.step 事件。

这说明 Probing 对 DDP 训练的 Python 执行阶段仍然有效，不会因为多进程训练而完全失去观测能力。

早期 DDP 矩阵中，collective 相关观测仍有明显限制：

- `python.comm_collective` 表存在。
- 但在 torch-npu/HCCL DDP 训练中，该表没有记录到 collective 行。

**这说明 Probing 原有偏 Python hook 的 collective 事件转换链路没有完整覆盖 torch-npu/HCCL 的实际调用路径**。后续补充实验中，通过 HCCL profiling shim 和新增的 `hccl.collectives` 表，已经可以观察到 HCCL 操作记录，包括 AllReduce、Broadcast 和 AllGather。也就是说，HCCL collective 观测已经从“训练可跑但通信不可见”推进到“底层 HCCL 操作可见”，但还需要继续扩展字段、rank 关联和耗时解释能力。

因此，本次实验可以确认“HCCL DDP 训练能跑通”“Python 训练阶段能被 Probing 观测”，以及“新增 HCCL 表能捕捉到一部分真实 HCCL collective 操作”。仍需谨慎的是，当前结果还不能说明每一次 collective 的完整上下文、耗时、rank 对齐关系都已经具备生产级诊断能力。

### 5. HCCL shim 单测结果

HCCL shim 单测在串行模式下全部通过。

这个结果说明 HCCL profiling shim 的基础读写逻辑和测试覆盖的内部行为是可用的。但此前并行执行时曾出现部分 writer 测试失败，串行后全部通过，说明测试中可能存在共享数据目录或全局状态隔离问题。

这类问题更偏向测试隔离或全局状态管理，不直接否定 HCCL shim 的基础功能。但如果后续要把 HCCL shim 用于真实训练中的稳定采集，需要继续验证：

- 多进程并发写入是否隔离充分。
- 每个 rank 的输出目录是否独立。
- writer 生命周期是否和训练进程生命周期匹配。
- profiling 数据是否能在训练结束后稳定 flush。

## 四、结果说明

### 1. Probing 可以作为 Ascend 训练的 Python 进程观测工具

本次实验最明确的结论是：Probing 在 Ascend NPU 训练场景中可以提供有效的 Python 层观测能力。

它能观察到：

- 训练代码执行阶段。
- 自定义 span。
- forward/backward/optimizer 等训练事件。
- Python 调用栈。
- 进程内存。
- 进程环境和基础元数据。

这意味着，在 Ascend 训练任务出现卡住、step 不推进、某阶段耗时异常、内存增长、进程状态异常等问题时，Probing 可以作为诊断工具介入。即使底层设备是 Ascend NPU，而不是 CUDA GPU，它仍能从 Python 运行时和进程层面提供有价值的信息。

### 2. CUDA/NCCL 测试体系可以迁移到 Ascend/HCCL

本次新增的 Ascend/HCCL 脚本证明，原本面向 CUDA/NCCL 的测试思路可以迁移到 Ascend。

迁移的关键点包括：

- 设备抽象不能硬编码 CUDA。
- 分布式后端不能硬编码 NCCL。
- 内存查询和设备摘要需要兼容 torch-npu。
- DDP 初始化需要正确选择 HCCL。
- 测试脚本需要区分“环境不满足”和“用例失败”。

适配后，测试矩阵既能在缺运行时的环境中给出明确 SKIP，也能在具备 torch-npu 的环境中跑出真实 PASS。这说明这套测试脚本可以继续作为 Ascend/HCCL 支持的回归测试基础。

### 3. Probing 对 HCCL DDP 的训练阶段观测有效

HCCL DDP 测试通过，并且 Probing 能看到 DDP 训练中的 Python trace event。这说明多进程分布式训练不会破坏 Probing 对 Python 层训练过程的观测。

对于实际训练诊断来说，这已经有实际价值。例如可以用它判断：

- 每个 rank 是否进入训练循环。
- forward/backward 是否正常出现。
- optimizer 是否执行。
- step 是否推进。
- 某个 rank 是否停在特定 Python 调用栈。

这些信息对排查 HCCL DDP 训练卡住问题很有帮助，尤其是在需要区分“Python 层没有走到 collective”还是“底层 collective 阻塞”时。

### 4. HCCL collective 级别观测已初步打通，但仍需完善

早期实验中，`python.comm_collective` 表虽然存在，但没有记录到 torch-npu/HCCL DDP 的 collective 行。这说明旧的 Python 侧 collective hook 没有覆盖 torch-npu/HCCL 的真实路径。

补充开发和 16 卡实验后，新增的 `hccl.collectives` 表已经能够捕捉 HCCL 操作记录。当前观察到的 collective 类型包括：

- `HcclAllReduce`：80 条。
- `HcclBroadcast`：4 条。
- `HcclAllGather`：1 条。

这说明 HCCL profiling shim 的真实训练链路已经可以产出有效数据。它和早期 `python.comm_collective` 为空的结果并不矛盾：前者是底层 HCCL 操作采集，后者是 Python 侧 collective 事件表。当前更准确的结论是：Probing 对 HCCL collective 的底层操作记录已经初步可用，但如果要做完整通信性能诊断，还需要继续补齐每条 collective 的耗时、rank 关联、step 对齐、张量规模、通信域等字段，并把这些信息和 Python 训练阶段联动起来。

### 5. Ascend 设备级 GPU 表支持不足

实验中曾出现 `gpu.utilization` 表不可用或 `gpu.devices` 对 Ascend 设备识别不足的情况。

这说明 Probing 当前的 `gpu` schema 更偏向 CUDA/NVIDIA 生态，对 Ascend NPU 的设备发现、利用率、显存利用率等指标还没有完整适配。

因此，如果目标是做 Ascend 设备级性能分析，仅依赖当前 Probing 的 `gpu.*` 表还不够。后续需要新增或扩展 NPU 设备采集逻辑，例如对接 Ascend SMI、CANN runtime 或其他可稳定获取 NPU 利用率和显存指标的接口。

## 五、总体结论

本次实验总体成功完成了 Probing 在 Ascend/HCCL 场景下的可用性验证。

可以确认的结论是：

1. Probing 核心工具链可以在 Ascend/aarch64 服务器上构建和运行。
2. Probing 的 Python 运行时观测能力在 Ascend 训练进程中有效。
3. Probing 可以采集 Python trace event、backtrace、host memory、manual span 和训练阶段事件。
4. CUDA/NCCL 风格的测试脚本已经可以适配为 Ascend/HCCL 版本。
5. 在具备 torch-npu 的服务器上，单进程 NPU 训练、manual span 训练、梯度累积训练和 HCCL DDP 训练均通过。
6. HCCL DDP 训练本身能够跑通，Probing 也能观察到 DDP 训练中的 Python 层阶段。
7. HCCL collective 底层操作采集已经初步打通，`hccl.collectives` 能观察到 AllReduce、Broadcast、AllGather 等操作；但完整的耗时、rank 对齐和 step 关联仍需继续完善。
8. Ascend NPU 的设备级利用率和显存利用率表支持仍不完整。

用一句话概括：Probing 当前已经可以用于 Ascend torch-npu 训练的 Python 层诊断和训练阶段观测，但还不能完整替代面向 Ascend/HCCL 的底层 collective profiler 或 NPU 设备级性能采集工具。

## 六、后续建议

后续如果要把 Probing 更完整地用于 Ascend 训练诊断，建议优先推进以下工作：

1. 完善 HCCL collective 诊断字段和解释逻辑。

   当前已经能在 `hccl.collectives` 中看到 HCCL 操作记录，下一步应重点补齐耗时、rank、step、通信域、张量大小等字段，并将它们映射到 Probing 的 collective 数据模型中。目标是让 DDP、all-reduce、broadcast、all-gather、reduce-scatter 等操作不仅“可见”，而且能够用于解释慢 rank、通信瓶颈和跨 rank 不一致。

2. 打通 HCCL profiling shim 的真实训练链路。

   HCCL shim 单测通过并不等于真实训练中一定被加载和触发。后续需要在真实 DDP 训练中验证 shim 的加载、事件写入、rank 隔离、flush 和报告生成。

3. 增加 Ascend NPU 设备级 schema。

   当前 `gpu.*` 表对 Ascend 支持不足。建议新增或扩展 NPU 相关表，用于记录设备列表、显存、利用率、进程占用、健康状态等信息。

4. 强化多 rank 报告聚合。

   DDP 场景下每个 rank 都可能有独立 trace、backtrace、memory 和 collective 数据。建议生成按 rank 分组的报告，并提供跨 rank 的事件对齐视图。

5. 将 Ascend/HCCL 测试矩阵纳入回归测试。

   当前四类用例已经覆盖单进程、manual span、梯度累积和 HCCL DDP。后续可以作为 Ascend 支持的基础回归集，持续验证 Probing 在 torch-npu 升级、CANN 升级、Probing 自身改动后的兼容性。

6. 区分“训练成功”和“观测成功”。

   本次实验说明 HCCL DDP 训练成功不等于 collective 观测成功。后续报告中建议继续保留这种区分，避免把训练用例 PASS 误读为底层通信采集能力已经完整支持。

## 七、阶段性判断

本次测试达到预期目标，并且相比初始只验证工具构建的阶段，已经推进到了真实 torch-npu/HCCL 训练验证。

当前最有价值的实验结果是：

- Probing 能在 Ascend 训练进程中工作。
- Ascend/HCCL 测试脚本能真实跑通。
- Python 层训练事件可以被有效采集。
- HCCL DDP 可以完成训练。
- collective 级别观测已经初步可见，NPU 设备级指标和更细粒度的通信解释仍是后续主要缺口。

因此，Probing 当前适合用于 Ascend 训练的 Python 层行为诊断、训练阶段追踪、基础进程观测，以及初步的 HCCL collective 操作观察；如果要进一步用于 HCCL 通信性能分析和 NPU 设备性能分析，还需要继续补齐 collective 耗时解释、rank 对齐和 Ascend 设备指标采集能力。

## 八、16 卡可视化补充实验

为了让 Ascend 服务器上的结果更直观，本次又补充了一组 16 卡 DDP 对比实验。实验使用同一个小型 DDP 训练负载，分别在三种模式下运行：

- 正常训练：不开 Probing，也不开 PyTorch profiler。
- Probing 训练：开启 Probing，并加载 HCCL profiling shim。
- PyTorch profiler 训练：开启 PyTorch profiler。

三组实验使用相同模型、相同 step 数和相同随机种子。每个 rank 都记录每个 step 的 loss 和 step time，并在本地生成图表。

### 1. 16 卡每步耗时热力图

热力图文件：

- `reports/ascend16_compare_20260708_153050/figures/step_time_heatmaps.png`

这张图把 16 个 rank 按纵轴排列，把训练 step 按横轴排列，颜色表示每个 rank 在每个 step 上的耗时。

从图中可以看到：

- 三种模式下 16 个 rank 都有完整数据，说明 16 卡 DDP 训练实际跑通。
- baseline 和 PyTorch profiler 模式主要在第 0 个 step 出现明显冷启动耗时，后续 step 较稳定。
- Probing 模式在多数 step 上整体更亮，说明开启 Probing 后每步有更稳定的额外观测开销。
- Probing 模式的颜色在 16 个 rank 之间比较一致，没有出现单个 rank 长期明显更慢的情况。

这个结果说明，当前实验中没有观察到持久 straggler rank。Probing 带来的主要影响表现为整体 step time 上移，而不是只拖慢某一张 NPU。

### 2. loss 和训练耗时对比

对比图文件：

- `reports/ascend16_compare_20260708_153050/figures/loss_and_overhead.png`

统计结果如下，耗时统计去掉前 3 个 warmup step 后计算：

| 模式 | 平均 step time | 中位数 step time | P95 step time | 平均 loss | 最终 loss | 相对 baseline 开销 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 4.28 ms | 3.68 ms | 8.85 ms | 1.7402 | 0.0081 | 0.0% |
| probing | 8.08 ms | 7.92 ms | 9.24 ms | 1.7402 | 0.0081 | +88.7% |
| torch_profiler | 4.07 ms | 4.04 ms | 4.43 ms | 1.7402 | 0.0081 | -4.9% |

loss 曲线在三种模式下完全重合，最终 loss 都约为 0.0081。这说明在这个小型 16 卡 DDP 负载中，Probing 和 PyTorch profiler 都没有改变训练的数值结果，模型收敛轨迹保持一致。

耗时方面，Probing 模式的平均 step time 从 baseline 的 4.28 ms 上升到 8.08 ms，约增加 88.7%。这并不表示 Probing 在所有真实训练中都会带来接近翻倍开销，因为本实验的模型和 step 很小，单步计算时间只有几毫秒，任何固定观测成本都会显得很突出。更合理的解释是：在非常轻量的 microbenchmark 中，Probing 的观测成本已经可以被清晰测出来；在更大模型或更长 step 中，这部分固定开销占比通常会下降。

PyTorch profiler 模式本次统计为 4.07 ms，略低于 baseline。这个差异很小，更可能来自短程 microbenchmark 的波动、warmup 切分和调度差异，不应解读为 profiler 能提升训练速度。它的主要意义是：在本次短测试里，PyTorch profiler 没有带来明显的训练时间膨胀。

### 3. 16 个 rank 的平均耗时分布

rank 分布图文件：

- `reports/ascend16_compare_20260708_153050/figures/rank_step_time_distribution.png`

这张图展示了 warmup 后每个 rank 的平均 step time。

从图中可以看到：

- baseline 模式下，各 rank 基本都在 4.3 ms 左右。
- Probing 模式下，各 rank 基本都在 8.0 ms 左右。
- PyTorch profiler 模式下，各 rank 基本都在 4.0 ms 左右。
- 同一模式内 rank 间差异很小。

这个结果进一步说明，本次 16 卡训练没有明显的 rank 间不均衡。Probing 的额外开销比较均匀地作用在所有 rank 上，因此它不会在这个测试里制造出假性的单 rank 慢卡现象。

### 4. Probing 有效数据示例

有效数据示例图文件：

- `reports/ascend16_compare_20260708_153050/figures/probing_effective_data_examples.png`

本次补充实验从 Probing 侧观察到的有效数据主要包括三类。

第一类是 Probing table/schema。`probing tables` 能看到 `python`、`process`、`probing`、`cpu`、`gpu`、`cluster`、`hccl`、`rdma` 等 schema。其中 `python` schema 下的表最多，说明 Python 运行时、trace、backtrace、变量、torch trace 等观测入口已经注册成功。`process` schema 也可见，说明进程和环境相关信息具备查询入口。

第二类是 Python trace event。实验中采集到的 trace event 包括：

| 事件 | 类型 | 行数 |
| --- | --- | ---: |
| span_end | span_end | 80 |
| forward | span_start | 20 |
| backward | span_start | 20 |
| optimizer | span_start | 20 |
| train.step | span_start | 20 |

这些事件对应训练循环中的关键阶段。它们说明 Probing 能够把训练 step、forward、backward、optimizer 等 Python 层阶段记录下来。对诊断训练卡住、step 不推进、某阶段过慢等问题，这类数据是最直接的入口。

第三类是 HCCL collective。通过新增的 HCCL 采集链路，本次 16 卡实验中观察到：

| HCCL 操作 | 行数 |
| --- | ---: |
| HcclAllReduce | 80 |
| HcclBroadcast | 4 |
| HcclAllGather | 1 |

这说明 Probing 已经能够在 Ascend/HCCL 训练中捕捉到底层 collective 操作。AllReduce 数量最多，符合 DDP 梯度同步的典型特征；Broadcast 和 AllGather 数量较少，通常与初始化、参数同步或 DDP 内部元数据同步相关。

这里需要区分两件事：`python.comm_collective` 在早期 DDP 测试中没有记录到 collective 行，说明原有 Python 侧 hook 没有覆盖 torch-npu/HCCL 的调用路径；但新的 `hccl.collectives` 表已经从 HCCL shim 侧捕捉到了真实 HCCL 操作。因此，当前 Probing 对 HCCL 的观测能力已经有了实质进展，但还需要继续补齐每条 collective 的耗时、step 归属、rank 对齐和张量规模等信息，才能支撑完整通信瓶颈分析。

### 5. 补充实验结论

16 卡可视化实验补充了四个重要结论。

第一，16 卡 HCCL DDP 训练可以稳定跑通。所有 rank 都产生了完整 step 数据，loss 曲线正常下降并收敛，说明训练链路本身有效。

第二，Probing 不影响训练数值结果。baseline、Probing、PyTorch profiler 三种模式的 loss 曲线重合，最终 loss 一致，说明 Probing 的观测逻辑没有改变本实验中的训练语义。

第三，Probing 的观测开销在轻量模型中可明显测出。由于本实验单步计算很短，Probing 模式平均 step time 相比 baseline 增加约 88.7%。这个结果说明，如果目标是极小模型或毫秒级 step 的低开销在线观测，需要进一步优化采样频率、记录粒度和 flush 策略；如果目标是更大模型的故障诊断和阶段定位，这个开销占比可能会更低。

第四，HCCL collective 已经可以被初步捕捉。`hccl.collectives` 中出现 AllReduce、Broadcast 和 AllGather，说明 HCCL 适配不再停留在“只能看到 Python 训练阶段”的层面，已经能够看到一部分底层通信操作。后续最值得继续推进的是把这些操作和 step、rank、耗时、张量规模连接起来，让它从“可见”变成“可解释”。

## 九、最终判断

综合基础能力验证、Ascend/HCCL 脚本适配、真实 torch-npu 训练矩阵和 16 卡补充实验，本次测试达到预期目标。

当前可以明确确认：

1. Probing 可以在 Ascend 服务器上用于 torch-npu 训练进程观测。
2. 单进程训练、manual span、梯度累积训练和 HCCL DDP 训练均已验证通过。
3. 16 卡 DDP 训练可以稳定运行，所有 rank 都能产出完整 step 数据。
4. Probing 能记录 Python trace event、训练阶段、backtrace、process/env 相关表和 HCCL collective 操作。
5. Probing 不改变本实验中的训练数值结果，三种模式 loss 曲线重合，最终 loss 一致。
6. Probing 在毫秒级轻量训练 step 中会带来可见开销，本次 16 卡实验中平均 step time 相比 baseline 增加约 88.7%。
7. HCCL collective 已经能通过 `hccl.collectives` 初步捕捉，但完整通信性能诊断还需要补齐耗时、rank、step、张量规模等上下文。

因此，Probing 当前已经适合用于 Ascend 训练的 Python 层诊断、训练阶段追踪、基础进程观测和初步 HCCL collective 可见性验证。若目标是进一步定位 HCCL 通信瓶颈或 NPU 设备级性能问题，还需要继续增强 HCCL collective 明细解释和 Ascend 设备指标采集能力。

## 十、Probing 内置可视化复验

在离线图表实验之后，又使用 Probing 自带的可视化能力重新运行了一组 Ascend 16 卡 HCCL DDP 训练。复验结果保存在：

- `reports/ascend16_builtin_viz_20260708_161834/`
- `reports/ASCEND_PROBING_BUILTIN_VISUALIZATION_REPORT_zh.md`

本次复验不以外部 matplotlib 图为主要依据，而是导出 Probing 自带 Web/API 和 CLI 可视化产物，包括 Training step matrix、Chrome trace、cluster nodes、CPU pprof flamegraph、Torch module flamegraph API 和 HCCL collective 查询结果。

复验结果如下：

| 项目 | 结果 |
| --- | --- |
| 16 卡训练 | 成功，16 个 rank、20 个 step、共 320 条 rank-step 训练记录 |
| Training step matrix | 成功，cluster matrix 返回 320 个样本，rank_count=16，step_count=20，nodes_failed=0 |
| Chrome trace | 成功，导出 160 个 traceEvents |
| Cluster nodes | 成功，能看到 rank 0-15，共 16 个节点 |
| HCCL collective | 成功，捕捉到 HcclAllReduce 80 条、HcclBroadcast 4 条、HcclAllGather 1 条 |
| CPU pprof flamegraph | 成功，生成 HTML 和 JSON，pprof total samples=1893，frames=17003，dropped=0 |
| Torch module flamegraph | API 可访问，但没有样本，返回 `No torch profiling samples collected` |
| Web UI 静态页面 | 当前远端源码安装未包含前端静态资源，根路径提示需要先构建 frontend |

这次复验说明，Probing 自带可视化后端在 Ascend 16 卡训练中是可用的。尤其是 Training step matrix 可以直接返回 16 rank × 20 step 的矩阵数据，Chrome trace 可以导出训练阶段 timeline，CPU pprof flamegraph 可以生成可打开的 HTML/JSON，cluster nodes 能识别完整 16 rank，HCCL collective 表也继续可见。

需要注意的是，Training step matrix 的 duration 来自 Probing `train.step` span，表示 Probing 视角下的训练阶段耗时；训练脚本自己的 step time 包含 barrier 和 NPU synchronize，因此二者数值不同是合理的。复验中 matrix 的 warmup 后平均 duration 约为 4.62 ms，而训练脚本端到端计时约为 8.95 ms。

Torch module flamegraph 在当前 torch-npu 环境下没有得到有效样本。此前尝试开启 `PROBING_TORCH_PROFILING=on` 会触发 TorchProbe 配置失败并导致 worker abort，因此本次复验主动关闭了该开关。这个结果说明 CPU pprof flamegraph 可用于当前环境，但 Torch module flamegraph 还需要针对 torch-npu 做兼容性修复。

因此，最终结论可以进一步更新为：Probing 不仅能在 Ascend 训练中采集 SQL 表和 trace 数据，也能通过自身内置可视化后端生成可用的 step matrix、Chrome trace、cluster nodes 和 CPU flamegraph 结果；完整浏览器 Web UI 截图和 Torch module flamegraph 仍受当前前端资源构建状态和 torch-npu 兼容性限制。
