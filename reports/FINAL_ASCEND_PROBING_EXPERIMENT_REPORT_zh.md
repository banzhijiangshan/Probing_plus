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

但 collective 相关观测仍有明显限制：

- `python.comm_collective` 表存在。
- 但在 torch-npu/HCCL DDP 训练中，该表没有记录到 collective 行。

**这说明当前 Probing 对 HCCL collective 的 Python 侧 hook 或事件转换链路还没有完整覆盖 torch-npu/HCCL 的实际 collective 调用**，或者还需要额外启用 HCCL profiling shim 的真实运行链路。

因此，本次实验可以确认“HCCL DDP 训练能跑通”和“Python 训练阶段能被 Probing 观测”，但不能确认“每次 HCCL collective 都能被 Probing 记录为 collective 事件”。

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

### 4. HCCL collective 级别观测仍未完全打通

当前实验中，`python.comm_collective` 表虽然存在，但没有记录到 torch-npu/HCCL DDP 的 collective 行。

这说明当前版本的 Probing 还不能直接宣称已经支持完整 HCCL collective 级别观测。原因可能包括：

- torch-npu 的 distributed collective 没有走到当前 Python hook 覆盖的路径。
- HCCL backend 的调用栈和 NCCL 不同，需要单独适配。
- HCCL profiling shim 虽然能构建和通过单测，但没有在真实训练链路中被正确加载或触发。
- 数据写入和 flush 时机需要额外处理。
- collective 表的语义目前更偏向已有 CUDA/NCCL 路径，还没有完整映射 HCCL。

因此，本次实验对 HCCL collective 的结论应保持谨慎：HCCL DDP 能跑通，但 collective 明细观测还需要继续开发或验证。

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
7. HCCL collective 明细采集尚未完全打通，`python.comm_collective` 在本次真实 HCCL DDP 中没有产生记录。
8. Ascend NPU 的设备级利用率和显存利用率表支持仍不完整。

用一句话概括：Probing 当前已经可以用于 Ascend torch-npu 训练的 Python 层诊断和训练阶段观测，但还不能完整替代面向 Ascend/HCCL 的底层 collective profiler 或 NPU 设备级性能采集工具。

## 六、后续建议

后续如果要把 Probing 更完整地用于 Ascend 训练诊断，建议优先推进以下工作：

1. 完善 HCCL collective hook。

   需要确认 torch-npu/HCCL collective 的实际调用路径，并将其映射到 Probing 的 collective 数据模型中。目标是让 DDP、all-reduce、broadcast、all-gather、reduce-scatter 等操作能够稳定出现在 collective 表中。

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

## 七、最终判断

本次测试达到预期目标，并且相比初始只验证工具构建的阶段，已经推进到了真实 torch-npu/HCCL 训练验证。

当前最有价值的实验结果是：

- Probing 能在 Ascend 训练进程中工作。
- Ascend/HCCL 测试脚本能真实跑通。
- Python 层训练事件可以被有效采集。
- HCCL DDP 可以完成训练。
- collective 级别观测和 NPU 设备级指标仍是后续主要缺口。

因此，Probing 当前适合用于 Ascend 训练的 Python 层行为诊断、训练阶段追踪和基础进程观测；如果要进一步用于 HCCL 通信性能分析和 NPU 设备性能分析，还需要继续补齐 HCCL collective 采集和 Ascend 设备指标采集能力。
