# Probing Web UI 截图索引（重跑版）

本轮截图使用重新启动的 Ascend NPU 单进程训练进程，Web UI PID 为 `265578`，本地访问端口为 `38185`。

## Dashboard 总览
- 文件: [01_dashboard.png](01_dashboard.png)
- URL: `http://127.0.0.1:38185/?pid=265578`
- 页面校验：`ok=True`

![Dashboard 总览](01_dashboard.png)

## Training 训练 step 指标
- 文件: [02_training.png](02_training.png)
- URL: `http://127.0.0.1:38185/training?pid=265578`
- 页面校验：`ok=True`

![Training 训练 step 指标](02_training.png)

## Stacks 调用栈
- 文件: [03_stacks.png](03_stacks.png)
- URL: `http://127.0.0.1:38185/stacks?pid=265578`
- 页面校验：`ok=True`

![Stacks 调用栈](03_stacks.png)

## Profiling CPU pprof
- 文件: [04_profiling_pprof.png](04_profiling_pprof.png)
- URL: `http://127.0.0.1:38185/profiling/pprof?pid=265578`
- 页面校验：`ok=True`

![Profiling CPU pprof](04_profiling_pprof.png)

## Profiling Torch flamegraph
- 文件: [05_profiling_torch.png](05_profiling_torch.png)
- URL: `http://127.0.0.1:38185/profiling/torch?pid=265578`
- 页面校验：`ok=True`

![Profiling Torch flamegraph](05_profiling_torch.png)

## Profiling Chrome trace
- 文件: [06_profiling_trace.png](06_profiling_trace.png)
- URL: `http://127.0.0.1:38185/profiling/trace?pid=265578`
- 页面校验：`ok=True`

![Profiling Chrome trace](06_profiling_trace.png)

## Analytics SQL / 表目录
- 文件: [07_analytics.png](07_analytics.png)
- URL: `http://127.0.0.1:38185/analytics?pid=265578`
- 页面校验：`ok=True`

![Analytics SQL / 表目录](07_analytics.png)

## Spans 时间线
- 文件: [08_spans.png](08_spans.png)
- URL: `http://127.0.0.1:38185/spans?pid=265578`
- 页面校验：`ok=True`

![Spans 时间线](08_spans.png)
