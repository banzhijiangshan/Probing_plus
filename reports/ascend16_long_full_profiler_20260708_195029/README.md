# Ascend 16 卡长 benchmark：Probing vs full torch.profiler

本轮实验将 benchmark 从 20 step 拉长到 100 step，前 10 step 作为 warmup。对比三组：

- `baseline`：不开 Probing，不开 profiler。
- `probing`：开启 Probing 训练阶段追踪和 HCCL shim。
- `torch_profiler_full`：开启 torch.profiler 重选项。

## torch.profiler full 选项

```json
{
  "activities": "[<ProfilerActivity.CPU: 0>, <ProfilerActivity.PrivateUse1: 5>]",
  "record_shapes": "True",
  "profile_memory": "True",
  "with_stack": "True",
  "with_flops": "True",
  "with_modules": "True",
  "acc_events": "True"
}
```

## 关键图表

- [稳健 step time 对比](figures/robust_step_time_comparison.png)
- [16 rank step time 热力图](figures/long_step_time_heatmaps.png)
- [loss 曲线](figures/long_loss_curves.png)

![稳健 step time 对比](figures/robust_step_time_comparison.png)

![16 rank step time 热力图](figures/long_step_time_heatmaps.png)

![loss 曲线](figures/long_loss_curves.png)

## 指标汇总

```csv
mode,samples,mean_step_ms,median_step_ms,trim95_mean_step_ms,trim99_mean_step_ms,p90_step_ms,p95_step_ms,p99_step_ms,min_step_ms,max_step_ms,mean_loss,final_loss,median_overhead_vs_baseline_pct,trim95_overhead_vs_baseline_pct,trim99_overhead_vs_baseline_pct
baseline,1440,10.196528609635102,3.6389771848917007,3.7640228919270964,4.324429044336603,5.089425109326838,7.542869262397289,567.9340819641948,3.0625760555267334,568.6404686421156,0.0579805583438157,6.276983640418621e-06,0.0,0.0,0.0
probing,1440,7.64628284636678,7.08515290170908,7.295333837534775,7.513658017442937,8.959096297621727,9.770780429244041,20.216229483485222,6.236223503947258,20.26274800300598,0.05798055781874546,6.27698318567127e-06,94.70176760451277,93.81746729493787,73.74913405696968
torch_profiler_full,1440,5.002836458798912,4.7959256917238235,4.930400932262167,4.983500818672933,5.690141394734383,5.898020043969154,6.816784702241421,4.187988117337227,6.865439936518669,0.05798055850208767,6.276983640418621e-06,31.7932333193937,30.987538434919305,15.2406657059033

```

注意：本轮 baseline 出现一个全 rank 同步慢 step，step 70 约 568 ms，导致普通 mean 被严重抬高。因此更适合用 median、trim95 mean、P95 等稳健指标比较典型开销。

从稳健指标看：

- baseline median: 3.64 ms。
- torch_profiler_full median: 4.80 ms，约 +31.8%。
- probing median: 7.09 ms，约 +94.7%。

这说明把 torch.profiler 的重选项全部打开后，它确实比上一轮轻量 profiler 更慢；但在这个小模型 16 卡 DDP microbenchmark 中，Probing 仍然比 full torch.profiler 更慢。原因是 Probing 同时做在线训练阶段事件、内存表写入、HCCL collective shim 等采集。

## Probing 侧采集摘要

HCCL collective：

```csv
op_name,n
HcclBroadcast,4
HcclAllReduce,400
HcclAllGather,1

```

Python trace event：

```csv
name,phase,record_type,n
forward,forward,span_start,100
backward,backward,span_start,100
train.step,,span_start,100
,,span_end,400
optimizer,optimizer,span_start,100

```
