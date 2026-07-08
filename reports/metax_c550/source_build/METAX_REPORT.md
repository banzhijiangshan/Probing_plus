# Probing MetaX C550 测试报告

日志目录：`/root/probing_test_metax/logs/metax_20260707_170256`

## 汇总

| Case | 状态 | 说明 |
| --- | --- | --- |
| TC01_metax_tiny_phase | PASS | MetaX 单进程 tiny 训练与基础 Probing 查询 |
| TC02_metax_manual_span | PASS | MetaX 单进程 manual span 与训练阶段事件 |
| TC03_metax_grad_accum | PASS | MetaX 梯度累积训练与 step/metric 事件 |
| TC04_metax_nccl_ddp | PASS | MetaX 两卡 NCCL DDP 训练与 collective 表查询 |

## 详情

### TC01_metax_tiny_phase

状态：`PASS`

train.log：
```text
METAX_TRAIN preset=tiny pid=34310 device=cuda:0 cuda=True count=2 name=MetaX C550-PL backend=single probing=True
params=664,960
step=0 loss=5.7213 ppl=305.30 alloc_mb=135.6
step=1 loss=5.6556 ppl=285.90 alloc_mb=135.6
step=2 loss=5.6990 ppl=298.56 alloc_mb=135.6
step=3 loss=5.6527 ppl=285.05 alloc_mb=135.6
step=4 loss=5.5729 ppl=263.20 alloc_mb=135.6
METAX_DONE pid=34310 preset=tiny ddp=False

```

train.err：
```text
[2026-07-07T09:03:05Z ERROR probing_server::engine] Error executing SELECT query 'select ts, device_id, name, used_bytes, total_bytes, mem_used_pct from gpu.utilization order by ts desc limit 10': Error during planning: table 'probe.gpu.utilization' not found
/opt/conda/lib/python3.12/site-packages/torch/nn/functional.py:5922: UserWarning: 1Torch was not compiled with memory efficient attention. (Triggered internally at /workspace/framework/mcPytorch/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp:662.)
  return _scaled_dot_product_attention(query, key, value, attn_mask, dropout_p, is_causal, scale = scale, enable_gqa = enable_gqa)
/opt/conda/lib/python3.12/site-packages/torch/autograd/graph.py:823: UserWarning: Attempting to run cuBLAS, but there was no current CUDA context! Attempting to set the primary context... (Triggered internally at /workspace/framework/mcPytorch/aten/src/ATen/cuda/CublasHandlePool.cpp:184.)
  return Variable._execution_engine.run_backward(  # Calls into the C++ engine to run the backward pass

```

`tables.txt`：
```text
sending ctrl commands via unix socket...
┌─────────────────────────┬─────────────────────────┬──────────────────────────┐
│ table_schema            │ table_name              │ table_type               │
├─────────────────────────┼─────────────────────────┼──────────────────────────┤
│ cluster                 │ nodes                   │ BASE TABLE               │
│ cluster                 │ nodes                   │ BASE TABLE               │
│ cpu                     │ tasks                   │ BASE TABLE               │
│ cpu                     │ tasks                   │ BASE TABLE               │
│ cpu                     │ utilization             │ BASE TABLE               │
│ cpu                     │ utilization             │ BASE TABLE               │
│ gpu                     │ devices                 │ BASE TABLE               │
│ gpu                     │ devices                 │ BASE TABLE               │
│ probing                 │ column_docs             │ BASE TABLE               │
│ probing                 │ column_docs             │ BASE TABLE               │
│ probing                 │ table_docs              │ BASE TABLE               │
│ probing                 │ table_docs              │ BASE TABLE               │
│ process                 │ envs                    │ BASE TABLE               │
│ process                 │ envs                    │ BASE TABLE               │
│ process                 │ kmsg                    │ BASE TABLE               │
│ process                 │ kmsg                    │ BASE TABLE               │
│ python                  │ backtrace               │ BASE TABLE               │
│ python                  │ backtrace               │ BASE TABLE               │
│ python                  │ comm_collective         │ BASE TABLE               │
│ python                  │ comm_collective         │ BASE TABLE               │
│ python                  │ trace_event             │ BASE TABLE               │
│ python                  │ trace_event             │ BASE TABLE               │
│ rdma                    │ mlx_hca                 │ BASE TABLE               │
│ rdma                    │ mlx_hca                 │ BASE TABLE               │
└─────────────────────────┴─────────────────────────┴──────────────────────────┘

```

`trace_event.sql`：
```text
sending ctrl commands via unix socket...
┌────────────┬───────┬─────────────┬────────────────────────┬──────────────────┐
│ name       │ phase │ record_type │ attributes             │ event_attributes │
├────────────┼───────┼─────────────┼────────────────────────┼──────────────────┤
│ model-init │       │ span_start  │ {"source": "manual", " │                  │
│            │       │             │ micro_step": 0, "local │                  │
│            │       │             │ _step": 0, "global_ste │                  │
│            │       │             │ p": 0, "micro_batches" │                  │
│            │       │             │ : 1, "rank": 0, "world │                  │
│            │       │             │ _size": 1}             │                  │
└────────────┴───────┴─────────────┴────────────────────────┴──────────────────┘

```

`backtrace.txt`：
```text
sending ctrl commands via unix socket...
[C/C++] 0x7f0876f8a714, file: :0
	backtrace::backtrace::trace_unsynchronized::hd7d7e4df9aca7609

[C/C++] 0x7f0876f8a73e, file: :0
	backtrace::backtrace::trace::hc00b82244579d89f

[C/C++] 0x7f0876e6d5b4, file: :0
	probing_python::features::stack_tracer::SignalTracer::get_native_stacks::h8ec9d9a5067166aa

[C/C++] 0x7f0876e6e638, file: :0
	probing_python::features::stack_tracer::backtrace_signal_handler::h25aa2aabc4cc8038

[C/C++] 0x7f08771c8da7, file: :0
	signal_hook_registry::handler::hc7e212eb6056d52b

[C/C++] 0x7f087ac01e9b, file: :0
	pthread_cond_timedwait

[C/C++] 0x55fa18188fdb, file: /usr/local/src/conda/python-3.12.11/Python/condvar.h:73
	PyCOND_TIMEDWAIT

[C/C++] 0x55fa18188fdb, file: /usr/local/src/conda/python-3.12.11/Python/ceval_gil.c:376
	take_gil

[C/C++] 0x55fa18273c1a, file: /usr/local/src/conda/python-3.12.11/Modules/_io/fileio.c:391
	_io_FileIO___init___impl

[C/C++] 0x55fa18273c1a, file: /usr/local/src/conda/python-3.12.11/Modules/_io/clinic/fileio.c.h:133
	_io_FileIO___init__

[C/C++] 0x55fa1819e144, file: /usr/local/src/conda/python-3.12.11/Objects/typeobject.c:1679
	type_call

[C/C++] 0x55fa1819e144, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:240
	_PyObject_MakeTpCall

[C/C++] 0x55fa1824a1f8, file: /usr/local/src/conda/python-3.12.11/Include/internal/pycore_call.h:90
	_PyObject_VectorcallTstate

[C/C++] 0x55fa1824a1f8, file: /usr/local/src/conda/python-3.12.11/Include/internal/pycore_call.h:77
	_PyObject_VectorcallTstate

[C/C++] 0x55fa1824a1f8, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:562
	_PyObject_CallFunctionVa

[C/C++] 0x55fa1826c2ba, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:616
	_PyObject_CallFunction_SizeT

[C/C++] 0x55fa182733a5, file: /usr/local/src/conda/python-3.12.11/Modules/_io/_iomodule.c:328
	_io_open_impl

[C/C++] 0x55fa182733a5, file: /usr/local/src/conda/python-3.12.11/Modules/_io/clinic/_iomodule.c.h:293
	_io_open

[C/C++] 0x55fa181b0f0b, file: /usr/local/src/conda/python-3.12.11/Objects/methodobject.c:438
	cfunction_vectorcall_FASTCALL_KEYWORDS

[C/C++] 0x55fa1824a0b6, file: /usr/local/src/conda/python-3.12.11/Include/internal/pycore_call.h:92
	_PyObject_VectorcallTstate

[C/C++] 0x55fa1824a0b6, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:562
	_PyObject_CallFunctionVa

[C/C++] 0x55fa1826c2ba, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:616
	_PyObject_CallFunction_SizeT

[C/C++] 0x55fa18273104, file: /usr/local/src/conda/python-3.12.11/Objects/fileobject.c:511
	PyFile_OpenCodeObject

[C/C++] 0x55fa18273078, file: /usr/local/src/conda/python-3.12.11/Modules/_io/_iomodule.c:513
	_io_open_code_impl

[C/C++] 0x55fa18273078, file: /usr/local/src/conda/python-3.12.11/Modules/_io/clinic/_iomodule.c.h:405
	_io_open_code

[Python] file: <frozen importlib._bootstrap_external>:1187 func: get_data
	locals:

[C/C++] 0x7f0876f02c55, file: :0
	std::thread::local::LocalKey<T>::with::h312b0127cccb709c

[C/C++] 0x7f0876ef12d3, file: :0
	probing_python::features::vm_tracer::rust_eval_frame::h9997dba7b64c41e3

[C/C++] 0x55fa181b0dde, file: /usr/local/src/conda/python-3.12.11/Include/internal/pycore_call.h:92
	_PyObject_VectorcallTstate

[C/C++] 0x55fa181b0dde, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:325
	PyObject_Vectorcall

[Python] file: <frozen importlib._bootstrap_external>:1066 func: get_code
	locals:

[C/C++] 0x7f0876f02c55, file: :0
	std::thread::local::LocalKey<T>::with::h312b0127cccb709c

[C/C++] 0x7f0876ef12d3, file: :0
	probing_python::features::vm_tracer::rust_eval_frame::h9997dba7b64c41e3

[C/C++] 0x55fa181b0dde, file: /usr/local/src/conda/python-3.12.11/Include/internal/pycore_call.h:92
	_PyObject_VectorcallTstate

[C/C++] 0x55fa181b0dde, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:325
	PyObject_Vectorcall

[Python] file: <frozen importlib._bootstrap_external>:993 func: exec_module
	locals:

[C/C++] 0x7f0876f02c55, file: :0
	std::thread::local::LocalKey<T>::with::h312b0127cccb709c

[C/C++] 0x7f0876ef12d3, file: :0
	probing_python::features::vm_tracer::rust_eval_frame::h9997dba7b64c41e3

[C/C++] 0x55fa181b0dde, file: /usr/local/src/conda/python-3.12.11/Include/internal/pycore_call.h:92
	_PyObject_VectorcallTstate

[C/C++] 0x55fa181b0dde, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:325
	PyObject_Vectorcall

[Python] file: <frozen importlib._bootstrap>:911 func: _load_unlocked
	locals:

[C/C++] 0x7f0876f02c55, file: :0
	std::thread::local::LocalKey<T>::with::h312b0127cccb709c

[C/C++] 0x7f0876ef12d3, file: :0
	probing_python::features::vm_tracer::rust_eval_frame::h9997dba7b64c41e3

[C/C++] 0x55fa181b0dde, file: /usr/local/src/conda/python-3.12.11/Include/internal/pycore_call.h:92
	_PyObject_VectorcallTstate

[C/C++] 0x55fa181b0dde, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:325
	PyObject_Vectorcall

[Python] file: <frozen importlib._bootstrap>:1304 func: _find_and_load_unlocked
	locals:

[C/C++] 0x7f0876f02c55
...(truncated)
```

`memory.txt`：
```text
sending ctrl commands via unix socket...
Host memory (cpu.utilization):
┌──────────────────┬───────────────────┬───────────────────┬───────────────────┐
│ ts               │ comm              │ rss_kb            │ thread_count      │
├──────────────────┼───────────────────┼───────────────────┼───────────────────┤
│ 1783414984869256 │                   │ 9082204           │ 73                │
│ 1783414983867002 │                   │ 8601412           │ 71                │
│ 1783414982864700 │                   │ 6897748           │ 71                │
│ 1783414981862408 │                   │ 5461956           │ 71                │
│ 1783414980860041 │                   │ 3859176           │ 71                │
│ 1783414979857771 │                   │ 2231608           │ 71                │
│ 1783414978855616 │                   │ 551904            │ 70                │
│ 1783414977852910 │                   │ 446320            │ 70                │
└──────────────────┴───────────────────┴───────────────────┴───────────────────┘
sending ctrl commands via unix socket...

```

`gpu.sql`：
```text
sending ctrl commands via unix socket...
┌────────┬────────┬──────┬─────────┬──────┬──────┬─────────┬─────────┬─────────┐
│ backen │ device │ name │ memory_ │ chip │ uuid │ compute │ registr │ total_m │
│ d      │ _id    │      │ model   │      │      │ _capabi │ y_id    │ em_byte │
│        │        │      │         │      │      │ lity    │         │ s       │
├────────┼────────┼──────┼─────────┼──────┼──────┼─────────┼─────────┼─────────┤

```

`comm_collective.sql`：
```text
sending ctrl commands via unix socket...
┌───┬───┬───┬───┬───┬───┬────┬────┬────┬────┬────┬────┬────┬────┬────┬────┬────┐
│ t │ m │ l │ g │ m │ r │ wo │ ro │ op │ gr │ gr │ pa │ te │ te │ by │ du │ as │
│ i │ i │ o │ l │ i │ a │ rl │ le │    │ ou │ ou │ rt │ ns │ ns │ te │ ra │ yn │
│ m │ c │ c │ o │ c │ n │ d_ │    │    │ p_ │ p_ │ ic │ or │ or │ s  │ ti │ c_ │
│ e │ r │ a │ b │ r │ k │ si │    │    │ ra │ si │ ip │ _s │ _d │    │ on │ op │
│ s │ o │ l │ a │ o │   │ ze │    │    │ nk │ ze │ at │ ha │ ty │    │ _m │    │
│ t │ _ │ _ │ l │ _ │   │    │    │    │    │    │ e_ │ pe │ pe │    │ s  │    │
│ a │ s │ s │ _ │ b │   │    │    │    │    │    │ ra │    │    │    │    │    │
│ m │ t │ t │ s │ a │   │    │    │    │    │    │ nk │    │    │    │    │    │
│ p │ e │ e │ t │ t │   │    │    │    │    │    │ s  │    │    │    │    │    │
│   │ p │ p │ e │ c │   │    │    │    │    │    │    │    │    │    │    │    │
│   │   │   │ p │ h │   │    │    │    │    │    │    │    │    │    │    │    │
│   │   │   │   │ e │   │    │    │    │    │    │    │    │    │    │    │    │
│   │   │   │   │ s │   │    │    │    │    │    │    │    │    │    │    │    │
├───┼───┼───┼───┼───┼───┼────┼────┼────┼────┼────┼────┼────┼────┼────┼────┼────┤

```

### TC02_metax_manual_span

状态：`PASS`

train.log：
```text
METAX_TRAIN preset=wide pid=35229 device=cuda:0 cuda=True count=2 name=MetaX C550-PL backend=single probing=True
params=2,509,312
step=0 loss=5.6343 ppl=279.87 alloc_mb=156.7
step=1 loss=5.6985 ppl=298.42 alloc_mb=156.7
step=2 loss=5.4966 ppl=243.87 alloc_mb=156.7
step=3 loss=5.4316 ppl=228.52 alloc_mb=156.7
step=4 loss=5.4714 ppl=237.80 alloc_mb=156.7
METAX_DONE pid=35229 preset=wide ddp=False

```

train.err：
```text
[2026-07-07T09:03:32Z ERROR probing_server::engine] Error executing SELECT query 'select ts, device_id, name, used_bytes, total_bytes, mem_used_pct from gpu.utilization order by ts desc limit 10': Error during planning: table 'probe.gpu.utilization' not found
/opt/conda/lib/python3.12/site-packages/torch/nn/functional.py:5922: UserWarning: 1Torch was not compiled with memory efficient attention. (Triggered internally at /workspace/framework/mcPytorch/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp:662.)
  return _scaled_dot_product_attention(query, key, value, attn_mask, dropout_p, is_causal, scale = scale, enable_gqa = enable_gqa)
/opt/conda/lib/python3.12/site-packages/torch/autograd/graph.py:823: UserWarning: Attempting to run cuBLAS, but there was no current CUDA context! Attempting to set the primary context... (Triggered internally at /workspace/framework/mcPytorch/aten/src/ATen/cuda/CublasHandlePool.cpp:184.)
  return Variable._execution_engine.run_backward(  # Calls into the C++ engine to run the backward pass

```

`tables.txt`：
```text
sending ctrl commands via unix socket...
┌─────────────────────────┬─────────────────────────┬──────────────────────────┐
│ table_schema            │ table_name              │ table_type               │
├─────────────────────────┼─────────────────────────┼──────────────────────────┤
│ cluster                 │ nodes                   │ BASE TABLE               │
│ cluster                 │ nodes                   │ BASE TABLE               │
│ cpu                     │ tasks                   │ BASE TABLE               │
│ cpu                     │ tasks                   │ BASE TABLE               │
│ cpu                     │ utilization             │ BASE TABLE               │
│ cpu                     │ utilization             │ BASE TABLE               │
│ gpu                     │ devices                 │ BASE TABLE               │
│ gpu                     │ devices                 │ BASE TABLE               │
│ probing                 │ column_docs             │ BASE TABLE               │
│ probing                 │ column_docs             │ BASE TABLE               │
│ probing                 │ table_docs              │ BASE TABLE               │
│ probing                 │ table_docs              │ BASE TABLE               │
│ process                 │ envs                    │ BASE TABLE               │
│ process                 │ envs                    │ BASE TABLE               │
│ process                 │ kmsg                    │ BASE TABLE               │
│ process                 │ kmsg                    │ BASE TABLE               │
│ python                  │ backtrace               │ BASE TABLE               │
│ python                  │ backtrace               │ BASE TABLE               │
│ python                  │ comm_collective         │ BASE TABLE               │
│ python                  │ comm_collective         │ BASE TABLE               │
│ python                  │ trace_event             │ BASE TABLE               │
│ python                  │ trace_event             │ BASE TABLE               │
│ rdma                    │ mlx_hca                 │ BASE TABLE               │
│ rdma                    │ mlx_hca                 │ BASE TABLE               │
└─────────────────────────┴─────────────────────────┴──────────────────────────┘

```

`trace_event.sql`：
```text
sending ctrl commands via unix socket...
┌────────────┬───────┬─────────────┬────────────────────────┬──────────────────┐
│ name       │ phase │ record_type │ attributes             │ event_attributes │
├────────────┼───────┼─────────────┼────────────────────────┼──────────────────┤
│ model-init │       │ span_start  │ {"source": "manual", " │                  │
│            │       │             │ micro_step": 0, "local │                  │
│            │       │             │ _step": 0, "global_ste │                  │
│            │       │             │ p": 0, "micro_batches" │                  │
│            │       │             │ : 1, "rank": 0, "world │                  │
│            │       │             │ _size": 1}             │                  │
└────────────┴───────┴─────────────┴────────────────────────┴──────────────────┘

```

`backtrace.txt`：
```text
sending ctrl commands via unix socket...
[C/C++] 0x7efecc2cd714, file: :0
	backtrace::backtrace::trace_unsynchronized::hd7d7e4df9aca7609

[C/C++] 0x7efecc2cd73e, file: :0
	backtrace::backtrace::trace::hc00b82244579d89f

[C/C++] 0x7efecc1b05b4, file: :0
	probing_python::features::stack_tracer::SignalTracer::get_native_stacks::h8ec9d9a5067166aa

[C/C++] 0x7efecc1b1638, file: :0
	probing_python::features::stack_tracer::backtrace_signal_handler::h25aa2aabc4cc8038

[C/C++] 0x7efecc50bda7, file: :0
	signal_hook_registry::handler::hc7e212eb6056d52b

[C/C++] 0x7efecff4fe9b, file: :0
	pthread_cond_timedwait

[C/C++] 0x55d624944fdb, file: /usr/local/src/conda/python-3.12.11/Python/condvar.h:73
	PyCOND_TIMEDWAIT

[C/C++] 0x55d624944fdb, file: /usr/local/src/conda/python-3.12.11/Python/ceval_gil.c:376
	take_gil

[C/C++] 0x55d624a2fc1a, file: /usr/local/src/conda/python-3.12.11/Modules/_io/fileio.c:391
	_io_FileIO___init___impl

[C/C++] 0x55d624a2fc1a, file: /usr/local/src/conda/python-3.12.11/Modules/_io/clinic/fileio.c.h:133
	_io_FileIO___init__

[C/C++] 0x55d62495a144, file: /usr/local/src/conda/python-3.12.11/Objects/typeobject.c:1679
	type_call

[C/C++] 0x55d62495a144, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:240
	_PyObject_MakeTpCall

[C/C++] 0x55d624a061f8, file: /usr/local/src/conda/python-3.12.11/Include/internal/pycore_call.h:90
	_PyObject_VectorcallTstate

[C/C++] 0x55d624a061f8, file: /usr/local/src/conda/python-3.12.11/Include/internal/pycore_call.h:77
	_PyObject_VectorcallTstate

[C/C++] 0x55d624a061f8, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:562
	_PyObject_CallFunctionVa

[C/C++] 0x55d624a282ba, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:616
	_PyObject_CallFunction_SizeT

[C/C++] 0x55d624a2f3a5, file: /usr/local/src/conda/python-3.12.11/Modules/_io/_iomodule.c:328
	_io_open_impl

[C/C++] 0x55d624a2f3a5, file: /usr/local/src/conda/python-3.12.11/Modules/_io/clinic/_iomodule.c.h:293
	_io_open

[C/C++] 0x55d62496cf0b, file: /usr/local/src/conda/python-3.12.11/Objects/methodobject.c:438
	cfunction_vectorcall_FASTCALL_KEYWORDS

[C/C++] 0x55d624a060b6, file: /usr/local/src/conda/python-3.12.11/Include/internal/pycore_call.h:92
	_PyObject_VectorcallTstate

[C/C++] 0x55d624a060b6, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:562
	_PyObject_CallFunctionVa

[C/C++] 0x55d624a282ba, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:616
	_PyObject_CallFunction_SizeT

[C/C++] 0x55d624a2f104, file: /usr/local/src/conda/python-3.12.11/Objects/fileobject.c:511
	PyFile_OpenCodeObject

[C/C++] 0x55d624a2f078, file: /usr/local/src/conda/python-3.12.11/Modules/_io/_iomodule.c:513
	_io_open_code_impl

[C/C++] 0x55d624a2f078, file: /usr/local/src/conda/python-3.12.11/Modules/_io/clinic/_iomodule.c.h:405
	_io_open_code

[Python] file: <frozen importlib._bootstrap_external>:1187 func: get_data
	locals:

[C/C++] 0x7efecc245c55, file: :0
	std::thread::local::LocalKey<T>::with::h312b0127cccb709c

[C/C++] 0x7efecc2342d3, file: :0
	probing_python::features::vm_tracer::rust_eval_frame::h9997dba7b64c41e3

[C/C++] 0x55d62496cdde, file: /usr/local/src/conda/python-3.12.11/Include/internal/pycore_call.h:92
	_PyObject_VectorcallTstate

[C/C++] 0x55d62496cdde, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:325
	PyObject_Vectorcall

[Python] file: <frozen importlib._bootstrap_external>:1066 func: get_code
	locals:

[C/C++] 0x7efecc245c55, file: :0
	std::thread::local::LocalKey<T>::with::h312b0127cccb709c

[C/C++] 0x7efecc2342d3, file: :0
	probing_python::features::vm_tracer::rust_eval_frame::h9997dba7b64c41e3

[C/C++] 0x55d62496cdde, file: /usr/local/src/conda/python-3.12.11/Include/internal/pycore_call.h:92
	_PyObject_VectorcallTstate

[C/C++] 0x55d62496cdde, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:325
	PyObject_Vectorcall

[Python] file: <frozen importlib._bootstrap_external>:993 func: exec_module
	locals:

[C/C++] 0x7efecc245c55, file: :0
	std::thread::local::LocalKey<T>::with::h312b0127cccb709c

[C/C++] 0x7efecc2342d3, file: :0
	probing_python::features::vm_tracer::rust_eval_frame::h9997dba7b64c41e3

[C/C++] 0x55d62496cdde, file: /usr/local/src/conda/python-3.12.11/Include/internal/pycore_call.h:92
	_PyObject_VectorcallTstate

[C/C++] 0x55d62496cdde, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:325
	PyObject_Vectorcall

[Python] file: <frozen importlib._bootstrap>:911 func: _load_unlocked
	locals:

[C/C++] 0x7efecc245c55, file: :0
	std::thread::local::LocalKey<T>::with::h312b0127cccb709c

[C/C++] 0x7efecc2342d3, file: :0
	probing_python::features::vm_tracer::rust_eval_frame::h9997dba7b64c41e3

[C/C++] 0x55d62496cdde, file: /usr/local/src/conda/python-3.12.11/Include/internal/pycore_call.h:92
	_PyObject_VectorcallTstate

[C/C++] 0x55d62496cdde, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:325
	PyObject_Vectorcall

[Python] file: <frozen importlib._bootstrap>:1304 func: _find_and_load_unlocked
	locals:

[C/C++] 0x7efecc245c55
...(truncated)
```

`memory.txt`：
```text
sending ctrl commands via unix socket...
Host memory (cpu.utilization):
┌──────────────────┬───────────────────┬───────────────────┬───────────────────┐
│ ts               │ comm              │ rss_kb            │ thread_count      │
├──────────────────┼───────────────────┼───────────────────┼───────────────────┤
│ 1783415012073642 │                   │ 9073804           │ 73                │
│ 1783415011071392 │                   │ 8614032           │ 71                │
│ 1783415010067986 │                   │ 6956120           │ 71                │
│ 1783415009065677 │                   │ 5536248           │ 71                │
│ 1783415008063344 │                   │ 3886788           │ 71                │
│ 1783415007061063 │                   │ 2289876           │ 71                │
│ 1783415006058765 │                   │ 549232            │ 70                │
│ 1783415005056124 │                   │ 440320            │ 70                │
└──────────────────┴───────────────────┴───────────────────┴───────────────────┘
sending ctrl commands via unix socket...

```

`gpu.sql`：
```text
sending ctrl commands via unix socket...
┌────────┬────────┬──────┬─────────┬──────┬──────┬─────────┬─────────┬─────────┐
│ backen │ device │ name │ memory_ │ chip │ uuid │ compute │ registr │ total_m │
│ d      │ _id    │      │ model   │      │      │ _capabi │ y_id    │ em_byte │
│        │        │      │         │      │      │ lity    │         │ s       │
├────────┼────────┼──────┼─────────┼──────┼──────┼─────────┼─────────┼─────────┤

```

`comm_collective.sql`：
```text
sending ctrl commands via unix socket...
┌───┬───┬───┬───┬───┬───┬────┬────┬────┬────┬────┬────┬────┬────┬────┬────┬────┐
│ t │ m │ l │ g │ m │ r │ wo │ ro │ op │ gr │ gr │ pa │ te │ te │ by │ du │ as │
│ i │ i │ o │ l │ i │ a │ rl │ le │    │ ou │ ou │ rt │ ns │ ns │ te │ ra │ yn │
│ m │ c │ c │ o │ c │ n │ d_ │    │    │ p_ │ p_ │ ic │ or │ or │ s  │ ti │ c_ │
│ e │ r │ a │ b │ r │ k │ si │    │    │ ra │ si │ ip │ _s │ _d │    │ on │ op │
│ s │ o │ l │ a │ o │   │ ze │    │    │ nk │ ze │ at │ ha │ ty │    │ _m │    │
│ t │ _ │ _ │ l │ _ │   │    │    │    │    │    │ e_ │ pe │ pe │    │ s  │    │
│ a │ s │ s │ _ │ b │   │    │    │    │    │    │ ra │    │    │    │    │    │
│ m │ t │ t │ s │ a │   │    │    │    │    │    │ nk │    │    │    │    │    │
│ p │ e │ e │ t │ t │   │    │    │    │    │    │ s  │    │    │    │    │    │
│   │ p │ p │ e │ c │   │    │    │    │    │    │    │    │    │    │    │    │
│   │   │   │ p │ h │   │    │    │    │    │    │    │    │    │    │    │    │
│   │   │   │   │ e │   │    │    │    │    │    │    │    │    │    │    │    │
│   │   │   │   │ s │   │    │    │    │    │    │    │    │    │    │    │    │
├───┼───┼───┼───┼───┼───┼────┼────┼────┼────┼────┼────┼────┼────┼────┼────┼────┤

```

### TC03_metax_grad_accum

状态：`PASS`

train.log：
```text
METAX_TRAIN preset=grad_accum pid=36148 device=cuda:0 cuda=True count=2 name=MetaX C550-PL backend=single probing=True
params=664,960
step=0 loss=5.7346 ppl=309.39 alloc_mb=138.4
step=1 loss=5.6250 ppl=277.28 alloc_mb=138.4
step=2 loss=5.5794 ppl=264.91 alloc_mb=138.4
step=3 loss=5.5266 ppl=251.28 alloc_mb=138.4
step=4 loss=5.5010 ppl=244.93 alloc_mb=138.4
METAX_DONE pid=36148 preset=grad_accum ddp=False

```

train.err：
```text
[2026-07-07T09:03:59Z ERROR probing_server::engine] Error executing SELECT query 'select ts, device_id, name, used_bytes, total_bytes, mem_used_pct from gpu.utilization order by ts desc limit 10': Error during planning: table 'probe.gpu.utilization' not found
/opt/conda/lib/python3.12/site-packages/torch/nn/functional.py:5922: UserWarning: 1Torch was not compiled with memory efficient attention. (Triggered internally at /workspace/framework/mcPytorch/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp:662.)
  return _scaled_dot_product_attention(query, key, value, attn_mask, dropout_p, is_causal, scale = scale, enable_gqa = enable_gqa)
/opt/conda/lib/python3.12/site-packages/torch/autograd/graph.py:823: UserWarning: Attempting to run cuBLAS, but there was no current CUDA context! Attempting to set the primary context... (Triggered internally at /workspace/framework/mcPytorch/aten/src/ATen/cuda/CublasHandlePool.cpp:184.)
  return Variable._execution_engine.run_backward(  # Calls into the C++ engine to run the backward pass

```

`tables.txt`：
```text
sending ctrl commands via unix socket...
┌─────────────────────────┬─────────────────────────┬──────────────────────────┐
│ table_schema            │ table_name              │ table_type               │
├─────────────────────────┼─────────────────────────┼──────────────────────────┤
│ cluster                 │ nodes                   │ BASE TABLE               │
│ cluster                 │ nodes                   │ BASE TABLE               │
│ cpu                     │ tasks                   │ BASE TABLE               │
│ cpu                     │ tasks                   │ BASE TABLE               │
│ cpu                     │ utilization             │ BASE TABLE               │
│ cpu                     │ utilization             │ BASE TABLE               │
│ gpu                     │ devices                 │ BASE TABLE               │
│ gpu                     │ devices                 │ BASE TABLE               │
│ probing                 │ column_docs             │ BASE TABLE               │
│ probing                 │ column_docs             │ BASE TABLE               │
│ probing                 │ table_docs              │ BASE TABLE               │
│ probing                 │ table_docs              │ BASE TABLE               │
│ process                 │ envs                    │ BASE TABLE               │
│ process                 │ envs                    │ BASE TABLE               │
│ process                 │ kmsg                    │ BASE TABLE               │
│ process                 │ kmsg                    │ BASE TABLE               │
│ python                  │ backtrace               │ BASE TABLE               │
│ python                  │ backtrace               │ BASE TABLE               │
│ python                  │ comm_collective         │ BASE TABLE               │
│ python                  │ comm_collective         │ BASE TABLE               │
│ python                  │ trace_event             │ BASE TABLE               │
│ python                  │ trace_event             │ BASE TABLE               │
│ rdma                    │ mlx_hca                 │ BASE TABLE               │
│ rdma                    │ mlx_hca                 │ BASE TABLE               │
└─────────────────────────┴─────────────────────────┴──────────────────────────┘

```

`trace_event.sql`：
```text
sending ctrl commands via unix socket...
┌────────────┬───────┬─────────────┬────────────────────────┬──────────────────┐
│ name       │ phase │ record_type │ attributes             │ event_attributes │
├────────────┼───────┼─────────────┼────────────────────────┼──────────────────┤
│ model-init │       │ span_start  │ {"source": "manual", " │                  │
│            │       │             │ micro_step": 0, "local │                  │
│            │       │             │ _step": 0, "global_ste │                  │
│            │       │             │ p": 0, "micro_batches" │                  │
│            │       │             │ : 1, "rank": 0, "world │                  │
│            │       │             │ _size": 1}             │                  │
└────────────┴───────┴─────────────┴────────────────────────┴──────────────────┘

```

`backtrace.txt`：
```text
sending ctrl commands via unix socket...
[C/C++] 0x7facade7e714, file: :0
	backtrace::backtrace::trace_unsynchronized::hd7d7e4df9aca7609

[C/C++] 0x7facade7e73e, file: :0
	backtrace::backtrace::trace::hc00b82244579d89f

[C/C++] 0x7facadd615b4, file: :0
	probing_python::features::stack_tracer::SignalTracer::get_native_stacks::h8ec9d9a5067166aa

[C/C++] 0x7facadd62638, file: :0
	probing_python::features::stack_tracer::backtrace_signal_handler::h25aa2aabc4cc8038

[C/C++] 0x7facae0bcda7, file: :0
	signal_hook_registry::handler::hc7e212eb6056d52b

[C/C++] 0x7facb1af5e9b, file: :0
	pthread_cond_timedwait

[C/C++] 0x55644de99fdb, file: /usr/local/src/conda/python-3.12.11/Python/condvar.h:73
	PyCOND_TIMEDWAIT

[C/C++] 0x55644de99fdb, file: /usr/local/src/conda/python-3.12.11/Python/ceval_gil.c:376
	take_gil

[C/C++] 0x55644df84c1a, file: /usr/local/src/conda/python-3.12.11/Modules/_io/fileio.c:391
	_io_FileIO___init___impl

[C/C++] 0x55644df84c1a, file: /usr/local/src/conda/python-3.12.11/Modules/_io/clinic/fileio.c.h:133
	_io_FileIO___init__

[C/C++] 0x55644deaf144, file: /usr/local/src/conda/python-3.12.11/Objects/typeobject.c:1679
	type_call

[C/C++] 0x55644deaf144, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:240
	_PyObject_MakeTpCall

[C/C++] 0x55644df5b1f8, file: /usr/local/src/conda/python-3.12.11/Include/internal/pycore_call.h:90
	_PyObject_VectorcallTstate

[C/C++] 0x55644df5b1f8, file: /usr/local/src/conda/python-3.12.11/Include/internal/pycore_call.h:77
	_PyObject_VectorcallTstate

[C/C++] 0x55644df5b1f8, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:562
	_PyObject_CallFunctionVa

[C/C++] 0x55644df7d2ba, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:616
	_PyObject_CallFunction_SizeT

[C/C++] 0x55644df843a5, file: /usr/local/src/conda/python-3.12.11/Modules/_io/_iomodule.c:328
	_io_open_impl

[C/C++] 0x55644df843a5, file: /usr/local/src/conda/python-3.12.11/Modules/_io/clinic/_iomodule.c.h:293
	_io_open

[C/C++] 0x55644dec1f0b, file: /usr/local/src/conda/python-3.12.11/Objects/methodobject.c:438
	cfunction_vectorcall_FASTCALL_KEYWORDS

[C/C++] 0x55644df5b0b6, file: /usr/local/src/conda/python-3.12.11/Include/internal/pycore_call.h:92
	_PyObject_VectorcallTstate

[C/C++] 0x55644df5b0b6, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:562
	_PyObject_CallFunctionVa

[C/C++] 0x55644df7d2ba, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:616
	_PyObject_CallFunction_SizeT

[C/C++] 0x55644df84104, file: /usr/local/src/conda/python-3.12.11/Objects/fileobject.c:511
	PyFile_OpenCodeObject

[C/C++] 0x55644df84078, file: /usr/local/src/conda/python-3.12.11/Modules/_io/_iomodule.c:513
	_io_open_code_impl

[C/C++] 0x55644df84078, file: /usr/local/src/conda/python-3.12.11/Modules/_io/clinic/_iomodule.c.h:405
	_io_open_code

[Python] file: <frozen importlib._bootstrap_external>:1187 func: get_data
	locals:

[C/C++] 0x7facaddf6c55, file: :0
	std::thread::local::LocalKey<T>::with::h312b0127cccb709c

[C/C++] 0x7facadde52d3, file: :0
	probing_python::features::vm_tracer::rust_eval_frame::h9997dba7b64c41e3

[C/C++] 0x55644dec1dde, file: /usr/local/src/conda/python-3.12.11/Include/internal/pycore_call.h:92
	_PyObject_VectorcallTstate

[C/C++] 0x55644dec1dde, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:325
	PyObject_Vectorcall

[Python] file: <frozen importlib._bootstrap_external>:1066 func: get_code
	locals:

[C/C++] 0x7facaddf6c55, file: :0
	std::thread::local::LocalKey<T>::with::h312b0127cccb709c

[C/C++] 0x7facadde52d3, file: :0
	probing_python::features::vm_tracer::rust_eval_frame::h9997dba7b64c41e3

[C/C++] 0x55644dec1dde, file: /usr/local/src/conda/python-3.12.11/Include/internal/pycore_call.h:92
	_PyObject_VectorcallTstate

[C/C++] 0x55644dec1dde, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:325
	PyObject_Vectorcall

[Python] file: <frozen importlib._bootstrap_external>:993 func: exec_module
	locals:

[C/C++] 0x7facaddf6c55, file: :0
	std::thread::local::LocalKey<T>::with::h312b0127cccb709c

[C/C++] 0x7facadde52d3, file: :0
	probing_python::features::vm_tracer::rust_eval_frame::h9997dba7b64c41e3

[C/C++] 0x55644dec1dde, file: /usr/local/src/conda/python-3.12.11/Include/internal/pycore_call.h:92
	_PyObject_VectorcallTstate

[C/C++] 0x55644dec1dde, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:325
	PyObject_Vectorcall

[Python] file: <frozen importlib._bootstrap>:911 func: _load_unlocked
	locals:

[C/C++] 0x7facaddf6c55, file: :0
	std::thread::local::LocalKey<T>::with::h312b0127cccb709c

[C/C++] 0x7facadde52d3, file: :0
	probing_python::features::vm_tracer::rust_eval_frame::h9997dba7b64c41e3

[C/C++] 0x55644dec1dde, file: /usr/local/src/conda/python-3.12.11/Include/internal/pycore_call.h:92
	_PyObject_VectorcallTstate

[C/C++] 0x55644dec1dde, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:325
	PyObject_Vectorcall

[Python] file: <frozen importlib._bootstrap>:1304 func: _find_and_load_unlocked
	locals:

[C/C++] 0x7facaddf6c55
...(truncated)
```

`memory.txt`：
```text
sending ctrl commands via unix socket...
Host memory (cpu.utilization):
┌──────────────────┬───────────────────┬───────────────────┬───────────────────┐
│ ts               │ comm              │ rss_kb            │ thread_count      │
├──────────────────┼───────────────────┼───────────────────┼───────────────────┤
│ 1783415039231891 │                   │ 9083368           │ 73                │
│ 1783415038229562 │                   │ 8674476           │ 71                │
│ 1783415037227314 │                   │ 6949740           │ 71                │
│ 1783415036225004 │                   │ 5483876           │ 71                │
│ 1783415035222628 │                   │ 3863840           │ 71                │
│ 1783415034220393 │                   │ 2256176           │ 71                │
│ 1783415033218268 │                   │ 550268            │ 70                │
│ 1783415032215759 │                   │ 441176            │ 70                │
└──────────────────┴───────────────────┴───────────────────┴───────────────────┘
sending ctrl commands via unix socket...

```

`gpu.sql`：
```text
sending ctrl commands via unix socket...
┌────────┬────────┬──────┬─────────┬──────┬──────┬─────────┬─────────┬─────────┐
│ backen │ device │ name │ memory_ │ chip │ uuid │ compute │ registr │ total_m │
│ d      │ _id    │      │ model   │      │      │ _capabi │ y_id    │ em_byte │
│        │        │      │         │      │      │ lity    │         │ s       │
├────────┼────────┼──────┼─────────┼──────┼──────┼─────────┼─────────┼─────────┤

```

`comm_collective.sql`：
```text
sending ctrl commands via unix socket...
┌───┬───┬───┬───┬───┬───┬────┬────┬────┬────┬────┬────┬────┬────┬────┬────┬────┐
│ t │ m │ l │ g │ m │ r │ wo │ ro │ op │ gr │ gr │ pa │ te │ te │ by │ du │ as │
│ i │ i │ o │ l │ i │ a │ rl │ le │    │ ou │ ou │ rt │ ns │ ns │ te │ ra │ yn │
│ m │ c │ c │ o │ c │ n │ d_ │    │    │ p_ │ p_ │ ic │ or │ or │ s  │ ti │ c_ │
│ e │ r │ a │ b │ r │ k │ si │    │    │ ra │ si │ ip │ _s │ _d │    │ on │ op │
│ s │ o │ l │ a │ o │   │ ze │    │    │ nk │ ze │ at │ ha │ ty │    │ _m │    │
│ t │ _ │ _ │ l │ _ │   │    │    │    │    │    │ e_ │ pe │ pe │    │ s  │    │
│ a │ s │ s │ _ │ b │   │    │    │    │    │    │ ra │    │    │    │    │    │
│ m │ t │ t │ s │ a │   │    │    │    │    │    │ nk │    │    │    │    │    │
│ p │ e │ e │ t │ t │   │    │    │    │    │    │ s  │    │    │    │    │    │
│   │ p │ p │ e │ c │   │    │    │    │    │    │    │    │    │    │    │    │
│   │   │   │ p │ h │   │    │    │    │    │    │    │    │    │    │    │    │
│   │   │   │   │ e │   │    │    │    │    │    │    │    │    │    │    │    │
│   │   │   │   │ s │   │    │    │    │    │    │    │    │    │    │    │    │
├───┼───┼───┼───┼───┼───┼────┼────┼────┼────┼────┼────┼────┼────┼────┼────┼────┤

```

### TC04_metax_nccl_ddp

状态：`PASS`

train.log：
```text
METAX_TRAIN preset=tiny pid=37244 device=cuda:0 cuda=True count=2 name=MetaX C550-PL backend=nccl probing=True
params=664,960
step=0 loss=5.6431 ppl=282.33 alloc_mb=138.1
step=1 loss=5.5971 ppl=269.65 alloc_mb=138.1
step=2 loss=5.5771 ppl=264.31 alloc_mb=138.1
step=3 loss=5.5139 ppl=248.13 alloc_mb=138.1
METAX_DONE pid=37244 preset=tiny ddp=True

```

train.err：
```text
W0707 17:04:20.376000 37067 site-packages/torch/distributed/run.py:792] 
W0707 17:04:20.376000 37067 site-packages/torch/distributed/run.py:792] *****************************************
W0707 17:04:20.376000 37067 site-packages/torch/distributed/run.py:792] Setting OMP_NUM_THREADS environment variable for each process to be 1 in default, to avoid your system being overloaded, please further tune the variable for optimal performance in your application as needed. 
W0707 17:04:20.376000 37067 site-packages/torch/distributed/run.py:792] *****************************************
/opt/conda/lib/python3.12/site-packages/torch/nn/functional.py:5922: UserWarning: 1Torch was not compiled with memory efficient attention. (Triggered internally at /workspace/framework/mcPytorch/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp:662.)
  return _scaled_dot_product_attention(query, key, value, attn_mask, dropout_p, is_causal, scale = scale, enable_gqa = enable_gqa)
/opt/conda/lib/python3.12/site-packages/torch/nn/functional.py:5922: UserWarning: 1Torch was not compiled with memory efficient attention. (Triggered internally at /workspace/framework/mcPytorch/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp:662.)
  return _scaled_dot_product_attention(query, key, value, attn_mask, dropout_p, is_causal, scale = scale, enable_gqa = enable_gqa)
/opt/conda/lib/python3.12/site-packages/torch/autograd/graph.py:823: UserWarning: Attempting to run cuBLAS, but there was no current CUDA context! Attempting to set the primary context... (Triggered internally at /workspace/framework/mcPytorch/aten/src/ATen/cuda/CublasHandlePool.cpp:184.)
  return Variable._execution_engine.run_backward(  # Calls into the C++ engine to run the backward pass

```

## 初步结论

- MetaX C550 可以通过 PyTorch CUDA 兼容接口运行本测试中的单进程训练。
- MetaX C550 的分布式后端在本环境中以 NCCL 可用性暴露，因此 DDP 用例按 NCCL backend 验证。
- Probing 是否能提供 trace_event/backtrace/memory/collective 数据，以各 case 采集文件为准。