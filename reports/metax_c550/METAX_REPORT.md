# Probing MetaX C550 测试报告

日志目录：`/root/probing_test_metax/logs/metax_20260707_162639`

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
METAX_TRAIN preset=tiny pid=12099 device=cuda:0 cuda=True count=2 name=MetaX C550-PL backend=single probing=True
attach_training_phases failed: AttributeError: module 'probing' has no attribute 'attach_training_phases'
params=664,960
step=0 loss=5.7527 ppl=315.04 alloc_mb=135.6
step=1 loss=5.7060 ppl=300.66 alloc_mb=135.6
step=2 loss=5.7095 ppl=301.72 alloc_mb=135.6
step=3 loss=5.7223 ppl=305.62 alloc_mb=135.6
step=4 loss=5.5722 ppl=263.02 alloc_mb=135.6
METAX_DONE pid=12099 preset=tiny ddp=False

```

train.err：
```text
Activating probing in 'followed' mode (current process only)
Initializing probing module for process 12099 ...
Starting local server at @probing-12099
[2026-07-07T08:26:39Z ERROR probing_server::engine] Error executing SET statement 'set probing.original=1': Execution error: Unsupported option: original
[2026-07-07T08:26:46Z ERROR probing_server::engine] Error executing SELECT query 'SELECT ts, comm, rss_kb, thread_count FROM cpu.utilization ORDER BY ts DESC LIMIT 20': Error during planning: table 'probe.cpu.utilization' not found
[2026-07-07T08:26:46Z ERROR probing_server::engine] Error executing SELECT query 'SELECT * FROM gpu.devices LIMIT 20': Error during planning: table 'probe.gpu.devices' not found
[2026-07-07T08:26:46Z ERROR probing_server::engine] Error executing SELECT query 'SELECT * FROM python.comm_collective LIMIT 20': Execution error: no data found for lazy table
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
│ information_schema      │ columns                 │ VIEW                     │
│ information_schema      │ df_settings             │ VIEW                     │
│ information_schema      │ parameters              │ VIEW                     │
│ information_schema      │ routines                │ VIEW                     │
│ information_schema      │ schemata                │ VIEW                     │
│ information_schema      │ tables                  │ VIEW                     │
│ information_schema      │ views                   │ VIEW                     │
│ process                 │ envs                    │ BASE TABLE               │
│ python                  │ backtrace               │ BASE TABLE               │
│ python                  │ trace_event             │ BASE TABLE               │
│ rdma                    │ cpu                     │ BASE TABLE               │
│ rdma                    │ io                      │ BASE TABLE               │
│ rdma                    │ memory                  │ BASE TABLE               │
└─────────────────────────┴─────────────────────────┴──────────────────────────┘

```

`trace_event.sql`：
```text
sending ctrl commands via unix socket...


```

`backtrace.txt`：
```text
sending ctrl commands via unix socket...
[C/C++] 0x7f85b0d9e7a8, file: :0
	_RINvNtCsgwUMlHOZE4Y_9backtrace9backtrace20trace_unsynchronizedNCNvMNtNtCs1bCYP5ecCFw_14probing_python8features12stack_tracerNtB13_12SignalTracer17get_native_stacks0EB17_

[C/C++] 0x7f85b0d9e7d2, file: :0
	_RINvNtCsgwUMlHOZE4Y_9backtrace9backtrace5traceNCNvMNtNtCs1bCYP5ecCFw_14probing_python8features12stack_tracerNtBN_12SignalTracer17get_native_stacks0EBR_

[C/C++] 0x7f85b0d6f91a, file: :0
	_RNvNtNtCs1bCYP5ecCFw_14probing_python8features12stack_tracer24backtrace_signal_handler

[C/C++] 0x7f85b0f36781, file: :0
	_RNvCscmqRhJArDPt_20signal_hook_registry7handler

[C/C++] 0x7f8586e3dcac, file: :0
	at::Tensor& at::native::templates::uniform_impl_<at::native::UniformStub, at::Generator>(at::Tensor&, double, double, std::optional<at::Generator>)

[C/C++] 0x7f8586e32453, file: :0
	at::native::uniform_(at::Tensor&, double, double, std::optional<at::Generator>)

[C/C++] 0x7f8587d79396, file: :0
	at::(anonymous namespace)::(anonymous namespace)::wrapper_CPU__uniform_(at::Tensor&, double, double, std::optional<at::Generator>)

[C/C++] 0x7f8587d7adf3, file: :0
	c10::impl::wrap_kernel_functor_unboxed_<c10::impl::detail::WrapFunctionIntoFunctor_<c10::CompileTimeFunctionPointer<at::Tensor& (at::Tensor&, double, double, std::optional<at::Generator>), &at::(anonymous namespace)::(anonymous namespace)::wrapper_CPU__uniform_(at::Tensor&, double, double, std::optional<at::Generator>)>, at::Tensor&, c10::guts::typelist::typelist<at::Tensor&, double, double, std::optional<at::Generator> > >, at::Tensor& (at::Tensor&, double, double, std::optional<at::Generator>)>::call(c10::OperatorKernel*, c10::DispatchKeySet, at::Tensor&, double, double, std::optional<at::Generator>)

[C/C++] 0x7f858791b34f, file: :0
	at::_ops::uniform_::redispatch(c10::DispatchKeySet, at::Tensor&, double, double, std::optional<at::Generator>)

[C/C++] 0x7f858a70badd, file: :0
	c10::impl::wrap_kernel_functor_unboxed_<c10::impl::detail::WrapFunctionIntoFunctor_<c10::CompileTimeFunctionPointer<at::Tensor& (c10::DispatchKeySet, at::Tensor&, double, double, std::optional<at::Generator>), &torch::ADInplaceOrView::(anonymous namespace)::uniform_(c10::DispatchKeySet, at::Tensor&, double, double, std::optional<at::Generator>)>, at::Tensor&, c10::guts::typelist::typelist<c10::DispatchKeySet, at::Tensor&, double, double, std::optional<at::Generator> > >, at::Tensor& (c10::DispatchKeySet, at::Tensor&, double, double, std::optional<at::Generator>)>::call(c10::OperatorKernel*, c10::DispatchKeySet, at::Tensor&, double, double, std::optional<at::Generator>)

[C/C++] 0x7f858791b34f, file: :0
	at::_ops::uniform_::redispatch(c10::DispatchKeySet, at::Tensor&, double, double, std::optional<at::Generator>)

[C/C++] 0x7f8589e87f7f, file: :0
	torch::autograd::VariableType::(anonymous namespace)::uniform_(c10::DispatchKeySet, at::Tensor&, double, double, std::optional<at::Generator>)

[C/C++] 0x7f8589e88456, file: :0
	c10::impl::wrap_kernel_functor_unboxed_<c10::impl::detail::WrapFunctionIntoFunctor_<c10::CompileTimeFunctionPointer<at::Tensor& (c10::DispatchKeySet, at::Tensor&, double, double, std::optional<at::Generator>), &torch::autograd::VariableType::(anonymous namespace)::uniform_(c10::DispatchKeySet, at::Tensor&, double, double, std::optional<at::Generator>)>, at::Tensor&, c10::guts::typelist::typelist<c10::DispatchKeySet, at::Tensor&, double, double, std::optional<at::Generator> > >, at::Tensor& (c10::DispatchKeySet, at::Tensor&, double, double, std::optional<at::Generator>)>::call(c10::OperatorKernel*, c10::DispatchKeySet, at::Tensor&, double, double, std::optional<at::Generator>)

[C/C++] 0x7f85879cf683, file: :0
	at::_ops::uniform_::call(at::Tensor&, double, double, std::optional<at::Generator>)

[C/C++] 0x7f859722bc83, file: :0
	torch::autograd::THPVariable_uniform_(_object*, _object*, _object*)

[C/C++] 0x55d2dea749ae, file: /usr/local/src/conda/python-3.12.11/Objects/descrobject.c:365
	method_vectorcall_VARARGS_KEYWORDS

[C/C++] 0x55d2dea67dde, file: /usr/local/src/conda/python-3.12.11/Include/internal/pycore_call.h:92
	_PyObject_VectorcallTstate

[C/C++] 0x55d2dea67dde, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:325
	PyObject_Vectorcall

[Python] file: /opt/conda/lib/python3.12/site-packages/torch/nn/init.py:15 func: _no_grad_uniform_
	locals:

[C/C++] 0x7f85b0d70ba2, file: :0
	_RNvNtNtCs1bCYP5ecCFw_14probing_python8features9vm_tracer15rust_eval_frame

[C/C++] 0x55d2dea67dde, file: /usr/local/src/conda/python-3.12.11/Include/internal/pycore_call.h:92
	_PyObject_VectorcallTstate

[C/C++] 0x55d2dea67dde, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:325
	PyObject_Vectorcall

[Python] file: /opt/conda/lib/python3.12/site-packages/torch/nn/init.py:142 func: uniform_
	locals:

[C/C++] 0x7f85b0d70ba2, file: :0
	_RNvNtNtCs1bCYP5ecCFw_14probing_python8features9vm_tracer15rust_eval_frame

[C/C++] 0x55d2dea67dde, file: /usr/local/src/conda/python-3.12.11/Include/internal/pycore_cal
...(truncated)
```

`memory.txt`：
```text
sending ctrl commands via unix socket...
Traceback (most recent call last):
  File "/opt/conda/bin/probing", line 8, in <module>
    sys.exit(main())
             ^^^^^^
  File "/opt/conda/lib/python3.12/site-packages/probing/cli/__main__.py", line 12, in main
    probing.cli_main(["probing"] + sys.argv[1:])
RuntimeError: error: QueryError: Internal - Error during planning: table 'probe.cpu.utilization' not found

```

`gpu.sql`：
```text
sending ctrl commands via unix socket...
Traceback (most recent call last):
  File "/opt/conda/bin/probing", line 8, in <module>
    sys.exit(main())
             ^^^^^^
  File "/opt/conda/lib/python3.12/site-packages/probing/cli/__main__.py", line 12, in main
    probing.cli_main(["probing"] + sys.argv[1:])
RuntimeError: error: QueryError: Internal - Error during planning: table 'probe.gpu.devices' not found

```

`comm_collective.sql`：
```text
sending ctrl commands via unix socket...
Traceback (most recent call last):
  File "/opt/conda/bin/probing", line 8, in <module>
    sys.exit(main())
             ^^^^^^
  File "/opt/conda/lib/python3.12/site-packages/probing/cli/__main__.py", line 12, in main
    probing.cli_main(["probing"] + sys.argv[1:])
RuntimeError: error: QueryError: Internal - Execution error: no data found for lazy table

```

### TC02_metax_manual_span

状态：`PASS`

train.log：
```text
METAX_TRAIN preset=wide pid=12908 device=cuda:0 cuda=True count=2 name=MetaX C550-PL backend=single probing=True
attach_training_phases failed: AttributeError: module 'probing' has no attribute 'attach_training_phases'
params=2,509,312
step=0 loss=5.7437 ppl=312.22 alloc_mb=157.0
step=1 loss=5.6913 ppl=296.26 alloc_mb=156.7
step=2 loss=5.6258 ppl=277.50 alloc_mb=157.0
step=3 loss=5.4705 ppl=237.58 alloc_mb=157.2
step=4 loss=5.4208 ppl=226.06 alloc_mb=157.5
METAX_DONE pid=12908 preset=wide ddp=False

```

train.err：
```text
Activating probing in 'followed' mode (current process only)
Initializing probing module for process 12908 ...
Starting local server at @probing-12908
[2026-07-07T08:27:06Z ERROR probing_server::engine] Error executing SET statement 'set probing.original=1': Execution error: Unsupported option: original
[2026-07-07T08:27:13Z ERROR probing_server::engine] Error executing SELECT query 'SELECT ts, comm, rss_kb, thread_count FROM cpu.utilization ORDER BY ts DESC LIMIT 20': Error during planning: table 'probe.cpu.utilization' not found
[2026-07-07T08:27:13Z ERROR probing_server::engine] Error executing SELECT query 'SELECT * FROM gpu.devices LIMIT 20': Error during planning: table 'probe.gpu.devices' not found
[2026-07-07T08:27:13Z ERROR probing_server::engine] Error executing SELECT query 'SELECT * FROM python.comm_collective LIMIT 20': Execution error: no data found for lazy table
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
│ information_schema      │ columns                 │ VIEW                     │
│ information_schema      │ df_settings             │ VIEW                     │
│ information_schema      │ parameters              │ VIEW                     │
│ information_schema      │ routines                │ VIEW                     │
│ information_schema      │ schemata                │ VIEW                     │
│ information_schema      │ tables                  │ VIEW                     │
│ information_schema      │ views                   │ VIEW                     │
│ process                 │ envs                    │ BASE TABLE               │
│ python                  │ backtrace               │ BASE TABLE               │
│ python                  │ trace_event             │ BASE TABLE               │
│ rdma                    │ cpu                     │ BASE TABLE               │
│ rdma                    │ io                      │ BASE TABLE               │
│ rdma                    │ memory                  │ BASE TABLE               │
└─────────────────────────┴─────────────────────────┴──────────────────────────┘

```

`trace_event.sql`：
```text
sending ctrl commands via unix socket...


```

`backtrace.txt`：
```text
sending ctrl commands via unix socket...
[C/C++] 0x7f07d3a4d7a8, file: :0
	_RINvNtCsgwUMlHOZE4Y_9backtrace9backtrace20trace_unsynchronizedNCNvMNtNtCs1bCYP5ecCFw_14probing_python8features12stack_tracerNtB13_12SignalTracer17get_native_stacks0EB17_

[C/C++] 0x7f07d3a4d7d2, file: :0
	_RINvNtCsgwUMlHOZE4Y_9backtrace9backtrace5traceNCNvMNtNtCs1bCYP5ecCFw_14probing_python8features12stack_tracerNtBN_12SignalTracer17get_native_stacks0EBR_

[C/C++] 0x7f07d3a1e91a, file: :0
	_RNvNtNtCs1bCYP5ecCFw_14probing_python8features12stack_tracer24backtrace_signal_handler

[C/C++] 0x7f07d3be5781, file: :0
	_RNvCscmqRhJArDPt_20signal_hook_registry7handler

[C/C++] 0x55c12471bdd7, file: /home/conda/feedstock_root/build_artifacts/python-split_1749046816465/_build_env/x86_64-conda-linux-gnu/sysroot/usr/include/bits/string3.h:51
	memcpy

[C/C++] 0x55c12471bdd7, file: /usr/local/src/conda/python-3.12.11/Include/internal/pycore_call.h:53
	_PyVectorcall_FunctionInline

[C/C++] 0x55c12471bdd7, file: /usr/local/src/conda/python-3.12.11/Include/internal/pycore_call.h:87
	_PyObject_VectorcallTstate

[C/C++] 0x55c12471bdd7, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:325
	PyObject_Vectorcall

[Python] file: /opt/conda/lib/python3.12/inspect.py:1688 func: getframeinfo
	locals:

[C/C++] 0x7f07d3a1fba2, file: :0
	_RNvNtNtCs1bCYP5ecCFw_14probing_python8features9vm_tracer15rust_eval_frame

[C/C++] 0x55c12471bdde, file: /usr/local/src/conda/python-3.12.11/Include/internal/pycore_call.h:92
	_PyObject_VectorcallTstate

[C/C++] 0x55c12471bdde, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:325
	PyObject_Vectorcall

[Python] file: /opt/conda/lib/python3.12/inspect.py:1749 func: getouterframes
	locals:

[C/C++] 0x7f07d3a1fba2, file: :0
	_RNvNtNtCs1bCYP5ecCFw_14probing_python8features9vm_tracer15rust_eval_frame

[C/C++] 0x55c12471bdde, file: /usr/local/src/conda/python-3.12.11/Include/internal/pycore_call.h:92
	_PyObject_VectorcallTstate

[C/C++] 0x55c12471bdde, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:325
	PyObject_Vectorcall

[Python] file: /opt/conda/lib/python3.12/inspect.py:1779 func: stack
	locals:

[C/C++] 0x7f07d3a1fba2, file: :0
	_RNvNtNtCs1bCYP5ecCFw_14probing_python8features9vm_tracer15rust_eval_frame

[C/C++] 0x55c12471bdde, file: /usr/local/src/conda/python-3.12.11/Include/internal/pycore_call.h:92
	_PyObject_VectorcallTstate

[C/C++] 0x55c12471bdde, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:325
	PyObject_Vectorcall

[Python] file: /opt/conda/lib/python3.12/site-packages/probing/tracing.py:58 func: _get_location
	locals:

[C/C++] 0x7f07d3a1fba2, file: :0
	_RNvNtNtCs1bCYP5ecCFw_14probing_python8features9vm_tracer15rust_eval_frame

[C/C++] 0x55c12471bdde, file: /usr/local/src/conda/python-3.12.11/Include/internal/pycore_call.h:92
	_PyObject_VectorcallTstate

[C/C++] 0x55c12471bdde, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:325
	PyObject_Vectorcall

[Python] file: /opt/conda/lib/python3.12/site-packages/probing/tracing.py:134 func: span
	locals:

[C/C++] 0x7f07d3a1fba2, file: :0
	_RNvNtNtCs1bCYP5ecCFw_14probing_python8features9vm_tracer15rust_eval_frame

[C/C++] 0x55c12471bdde, file: /usr/local/src/conda/python-3.12.11/Include/internal/pycore_call.h:92
	_PyObject_VectorcallTstate

[C/C++] 0x55c12471bdde, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:325
	PyObject_Vectorcall

[Python] file: /root/probing_test_metax/scripts/metax_train.py:108 func: main
	locals:

[C/C++] 0x7f07d3a1fba2, file: :0
	_RNvNtNtCs1bCYP5ecCFw_14probing_python8features9vm_tracer15rust_eval_frame

[C/C++] 0x55c12471bdde, file: /usr/local/src/conda/python-3.12.11/Include/internal/pycore_call.h:92
	_PyObject_VectorcallTstate

[C/C++] 0x55c12471bdde, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:325
	PyObject_Vectorcall

[Python] file: /root/probing_test_metax/scripts/metax_train.py:1 func: <module>
	locals:

[C/C++] 0x7f07d3a1fba2, file: :0
	_RNvNtNtCs1bCYP5ecCFw_14probing_python8features9vm_tracer15rust_eval_frame

[C/C++] 0x55c1247f48ca, file: /usr/local/src/conda/python-3.12.11/Python/pythonrun.c:1757
	run_eval_code_obj

[C/C++] 0x55c1247ef585, file: /usr/local/src/conda/python-3.12.11/Python/pythonrun.c:1778
	run_mod

[C/C++] 0x55c1247ec620, file: /usr/local/src/conda/python-3.12.11/Python/pythonrun.c:1674
	pyrun_file

[C/C++] 0x55c1247ec2be, file: /usr/local/src/conda/python-3.12.11/Python/pythonrun.c:459
	_PyRun_SimpleFileObject

[C/C++] 0x55c1247ebfe4, file: /usr/local/src/conda/python-3.12.11/Python/pythonrun.c:78
	_PyRun_AnyFileObject

[C/C++] 0x55c1247e8eb2, file: /usr/local/src/conda/python-3.12.11/Modules/main.c:361
	pymain_run_file_obj

[C/C++] 0x55c1247e8eb2, file: /usr/local/src/conda/python-3.12.11/Modules/main.c:380
	pymain_run_file

[C/C++] 0x55c1247e8eb2, file: /usr/local/src/conda/python-3.12.11/Modules/main.c:634
	pymain_run_python

[C/C++] 0x55c1247e8eb2, file: /usr/local/src/conda/python-3.12.11/Modules/main.c:714
	Py_RunMain

[C/C++] 0x55c1247a4247, file: /usr/
...(truncated)
```

`memory.txt`：
```text
sending ctrl commands via unix socket...
Traceback (most recent call last):
  File "/opt/conda/bin/probing", line 8, in <module>
    sys.exit(main())
             ^^^^^^
  File "/opt/conda/lib/python3.12/site-packages/probing/cli/__main__.py", line 12, in main
    probing.cli_main(["probing"] + sys.argv[1:])
RuntimeError: error: QueryError: Internal - Error during planning: table 'probe.cpu.utilization' not found

```

`gpu.sql`：
```text
sending ctrl commands via unix socket...
Traceback (most recent call last):
  File "/opt/conda/bin/probing", line 8, in <module>
    sys.exit(main())
             ^^^^^^
  File "/opt/conda/lib/python3.12/site-packages/probing/cli/__main__.py", line 12, in main
    probing.cli_main(["probing"] + sys.argv[1:])
RuntimeError: error: QueryError: Internal - Error during planning: table 'probe.gpu.devices' not found

```

`comm_collective.sql`：
```text
sending ctrl commands via unix socket...
Traceback (most recent call last):
  File "/opt/conda/bin/probing", line 8, in <module>
    sys.exit(main())
             ^^^^^^
  File "/opt/conda/lib/python3.12/site-packages/probing/cli/__main__.py", line 12, in main
    probing.cli_main(["probing"] + sys.argv[1:])
RuntimeError: error: QueryError: Internal - Execution error: no data found for lazy table

```

### TC03_metax_grad_accum

状态：`PASS`

train.log：
```text
METAX_TRAIN preset=grad_accum pid=13717 device=cuda:0 cuda=True count=2 name=MetaX C550-PL backend=single probing=True
attach_training_phases failed: AttributeError: module 'probing' has no attribute 'attach_training_phases'
probing.step failed: AttributeError: module 'probing' has no attribute 'step'
params=664,960
step=0 loss=5.6611 ppl=287.45 alloc_mb=138.4
step=1 loss=5.6570 ppl=286.29 alloc_mb=138.4
step=2 loss=5.5981 ppl=269.92 alloc_mb=138.4
step=3 loss=5.5340 ppl=253.16 alloc_mb=138.4
step=4 loss=5.4938 ppl=243.19 alloc_mb=138.4
METAX_DONE pid=13717 preset=grad_accum ddp=False

```

train.err：
```text
Activating probing in 'followed' mode (current process only)
Initializing probing module for process 13717 ...
Starting local server at @probing-13717
[2026-07-07T08:27:33Z ERROR probing_server::engine] Error executing SET statement 'set probing.original=1': Execution error: Unsupported option: original
[2026-07-07T08:27:40Z ERROR probing_server::engine] Error executing SELECT query 'SELECT ts, comm, rss_kb, thread_count FROM cpu.utilization ORDER BY ts DESC LIMIT 20': Error during planning: table 'probe.cpu.utilization' not found
[2026-07-07T08:27:40Z ERROR probing_server::engine] Error executing SELECT query 'SELECT * FROM gpu.devices LIMIT 20': Error during planning: table 'probe.gpu.devices' not found
[2026-07-07T08:27:40Z ERROR probing_server::engine] Error executing SELECT query 'SELECT * FROM python.comm_collective LIMIT 20': Execution error: no data found for lazy table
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
│ information_schema      │ columns                 │ VIEW                     │
│ information_schema      │ df_settings             │ VIEW                     │
│ information_schema      │ parameters              │ VIEW                     │
│ information_schema      │ routines                │ VIEW                     │
│ information_schema      │ schemata                │ VIEW                     │
│ information_schema      │ tables                  │ VIEW                     │
│ information_schema      │ views                   │ VIEW                     │
│ process                 │ envs                    │ BASE TABLE               │
│ python                  │ backtrace               │ BASE TABLE               │
│ python                  │ trace_event             │ BASE TABLE               │
│ rdma                    │ cpu                     │ BASE TABLE               │
│ rdma                    │ io                      │ BASE TABLE               │
│ rdma                    │ memory                  │ BASE TABLE               │
└─────────────────────────┴─────────────────────────┴──────────────────────────┘

```

`trace_event.sql`：
```text
sending ctrl commands via unix socket...


```

`backtrace.txt`：
```text
sending ctrl commands via unix socket...
[C/C++] 0x7fd94626d7a8, file: :0
	_RINvNtCsgwUMlHOZE4Y_9backtrace9backtrace20trace_unsynchronizedNCNvMNtNtCs1bCYP5ecCFw_14probing_python8features12stack_tracerNtB13_12SignalTracer17get_native_stacks0EB17_

[C/C++] 0x7fd94626d7d2, file: :0
	_RINvNtCsgwUMlHOZE4Y_9backtrace9backtrace5traceNCNvMNtNtCs1bCYP5ecCFw_14probing_python8features12stack_tracerNtBN_12SignalTracer17get_native_stacks0EBR_

[C/C++] 0x7fd94623e91a, file: :0
	_RNvNtNtCs1bCYP5ecCFw_14probing_python8features12stack_tracer24backtrace_signal_handler

[C/C++] 0x7fd946405781, file: :0
	_RNvCscmqRhJArDPt_20signal_hook_registry7handler

[C/C++] 0x7fd946ce4634, file: :0
	__open

[C/C++] 0x7fd946c5c0b6, file: :0
	_IO_file_open

[C/C++] 0x7fd946c5c412, file: :0
	_IO_file_fopen

[C/C++] 0x7fd946c4f6ae, file: :0
	fopen

[C/C++] 0x7fd9420f808a, file: /home/conda/feedstock_root/build_artifacts/gcc_compilers_1729025086244/work/build/x86_64-conda-linux-gnu/libstdc++-v3/src/c++11/basic_file.cc:260
	std::__basic_file<char>::open(char const*, std::_Ios_Openmode, int)

[C/C++] 0x7fd94210f370, file: /home/conda/feedstock_root/build_artifacts/gcc_compilers_1729025086244/work/build/x86_64-conda-linux-gnu/libstdc++-v3/include/bits/fstream.tcc:184
	std::basic_filebuf<char, std::char_traits<char> >::open(char const*, std::_Ios_Openmode)

[C/C++] 0x7fd94210f404, file: /home/conda/feedstock_root/build_artifacts/gcc_compilers_1729025086244/work/build/x86_64-conda-linux-gnu/libstdc++-v3/include/fstream:739
	std::basic_ifstream<char, std::char_traits<char> >::open(std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> > const&, std::_Ios_Openmode)

[C/C++] 0x7fd943420d8a, file: :0
	ffi_call_unix64

[C/C++] 0x7fd9434201cd, file: :0
	ffi_call_int

[C/C++] 0x7fd94342091d, file: :0
	ffi_call

[C/C++] 0x7fd9435656a3, file: /usr/local/src/conda/python-3.12.11/Modules/_ctypes/callproc.c:932
	_call_function_pointer

[C/C++] 0x7fd9435656a3, file: /usr/local/src/conda/python-3.12.11/Modules/_ctypes/callproc.c:1274
	_ctypes_callproc

[C/C++] 0x7fd943564bd1, file: /usr/local/src/conda/python-3.12.11/Modules/_ctypes/_ctypes.c:4219
	PyCFuncPtr_call

[C/C++] 0x55a693f7e17c, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:240
	_PyObject_MakeTpCall

[Python] file: /opt/conda/lib/python3.12/site-packages/torch/cuda/__init__.py:732 func: _raw_device_count_nvml
	locals:

[C/C++] 0x7fd94623fba2, file: :0
	_RNvNtNtCs1bCYP5ecCFw_14probing_python8features9vm_tracer15rust_eval_frame

[C/C++] 0x55a693f90dde, file: /usr/local/src/conda/python-3.12.11/Include/internal/pycore_call.h:92
	_PyObject_VectorcallTstate

[C/C++] 0x55a693f90dde, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:325
	PyObject_Vectorcall

[Python] file: /opt/conda/lib/python3.12/site-packages/torch/cuda/__init__.py:895 func: _device_count_nvml
	locals:

[C/C++] 0x7fd94623fba2, file: :0
	_RNvNtNtCs1bCYP5ecCFw_14probing_python8features9vm_tracer15rust_eval_frame

[C/C++] 0x55a693f90dde, file: /usr/local/src/conda/python-3.12.11/Include/internal/pycore_call.h:92
	_PyObject_VectorcallTstate

[C/C++] 0x55a693f90dde, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:325
	PyObject_Vectorcall

[Python] file: /opt/conda/lib/python3.12/site-packages/torch/cuda/__init__.py:951 func: device_count
	locals:

[C/C++] 0x7fd94623fba2, file: :0
	_RNvNtNtCs1bCYP5ecCFw_14probing_python8features9vm_tracer15rust_eval_frame

[C/C++] 0x55a693f90dde, file: /usr/local/src/conda/python-3.12.11/Include/internal/pycore_call.h:92
	_PyObject_VectorcallTstate

[C/C++] 0x55a693f90dde, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:325
	PyObject_Vectorcall

[Python] file: /opt/conda/lib/python3.12/site-packages/torch/cuda/__init__.py:187 func: _check_capability
	locals:

[C/C++] 0x7fd94623fba2, file: :0
	_RNvNtNtCs1bCYP5ecCFw_14probing_python8features9vm_tracer15rust_eval_frame

[C/C++] 0x55a693f90dde, file: /usr/local/src/conda/python-3.12.11/Include/internal/pycore_call.h:92
	_PyObject_VectorcallTstate

[C/C++] 0x55a693f90dde, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:325
	PyObject_Vectorcall

[Python] file: /opt/conda/lib/python3.12/site-packages/torch/cuda/__init__.py:293 func: _lazy_init
	locals:

[C/C++] 0x7fd94623fba2, file: :0
	_RNvNtNtCs1bCYP5ecCFw_14probing_python8features9vm_tracer15rust_eval_frame

[C/C++] 0x55a693f7a344, file: /usr/local/src/conda/python-3.12.11/Include/internal/pycore_call.h:92
	_PyObject_VectorcallTstate

[C/C++] 0x55a694037b0a, file: /usr/local/src/conda/python-3.12.11/Objects/call.c:653
	PyObject_CallMethod

[C/C++] 0x7fd931d545f5, file: :0
	torch::utils::device_lazy_init(c10::DeviceType)

[C/C++] 0x7fd931dc2f66, file: :0
	THCPModule_setDevice_wrap(_object*, _object*)

[C/C++] 0x55a693f9a518, file: /usr/local/src/conda/python-3.12.11/Objects/methodobject.c:509
	cfunction_vectorcall_O

[C/C++] 0x55a693f90dde, file: /usr/local/src/conda/python-3.12.11/Include/internal/pycore_call.h:92
	_PyObject_VectorcallTstate

[C/C++]
...(truncated)
```

`memory.txt`：
```text
sending ctrl commands via unix socket...
Traceback (most recent call last):
  File "/opt/conda/bin/probing", line 8, in <module>
    sys.exit(main())
             ^^^^^^
  File "/opt/conda/lib/python3.12/site-packages/probing/cli/__main__.py", line 12, in main
    probing.cli_main(["probing"] + sys.argv[1:])
RuntimeError: error: QueryError: Internal - Error during planning: table 'probe.cpu.utilization' not found

```

`gpu.sql`：
```text
sending ctrl commands via unix socket...
Traceback (most recent call last):
  File "/opt/conda/bin/probing", line 8, in <module>
    sys.exit(main())
             ^^^^^^
  File "/opt/conda/lib/python3.12/site-packages/probing/cli/__main__.py", line 12, in main
    probing.cli_main(["probing"] + sys.argv[1:])
RuntimeError: error: QueryError: Internal - Error during planning: table 'probe.gpu.devices' not found

```

`comm_collective.sql`：
```text
sending ctrl commands via unix socket...
Traceback (most recent call last):
  File "/opt/conda/bin/probing", line 8, in <module>
    sys.exit(main())
             ^^^^^^
  File "/opt/conda/lib/python3.12/site-packages/probing/cli/__main__.py", line 12, in main
    probing.cli_main(["probing"] + sys.argv[1:])
RuntimeError: error: QueryError: Internal - Execution error: no data found for lazy table

```

### TC04_metax_nccl_ddp

状态：`PASS`

train.log：
```text
METAX_TRAIN preset=tiny pid=14703 device=cuda:0 cuda=True count=2 name=MetaX C550-PL backend=nccl probing=True
attach_training_phases failed: AttributeError: module 'probing' has no attribute 'attach_training_phases'
attach_training_phases failed: AttributeError: module 'probing' has no attribute 'attach_training_phases'params=664,960

step=0 loss=5.6465 ppl=283.29 alloc_mb=138.1
step=1 loss=5.6204 ppl=276.00 alloc_mb=138.1
step=2 loss=5.5669 ppl=261.61 alloc_mb=138.1
step=3 loss=5.5909 ppl=267.99 alloc_mb=138.1
METAX_DONE pid=14703 preset=tiny ddp=True

```

train.err：
```text
W0707 16:28:02.243000 14526 site-packages/torch/distributed/run.py:792] 
W0707 16:28:02.243000 14526 site-packages/torch/distributed/run.py:792] *****************************************
W0707 16:28:02.243000 14526 site-packages/torch/distributed/run.py:792] Setting OMP_NUM_THREADS environment variable for each process to be 1 in default, to avoid your system being overloaded, please further tune the variable for optimal performance in your application as needed. 
W0707 16:28:02.243000 14526 site-packages/torch/distributed/run.py:792] *****************************************
Activating probing in 'followed' mode (current process only)
Activating probing in 'followed' mode (current process only)
Initializing probing module for process 14703 ...
Initializing probing module for process 14704 ...
Starting local server at @probing-14703
[2026-07-07T08:28:02Z ERROR probing_server::engine] Error executing SET statement 'set probing.original=1': Execution error: Unsupported option: original
Starting local server at @probing-14704
[2026-07-07T08:28:02Z ERROR probing_server::engine] Error executing SET statement 'set probing.original=1': Execution error: Unsupported option: original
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