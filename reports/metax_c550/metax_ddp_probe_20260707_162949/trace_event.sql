sending ctrl commands via unix socket...
┌───────────────┬─────────────┬──────┬────────────┬────────────────────────────┐
│ name          │ record_type │ kind │ attributes │ event_attributes           │
├───────────────┼─────────────┼──────┼────────────┼────────────────────────────┤
│ train.metrics │ event       │      │            │ {"step": 4, "loss": 5.5392 │
│               │             │      │            │ , "ppl": 254.49, "preset": │
│               │             │      │            │  "tiny"}                   │
│ train.metrics │ event       │      │            │ {"step": 3, "loss": 5.6426 │
│               │             │      │            │ , "ppl": 282.2, "preset":  │
│               │             │      │            │ "tiny"}                    │
│ train.metrics │ event       │      │            │ {"step": 2, "loss": 5.6079 │
│               │             │      │            │ , "ppl": 272.57, "preset": │
│               │             │      │            │  "tiny"}                   │
│ train.metrics │ event       │      │            │ {"step": 1, "loss": 5.6624 │
│               │             │      │            │ , "ppl": 287.83, "preset": │
│               │             │      │            │  "tiny"}                   │
│ train.metrics │ event       │      │            │ {"step": 0, "loss": 5.6986 │
│               │             │      │            │ , "ppl": 298.46, "preset": │
│               │             │      │            │  "tiny"}                   │
│ train-loop    │ span_start  │      │            │                            │
│               │ span_end    │      │            │                            │
│ model-init    │ span_start  │      │            │                            │
└───────────────┴─────────────┴──────┴────────────┴────────────────────────────┘
