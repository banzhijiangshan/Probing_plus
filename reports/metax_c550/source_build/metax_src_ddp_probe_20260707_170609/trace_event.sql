sending ctrl commands via unix socket...
┌───────────────┬───────────┬─────────────┬─────────────────┬──────────────────┐
│ name          │ phase     │ record_type │ attributes      │ event_attributes │
├───────────────┼───────────┼─────────────┼─────────────────┼──────────────────┤
│ train.metrics │           │ event       │                 │ {"step": 1, "los │
│               │           │             │                 │ s": 5.7095, "ppl │
│               │           │             │                 │ ": 301.72, "pres │
│               │           │             │                 │ et": "tiny"}     │
│               │           │ span_end    │                 │                  │
│               │           │ span_end    │                 │                  │
│ optimizer     │ optimizer │ span_start  │ {"source": "pha │                  │
│               │           │             │ se_hook", "micr │                  │
│               │           │             │ o_step": 1, "lo │                  │
│               │           │             │ cal_step": 1, " │                  │
│               │           │             │ global_step": 1 │                  │
│               │           │             │ , "micro_batche │                  │
│               │           │             │ s": 1, "rank":  │                  │
│               │           │             │ 0, "world_size" │                  │
│               │           │             │ : 2}            │                  │
│               │           │ span_end    │                 │                  │
│ backward      │ backward  │ span_start  │ {"source": "pha │                  │
│               │           │             │ se_hook", "micr │                  │
│               │           │             │ o_step": 0, "lo │                  │
│               │           │             │ cal_step": 0, " │                  │
│               │           │             │ global_step": 0 │                  │
│               │           │             │ , "micro_batche │                  │
│               │           │             │ s": 1, "rank":  │                  │
│               │           │             │ 0, "world_size" │                  │
│               │           │             │ : 2}            │                  │
│               │           │ span_end    │                 │                  │
│ train.step    │           │ span_start  │ {"micro_step":  │                  │
│               │           │             │ 1, "local_step" │                  │
│               │           │             │ : 1, "global_st │                  │
│               │           │             │ ep": 1, "micro_ │                  │
│               │           │             │ batches": 1, "r │                  │
│               │           │             │ ank": 0, "world │                  │
│               │           │             │ _size": 2, "acc │                  │
│               │           │             │ um_index": 0, " │                  │
│               │           │             │ logical_step_pe │                  │
│               │           │             │ nding": 1, "sou │                  │
│               │           │             │ rce": "phase_ho │                  │
│               │           │             │ ok"}            │                  │
│ forward       │ forward   │ span_start  │ {"source": "pha │                  │
│               │           │             │ se_hook", "micr │                  │
│               │           │             │ o_step": 1, "lo │                  │
│               │           │             │ cal_step": 1, " │                  │
│               │           │             │ global_step": 1 │                  │
│               │           │             │ , "micro_batche │                  │
│               │           │             │ s": 1, "rank":  │                  │
│               │           │             │ 0, "world_size" │                  │
│               │           │             │ : 2}            │                  │
│ train.metrics │           │ event       │                 │ {"step": 0, "los │
│               │           │             │                 │ s": 5.7423, "ppl │
│               │           │             │                 │ ": 311.79, "pres │
│               │           │             │                 │ et": "tiny"}     │
│               │           │ span_end    │                 │                  │
│               │           │ span_end    │                 │                  │
│ optimizer     │ optimizer │ span_start  │ {"source": "pha │                  │
│               │           │             │ se_hook", "micr │                  │
│               │           │             │ o_step": 0, "lo │                  │
│               │           │             │ cal_step": 0, " │                  │
│               │           │             │ global_step": 0 │                  │
│               │           │             │ , "micro_batche │                  │
│               │           │             │ s": 1, "rank":  │                  │
│               │           │             │ 0, "world_size" │                  │
│               │           │             │ : 2}            │                  │
│               │           │ span_end    │                 │                  │
│ backward      │ backward  │ span_start  │ {"source": "pha │                  │
│               │           │             │ se_hook", "micr │                  │
│               │           │             │ o_step": 0, "lo │                  │
│               │           │             │ cal_step": 0, " │                  │
│               │           │             │ global_step": 0 │                  │
│               │           │             │ , "micro_batche │                  │
│               │           │             │ s": 1, "rank":  │                  │
│               │           │             │ 0, "world_size" │                  │
│               │           │             │ : 2}            │                  │
│               │           │ span_end    │                 │                  │
│ train.step    │           │ span_start  │ {"micro_step":  │                  │
│               │           │             │ 0, "local_step" │                  │
│               │           │             │ : 0, "global_st │                  │
│               │           │             │ ep": 0, "micro_ │                  │
│               │           │             │ batches": 1, "r │                  │
│               │           │             │ ank": 0, "world │                  │
│               │           │             │ _size": 2, "acc │                  │
│               │           │             │ um_index": 0, " │                  │
│               │           │             │ logical_step_pe │                  │
│               │           │             │ nding": 0, "sou │                  │
│               │           │             │ rce": "phase_ho │                  │
│               │           │             │ ok"}            │                  │
│ forward       │ forward   │ span_start  │ {"source": "pha │                  │
│               │           │             │ se_hook", "micr │                  │
│               │           │             │ o_step": 0, "lo │                  │
│               │           │             │ cal_step": 0, " │                  │
│               │           │             │ global_step": 0 │                  │
│               │           │             │ , "micro_batche │                  │
│               │           │             │ s": 1, "rank":  │                  │
│               │           │             │ 0, "world_size" │                  │
│               │           │             │ : 2}            │                  │
│ train-loop    │           │ span_start  │ {"source": "man │                  │
│               │           │             │ ual", "micro_st │                  │
│               │           │             │ ep": 0, "local_ │                  │
│               │           │             │ step": 0, "glob │                  │
│               │           │             │ al_step": 0, "m │                  │
│               │           │             │ icro_batches":  │                  │
│               │           │             │ 1, "rank": 0, " │                  │
│               │           │             │ world_size": 2} │                  │
│               │           │ span_end    │                 │                  │
│ model-init    │           │ span_start  │ {"source": "man │                  │
│               │           │             │ ual", "micro_st │                  │
│               │           │             │ ep": 0, "local_ │                  │
│               │           │             │ step": 0, "glob │                  │
│               │           │             │ al_step": 0, "m │                  │
│               │           │             │ icro_batches":  │                  │
│               │           │             │ 1, "rank": 0, " │                  │
│               │           │             │ world_size": 2} │                  │
└───────────────┴───────────┴─────────────┴─────────────────┴──────────────────┘
