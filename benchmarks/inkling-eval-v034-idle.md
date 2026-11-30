# nanoattention Eval & Perf Report (`nano 0.3.3`)

- **Checkpoint:** `thinkingmachines--Inkling-2-Mini` (`model_type=inkling2_loop`)
- **Draft:** `inkling-2-mini-dflash2` · **Mode:** `both` · **Knobs:** `src/mega/presets/inkling.json`
- **Suites:** `core` · **Repeats:** `2` · **Timestamp:** `2026-11-29T18:54:24Z`

## Config Summary

| Config | Pass | Quality | Coherent | Parity | Leaks | Prefill (`tok/s`) | Coherent Decode (`tok/s`) | All Decode (`tok/s`) | Short (`tok/s`) | 4K+ (`tok/s`) | `mean_step` | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **`3p_off`** | 6/6 | 100.0% | 6/6 | 6/6 | 0 | 1231.0 | **152.21** | 152.21 | 159.51 | 129.78 | 4.63 | 2.58× |
| **`3p_hidden`** | 6/6 | 100.0% | 6/6 | 6/6 | 0 | 1231.5 | **144.98** | 144.98 | 157.88 | 119.04 | 4.35 | 2.48× |

## Per-Task Breakdown

| Config | Task | In / Out | Pass | Coherence | Parity | Base (`tok/s`) | Decode (`tok/s`) | Speedup | `mean_step` | Reason |
| :--- | :--- | ---: | :---: | :--- | :---: | ---: | ---: | :---: | :---: | :--- |
| `3p_off` | `coding_merge_intervals` | 169 / 372 | PASS | clean | PASS | 59.82 | 132.97 | 2.22× | 3.96 | all_7_tests_passed |
| `3p_off` | `coding_binary_search` | 180 / 687 | PASS | clean | PASS | 59.31 | 162.09 | 2.73× | 5.05 | all_tests_and_log_reads_passed |
| `3p_off` | `math_mod7` | 121 / 605 | PASS | clean | PASS | 59.56 | 150.93 | 2.53× | 4.48 | exact_mod7_roots |
| `3p_off` | `math_batches` | 129 / 395 | PASS | clean | PASS | 59.80 | 182.89 | 3.06× | 5.72 | exact_batches_20_44_34 |
| `3p_off` | `json_extract` | 162 / 232 | PASS | clean | PASS | 59.90 | 200.55 | 3.35× | 6.63 | exact_json_match |
| `3p_off` | `code_4k` | 3990 / 607 | PASS | clean | PASS | 57.02 | 129.78 | 2.28× | 3.87 | exact_code_4k_answer |
| `3p_hidden` | `coding_merge_intervals` | 169 / 477 | PASS | clean | PASS | 58.69 | 134.44 | 2.29× | 3.91 | all_7_tests_passed |
| `3p_hidden` | `coding_binary_search` | 180 / 419 | PASS | clean | PASS | 58.15 | 165.40 | 2.84× | 5.17 | all_tests_and_log_reads_passed |
| `3p_hidden` | `math_mod7` | 121 / 630 | PASS | clean | PASS | 59.42 | 153.89 | 2.59× | 4.60 | exact_mod7_roots |
| `3p_hidden` | `math_batches` | 129 / 328 | PASS | clean | PASS | 59.82 | 171.11 | 2.86× | 5.29 | exact_batches_20_44_34 |
| `3p_hidden` | `json_extract` | 162 / 227 | PASS | clean | PASS | 59.84 | 208.38 | 3.48× | 6.88 | exact_json_match |
| `3p_hidden` | `code_4k` | 3990 / 780 | PASS | clean | PASS | 57.00 | 119.04 | 2.09× | 3.51 | exact_code_4k_answer |
