# nanoattention Eval & Perf Report (`nano 0.3.4`)

- **Checkpoint:** `thinkingmachines--Inkling-2-Mini` (`model_type=inkling2_loop`)
- **Draft:** `inkling-2-mini-dflash2` · **Mode:** `both` · **Knobs:** `src/mega/presets/inkling.json`
- **Suites:** `core` · **Repeats:** `2` · **Timestamp:** `2026-11-30T04:08:08Z`

## Config Summary

| Config | Pass | Quality | Coherent | Parity | Leaks | Prefill (`tok/s`) | Coherent Decode (`tok/s`) | All Decode (`tok/s`) | Short (`tok/s`) | 4K+ (`tok/s`) | `mean_step` | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **`3p_off`** | 6/6 | 100.0% | 6/6 | 6/6 | 0 | 1219.5 | **147.79** | 147.79 | 155.66 | 124.11 | 4.64 | 2.59× |
| **`3p_hidden`** | 6/6 | 100.0% | 6/6 | 6/6 | 0 | 1177.3 | **134.74** | 134.74 | 146.48 | 111.01 | 4.36 | 2.40× |

## Per-Task Breakdown

| Config | Task | In / Out | Pass | Coherence | Parity | Base (`tok/s`) | Decode (`tok/s`) | Speedup | `mean_step` | Reason |
| :--- | :--- | ---: | :---: | :--- | :---: | ---: | ---: | :---: | :---: | :--- |
| `3p_off` | `coding_merge_intervals` | 169 / 372 | PASS | clean | PASS | 56.92 | 133.05 | 2.34× | 3.96 | all_7_tests_passed |
| `3p_off` | `coding_binary_search` | 180 / 687 | PASS | clean | PASS | 56.44 | 157.95 | 2.80× | 5.05 | all_tests_and_log_reads_passed |
| `3p_off` | `math_mod7` | 121 / 605 | PASS | clean | PASS | 57.87 | 144.74 | 2.50× | 4.55 | exact_mod7_roots |
| `3p_off` | `math_batches` | 129 / 395 | PASS | clean | PASS | 58.47 | 179.66 | 3.07× | 5.72 | exact_batches_20_44_34 |
| `3p_off` | `json_extract` | 162 / 232 | PASS | clean | PASS | 58.52 | 194.49 | 3.32× | 6.63 | exact_json_match |
| `3p_off` | `code_4k` | 3990 / 607 | PASS | clean | PASS | 55.70 | 124.17 | 2.23× | 3.84 | exact_code_4k_answer |
| `3p_hidden` | `coding_merge_intervals` | 169 / 477 | PASS | clean | PASS | 57.33 | 124.40 | 2.17× | 3.91 | all_7_tests_passed |
| `3p_hidden` | `coding_binary_search` | 180 / 419 | PASS | clean | PASS | 57.53 | 153.66 | 2.67× | 5.17 | all_tests_and_log_reads_passed |
| `3p_hidden` | `math_mod7` | 121 / 630 | PASS | clean | PASS | 57.55 | 143.11 | 2.49× | 4.60 | exact_mod7_roots |
| `3p_hidden` | `math_batches` | 129 / 328 | PASS | clean | PASS | 54.83 | 158.11 | 2.88× | 5.29 | exact_batches_20_44_34 |
| `3p_hidden` | `json_extract` | 162 / 227 | PASS | clean | PASS | 57.28 | 194.34 | 3.39× | 6.88 | exact_json_match |
| `3p_hidden` | `code_4k` | 3990 / 780 | PASS | clean | PASS | 54.37 | 111.01 | 2.04× | 3.53 | exact_code_4k_answer |
