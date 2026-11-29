# nanoattention Eval & Perf Report (`nano 0.3.3`)

- **Checkpoint:** `thinkingmachines--Inkling-2-Mini` (`model_type=inkling2_loop`)
- **Draft:** `inkling-2-mini-dflash2` · **Mode:** `both` · **Knobs:** `src/mega/presets/inkling.json`
- **Suites:** `core` · **Repeats:** `2` · **Timestamp:** `2026-11-29T18:22:24Z`

## Config Summary

| Config | Pass | Quality | Coherent | Parity | Leaks | Prefill (`tok/s`) | Coherent Decode (`tok/s`) | All Decode (`tok/s`) | Short (`tok/s`) | 4K+ (`tok/s`) | `mean_step` | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **`3p_off`** | 6/6 | 100.0% | 6/6 | 6/6 | 0 | 1231.5 | **149.84** | 149.84 | 157.35 | 126.96 | 4.70 | 2.54× |
| **`3p_hidden`** | 6/6 | 100.0% | 6/6 | 6/6 | 0 | 1230.1 | **142.19** | 142.19 | 154.66 | 117.02 | 4.34 | 2.44× |

## Per-Task Breakdown

| Config | Task | In / Out | Pass | Coherence | Parity | Base (`tok/s`) | Decode (`tok/s`) | Speedup | `mean_step` | Reason |
| :--- | :--- | ---: | :---: | :--- | :---: | ---: | ---: | :---: | :---: | :--- |
| `3p_off` | `coding_merge_intervals` | 169 / 372 | PASS | clean | PASS | 59.83 | 130.84 | 2.19× | 4.18 | all_7_tests_passed |
| `3p_off` | `coding_binary_search` | 180 / 687 | PASS | clean | PASS | 59.35 | 159.61 | 2.69× | 5.09 | all_tests_and_log_reads_passed |
| `3p_off` | `math_mod7` | 121 / 605 | PASS | clean | PASS | 59.58 | 149.76 | 2.51× | 4.58 | exact_mod7_roots |
| `3p_off` | `math_batches` | 129 / 395 | PASS | clean | PASS | 59.63 | 179.56 | 3.01× | 5.72 | exact_batches_20_44_34 |
| `3p_off` | `json_extract` | 162 / 232 | PASS | clean | PASS | 59.92 | 197.94 | 3.30× | 6.63 | exact_json_match |
| `3p_off` | `code_4k` | 3990 / 607 | PASS | clean | PASS | 56.96 | 126.96 | 2.23× | 3.87 | exact_code_4k_answer |
| `3p_hidden` | `coding_merge_intervals` | 169 / 477 | PASS | clean | PASS | 58.42 | 130.89 | 2.24× | 3.85 | all_7_tests_passed |
| `3p_hidden` | `coding_binary_search` | 180 / 419 | PASS | clean | PASS | 57.77 | 161.79 | 2.80× | 5.17 | all_tests_and_log_reads_passed |
| `3p_hidden` | `math_mod7` | 121 / 630 | PASS | clean | PASS | 59.39 | 151.59 | 2.55× | 4.60 | exact_mod7_roots |
| `3p_hidden` | `math_batches` | 129 / 328 | PASS | clean | PASS | 59.69 | 167.37 | 2.80× | 5.29 | exact_batches_20_44_34 |
| `3p_hidden` | `json_extract` | 162 / 227 | PASS | clean | PASS | 59.82 | 205.42 | 3.43× | 6.88 | exact_json_match |
| `3p_hidden` | `code_4k` | 3990 / 780 | PASS | clean | PASS | 56.94 | 117.03 | 2.06× | 3.51 | exact_code_4k_answer |
