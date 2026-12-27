# Two-token prediction on two Mac Studios

[Install the optional oMLX fork](../../../integrations/README.md#tune-two-token-prediction) · [Request data](requests.csv) · [Memory checks](workers.csv) · [Recompute the tables](summarize.py) · [Prompt generator](../public-prefix/prompts.py)

At 65,536 input tokens, the baseline generated 60.70 tok/s and both shortcuts together generated 62.31 tok/s (+1.61 tok/s). Across all four settings, every coding prompt returned the expected fix. The long prompts spent most of their time processing input.

## Single-request speed

| Input | Baseline | Cache only | Reuse only | Both | Both vs baseline |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short mean | 67.85 | 69.04 | 68.97 | 69.36 | +2.2% |
| 8K | 58.09 | 67.06 | 66.60 | 67.33 | +15.9% |
| 16K | 64.78 | 65.66 | 66.03 | 66.60 | +2.8% |
| 32K | 64.36 | 65.55 | 65.96 | 66.46 | +3.3% |
| 64K | 60.70 | 62.24 | 61.67 | 62.31 | +2.7% |

**Client time to first streamed text or reasoning, in seconds**

| Input | Baseline | Cache only | Reuse only | Both |
| --- | ---: | ---: | ---: | ---: |
| 8K | 13.79 | 13.34 | 13.35 | 13.34 |
| 16K | 26.52 | 26.42 | 26.41 | 26.44 |
| 32K | 53.51 | 53.27 | 53.25 | 53.26 |
| 64K | 110.23 | 109.65 | 109.68 | 109.69 |

**Decode** counts new output tokens after the first, including reasoning, divided by the time between the first and last generated tokens on the worker. **First streamed delta** is measured by the API client and may contain reasoning. The CSV also records time to the first visible answer, which can be empty when a short run ends during reasoning. The rates exclude prompt processing, cached input and other clients.

Pooling the 277 tokens after the first token of each coding answer gives 61.95 tok/s for the baseline, 65.10 for cache only, 65.04 for reuse only and 65.65 for both. These rates divide total tokens by total decode time. With both enabled, the worker recorded 118 reused entries and 159 cache-only updates.

**How much can we infer?** We ran one request per length and mode, in table order, with a fresh model load per column. The [baseline repeat](baseline-repeat.csv) at the end averaged 67.68 tok/s on the ten short prompts and reached 64.92 tok/s at 8K, compared with the original 67.85 and 58.09. The spread matters when interpreting the 8K comparison. The output hashes, lengths and draft acceptance counts matched for each prompt across modes. There were no shared input hits. Timing noise and order effects remain. This small experiment does not establish a long-context confidence interval or a universal speedup.

## What the switches do

The main model verifies the proposed tokens in all four runs. The baseline includes **Fixed two-token prediction** and **Keep input weights in memory**.

| Mode | Work on the predicting Mac |
| --- | --- |
| Baseline | Run the draft computation again for confirmed tokens to advance its history. |
| Cache only | Save the keys, values and index entries needed next. Skip the remaining computation on those confirmed rows. |
| Reuse only | Keep the first draft entry already built from confirmed history. Process later confirmed rows as usual. |
| Both | Reuse the first entry and update only the cache for other confirmed rows. A row gets one shortcut at most. |

![Coordinator dashboard after applying both prediction changes](both.png)

[Before this change](before.png) · [View the baseline controls](baseline.png) · [Cache only](cache.png) · [Reuse only](reuse.png)

## Reproduce the run

1. Use [the tested oMLX revision](https://github.com/irradiate-cyber/omlx/tree/adadb510f820abbd6400947fe1bf75160cbd7dbe) on both Macs. The benchmark ran on code commit `bbf0ec7` with MLX 0.33.0. The following commit adds documentation and a screenshot. The two 36 GiB M4 Max Mac Studios ran the [oQ4e checkpoint](https://huggingface.co/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp) over one Thunderbolt 5 cable with the MLX ring backend (TCP). Both workers used Balanced memory policy. The cluster plan reserved 67,584 slots. This Nano session allows 65,664 tokens including output.
2. In the coordinator's **Cluster** dashboard, select the Interactive profile and turn on streaming, bounded priority, fixed two-token prediction and input residency. Leave the 4-bit draft table and shared prefix off. Keep the input worker on layers 0 through 20 and the coordinator on layers 21 through 39. For each change, unload idle weights, preview, apply the signed plan and wait for readiness. Check the saved settings again.
3. Use one client at a time on the coordinator's native `/v1/chat/completions` endpoint with streaming, temperature 0, a single user message, low reasoning effort and no conversation history. For each configuration, warm up once on G. Then alternate G and O five times, limiting output to 64 tokens. The short mean excludes warm-up. G and O measure speed only. The clip can end before visible text.

   **G** — Write a detailed, numbered guide to caring for a vegetable garden, including 30 different practical tips. Give a paragraph for each tip.

   **O** — Write a detailed, numbered guide to caring for a citrus orchard, including 30 different practical tips. Give a paragraph for each tip.

4. For each coding length in increasing order, use the generator's `fix` task once. Supply the local checkpoint path as `MODEL`. Run this from the repository root using a Python environment with the matching MLX tokenizer. It writes request bodies only. Adjust the model ID to the one served by your deployment if necessary.

```bash
for n in 8192 16384 32768 65536; do
  python benchmarks/dashboard/public-prefix/prompts.py "$MODEL" "$n" fix > "fix-$n.json"
done
```

The synthetic module contains a rounding bug in `trucks(n)` with capacity 12. The expected answer is `(n + 11) // CAPACITY`. Each input length includes chat formatting and has a 128-token output cap. The code and question stay the same while the surrounding functions grow. This checks one boundary condition. It cannot establish general coding quality.

5. Compare the worker's first and final generation timestamps with the client stream. In the CSV, `reply_hash` covers UTF-8 reasoning, a newline and the stripped visible answer. The counters `cache_rows` and `reused_rows` record draft work, while `cached_tokens` counts shared input. Run `python benchmarks/dashboard/prediction/summarize.py` to check the saved data.

## Memory and placement

The input worker reported a process limit of 29,466,382,168 bytes. This setting requests a Metal budget and leaves system policy alone. Actual resident bytes can be lower. The coordinator’s automatic wired limit varied from 28.68 to 29.76 GB across loads. Both Macs reported normal pressure at block boundaries. System swapout counters stayed flat within every measured block. Between the four configurations they increased by 36 pages on the input Mac and 28 on the coordinator, or 1 MiB total. Another 3,252 pages (50.8 MiB) accumulated on the coordinator between the last combination and the separate baseline repeat. That interval included an unload, a source checkout, CI activity and another load. We cannot attribute those system-wide events to a specific process.

The signed 21/19 plan had 28,652,200 bytes of input headroom and 751,566,070 bytes of coordinator headroom. We used the actual checkpoint layout to price two alternatives with those budgets and the same context reservation. Layer ranges below exclude the end index.

| Placement | Input headroom | Coordinator headroom |
| --- | ---: | ---: |
| [0, 21) and [21, 40) | +28.65 MB | +751.57 MB |
| [0, 22) and [22, 40) | −54.56 MB | +834.78 MB |
| [0, 22) and [20, 40) | −54.56 MB | −1,077.84 MB |

Only the first row was timed. Layer 21 adds about 66 MB of weights and 17 MB of context state on the input worker. Duplicating layers 20 and 21 would store another 1.88 GB of weights across the pair. The next stage still needs the previous stage's output. Executing those layers twice would change the computation. Overlapping work on separate prompt chunks is a different technique.
