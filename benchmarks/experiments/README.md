# Overlapping prompt processing and testing SSD expert offload

With **8,192 input tokens**, overlapping work on successive prompt chunks cut median time to the first generated token from **29.81 to 13.00 seconds**. The two Macs kept the same 20/20 layer split and one Thunderbolt 5 cable. A separate single-Mac test using oMLX SSD expert offload took **101.71 seconds** for the same input length.

These are historical measurements from a **prototype** built around [NemoSplit 42242bf](https://github.com/irradiate-cyber/NemoSplit/tree/42242bfc8e8ec6663f53055a7752d6599cc48d0e). They predate the integrated controls and the packaged reproduction scripts below. The machines were 36 GiB M4 Max Mac Studios on macOS 27.3.1. Each used [NemoChonk Nano 95B oQ4e](https://huggingface.co/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp/tree/61c1d01de54b593656b7120aadff1bf0b321c20f), MLX 0.32.5 and oMLX 0.8.8.

## Repeat with the integrated TCP runner

The [d72f51c candidate](https://github.com/irradiate-cyber/NemoSplit/tree/d72f51c6001102224d06fc2f1fe6477af78d994c) passed both ranks of the full 15-trial run, including one warmup. The harness checked the retrieval answer and matched complete input and output token hashes across the two schedules at each length. Sampled system swapout counters held steady. Last-request MLX peaks were 26.78 GB and 26.81 GB. These are rounded terminal readings. The CSVs below describe the earlier prototype.

| Formatted input | Serial TCP | Pipeline TCP | Change in wait | Trials per schedule |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 0.4392 s | 0.4519 s | 2.89% longer | 1 |
| 129 | 0.5338 s | 0.4847 s | 9.20% shorter | 1 |
| 2,049 | 7.1819 s | 3.3601 s | 53.21% shorter | 3 |
| 8,192 | 29.6802 s | 13.0241 s | 56.12% shorter | 2 |

These are time-to-first-token results on two 36 GiB M4 Max Macs with 20 layers each. A single-chunk prompt has no second chunk to overlap. The comparison uses TCP only and measures the first predicted ID. It says nothing about the time a buffered client takes to display that ID.

## Prototype time to first model token

| Formatted input | Serial TCP | Pipelined TCP | Less waiting | Trials per TCP schedule | One Mac with SSD |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 0.449 s | 0.451 s | −0.4% | 1 | 4.54 s warmup |
| 129 | 0.533 s | 0.458 s | 14.2% | 1 | — |
| 2,049 | 7.189 s | 3.325 s | 53.8% | 3 | 25.37 s |
| 8,192 | 29.811 s | 13.005 s | 56.4% | 2 | 101.71 s |

Each timing starts at prompt processing and ends at the first predicted token ID. It excludes model loading, tokenization and client overhead. Reasoning may precede visible text, and the lab API buffers replies until the worker acknowledges completion. The reduction in waiting is `100 × (1 − pipelined median / serial median)`.

The serial controller waited for each worker acknowledgement. The prototype computed the next 128-token block while the worker processed the previous one. It checked the previous acknowledgement before sending the next activation, drained the final reply and decoded sequentially. The 128- and 129-token trials check the block boundary. A single block leaves no prompt work to overlap. Larger differences include synchronization, memory checks and transfer costs. See Apple's [Pipelining Inference Across Two Mac Studio Computers](https://machinelearning.apple.com/research/mlx-distributed-inference).

The paired run used a 512-token warmup followed by 14 measurements, a 32,768-token window, fresh caches, low reasoning, greedy sampling and a 96-token output limit. The prototype checked full input and output token digests within each input length and recovered “violet compass” in every trial. The published [TCP records](prefill-trials.csv) retain short output digest prefixes. These can flag differences but cannot independently verify full token equality.

The [SSD recall run](ssd-recall.csv) used the worker alone, one observation per length and fresh caches. Each answer included “violet compass”. At 8K, the SSD run generated 33 tokens at 12.15 tok/s. Both TCP schedules produced 30 tokens at median rates of 14.33 and 15.24 tok/s respectively. The SSD outputs at 128 and 8,192 differed from the pair. A matching prefix and length at 2,049 do not establish token equality. These small samples compare complete configurations with different runtimes and machine counts.

## Short garden prompt

| Setup | Median first token | Median decode |
| --- | ---: | ---: |
| One Mac, oMLX SSD expert offload | 1.309 s | 18.48 tok/s |
| Two Macs, serial TCP | 0.209 s | 14.92 tok/s |
| Two Macs, RDMA via JACCL | 0.197 s | 26.60 tok/s |

The [paired records](paired-42242bf.csv) come from a separate validation at 42242bf. The [original article run](../README.md#short-prompts) has different medians. All three configurations used the [same prompt and two warmups](../README.md#copy-the-test-prompts), then five timed trials with 42 input and 128 generated tokens. Output counts include reasoning. The SSD token digests varied and differed from the pair, so these rates carry no claim of equal outputs or matched speedup.

The [SSD garden trials](ssd-trials.csv) used [oMLX's text decoder](https://github.com/jundot/omlx/releases/tag/v0.8.8) directly with 25% resident expert slots on 28 layers. MLX held 17.35 GB after load and peaked near 17.74 GB. The optional native staging extension was unavailable. Vision, MTP, KV offload and the desktop app were outside this test.

The five timed garden runs fetched **109.55 GB** of logical expert data and recorded **72.68 GB** of process reads. The 8K recall trial alone recorded **301.43 GB** of process reads. macOS file caching, read-ahead and unrelated reads can affect these counters. Neither counter measures physical SSD traffic, SSD writes or drive wear. All GB figures are decimal.

## Why 20/20

The controller owns layers 0–19 and the embedding. The worker owns layers 20–39 and the output head. Each holds roughly 26.64 GB of text weights. Storing layers 0–23 and 16–39 instead would add around 5.47 GB per Mac. Running both complete ranges would apply eight layers twice and change the model. No duplicate layers were loaded in these tests.

One initial paired load stopped after 412 new system swap-outs on the controller. The fresh paired run and successful SSD tests finished with unchanged swap counters and sampled pressure level 1. These samples cannot prove continuous RAM residency.

## Check the numbers offline

The four CSV files are rounded transcriptions of terminal summaries. The original console logs remain private. From this directory, use Python 3.12 or later. These commands require no model, network or GPU.

```sh
python3 -B summarize.py
python3 -B -m unittest -v test_compare_ssd
```

The summary checks trial order, lengths, timing values and paired output prefixes. It excludes the 512-token warmup. The garden CSV contains only the five measured trials. The tests also exercise the full-log parser with simulated logs.

## Repeat the experiment on hardware

Install [NemoSplit](../../README.md) on both Macs and verify the same checkpoint. Stop any running model services first and keep the memory guards active. Use the following commands from the checkout root, starting the worker first. Replace each peer argument with the other Mac's Thunderbolt Bridge IPv4 address. The bridge must be a trusted direct connection.

```zsh
# Worker
~/Applications/NemoSplit/venv/bin/python -Bsu benchmarks/prefill.py 1 CONTROLLER_BRIDGE_IP
```

```zsh
# Controller
~/Applications/NemoSplit/venv/bin/python -Bsu benchmarks/prefill.py 0 WORKER_BRIDGE_IP
```

After both stages exit, run the following on one Mac. The [single-Mac script](ssd_bench.py) combines the two prototype entry points. It reads the installer’s model path, loads each test in a separate process and opens no listener. Keep local logs private if they contain paths.

```zsh
set -o pipefail
py="$HOME/Applications/NemoSplit/venv/bin/python"
caffeinate -i "$py" -Bsu benchmarks/experiments/ssd_bench.py 2>&1 | tee garden.log
caffeinate -i "$py" -Bsu benchmarks/experiments/ssd_bench.py --recall 2>&1 | tee recall.log
python3 -B benchmarks/experiments/compare_ssd.py garden.log
```

The last command validates a complete garden log, including warmups and offload counters. Its default reference is the **original article’s** checked-in `session20` logs. To compare against your own measured pair, use `runner/compare.py TCP_LOG RDMA_LOG --json > pair.json` with Python and pass `--baseline pair.json`. The rounded historical CSVs cannot substitute for the full logs.
