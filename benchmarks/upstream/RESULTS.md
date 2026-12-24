# NemoChonk Nano 95B on two M4 Max Mac Studios

**TCP and RDMA were effectively tied for short prompts in the oMLX fork.** With 20 layers per Mac, the two backends delivered about 46 tokens per second and predicted the first token in about 157 ms. One Mac using oMLX SSD expert offload delivered 18.85 tokens per second and took 1.27 seconds to predict the first token.

| Configuration | Median first token | Median decode | Peak MLX per Mac¹ | Process reads² |
| --- | ---: | ---: | ---: | ---: |
| Two Macs · MLX ring over TCP | 157.229 ms | 46.44 tok/s | 27.68 GB | 49,152 B |
| Two Macs · JACCL over RDMA | 157.000 ms | 46.18 tok/s | 27.68 GB | 0 B |
| One Mac · SSD expert offload | 1,267.028 ms | 18.85 tok/s | 17.73 GB | 65.93 GB |

¹ Highest MLX peak in the five timed requests, after loading and warmup. Figures use decimal GB. MLX counters exclude other processes and do not measure all system memory.

² Sum across the participating processes over all five timed requests. Loading and warmups are excluded. File caching and read-ahead can affect these figures. They do not measure physical SSD traffic, writes or drive wear. The single Mac fetched 109.55 GB of logical expert data.

## What actually ran

The two-Mac garden run used an 8,192-token planning budget. Each timed request used 42 input tokens and generated 128 more. See the [long-context measurements](#long-context-retrieval) for full prompts from 8K through 64K.

Both 36 GiB Mac Studios used the [same oQ4e checkpoint](https://huggingface.co/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp), MLX 0.32.5 and a single Thunderbolt 5 cable for the paired runs. The [oMLX 0.8.9 source candidate](https://github.com/irradiate-cyber/omlx/commit/272b644ad59fa41ae8f10682e850fac11765796e) planned 20 different decoder layers on each Mac. Each Mac held its own copy of the embedding and output projection. Total parameter bytes per Mac were 27,496,588,740. The pair used no SSD expert offload.

The [timing harness](https://github.com/irradiate-cyber/NemoSplit/blob/364ccc3469c11c4811d8a3a3b8c72f4a8c907f6d/benchmarks/upstream/accept_nano.py) used oMLX's cluster initialization, planner, progressive loader and model directly. Each backend ran in a fresh process with strict selection. An all-gather checked both ranks, followed by a BF16 transfer of shape `[1, 1, 3, 3072]` and a second collective to confirm its contents. The JACCL run used RDMA for data and TCP for initialization. This tested the model path without dashboard or HTTP overhead.

On the first RDMA load, the worker reported 36 new system swapouts and exited. The controller was stopped after losing its peer. A retry with the same process-local `--wire` budget and memory guards succeeded. The temporary IPv4 aliases were removed before the TCP run. Both completed passes reported normal pressure and zero new swapouts on both ranks. Those counters cannot establish continuous RAM residency or reliable cold starts.

![oMLX controller report with ten trial timings, matching hashes, peak memory and process reads](omlx-tcp-rdma.jpg)

The first-token measurements start at inference and include reasoning. They exclude loading and prompt tokenization. The comparison uses rank 0's clock and fresh model caches. After two warmups, each configuration processed five copies of the [same garden prompt](https://github.com/irradiate-cyber/NemoSplit/blob/0319a1e4aa15f3a7a88977055b5a715b19cdbf5c/benchmarks/README.md#copy-the-test-prompts) at low reasoning effort, batch size one and greedy decoding. Each input had 42 formatted tokens. Generation stopped at 128 tokens. Decode speed counts the 127 tokens after the first. The model and tokenizer were unchanged within the two-Mac comparison.

All ten paired generations matched across ranks, trials and transports. The input digest was `9f683444dc7a191b50187cf4857dee8ef04fb13de2feada7c9d9a3068a18e85f`. The paired output digest was `fcd24c615c098dfc8536f25d634599c4adbf0b3d7a6866783f1758012d9bab60`. Both are SHA-256 over big-endian 32-bit token IDs. The RDMA median was 0.56% lower for decode and 0.229 ms earlier for first token. One session per backend, in fixed order, is insufficient to establish a consistent winner.

## How SSD offload compared

The [single-Mac script](https://github.com/irradiate-cyber/NemoSplit/blob/5d2c8fd8d2d821e84d0f38a7eb9348f78fa84385/benchmarks/experiments/ssd_bench.py) ran last on the machine that held layers 0–19. It used oMLX 0.8.8 with 25% of expert slots resident across 28 mixture-of-experts layers. Native staging was unavailable. The input hash matched the paired runs. The five outputs produced two distinct hashes, neither matching the paired output. The comparison changes the runtime revision, number of Macs, memory strategy and checking overhead. It describes three working configurations and cannot isolate the effect of SSD access.

![Single-Mac SSD test showing per-trial decode rate, reads, expert hits and misses](omlx-ssd.jpg)

The [trial CSV](trials.csv) transcribes rounded values from the terminal reports above. The full machine logs remain on the test Macs. Extra evidence includes [JACCL initialization and warmups](rdma-loaded.jpg) and the [initial swap stop](rdma-bootstrap-b.jpg). See the [reproduction instructions](README.md).

These numbers apply to the oMLX fork. The earlier [standalone NemoSplit](https://github.com/irradiate-cyber/NemoSplit/blob/0319a1e4aa15f3a7a88977055b5a715b19cdbf5c/benchmarks/README.md#tcp-and-rdma) measurement of 14.59 versus 26.19 tok/s used different transfer and model execution code. The two experiments do not establish a common RDMA speedup.

## Long-context retrieval

I ran a separate [retrieval benchmark](https://github.com/irradiate-cyber/NemoSplit/blob/89785a03b52757dba22e18dce978306aa70b1be2/benchmarks/upstream/accept_nano.py) through the same two-Mac oMLX candidate. Each prompt contained the exact token IDs from the original NemoSplit test, including the chat template. Both Macs processed every token. The model had to recover “violet compass” from the start of a repeated archive. All eight timed requests retrieved it. For each length the generated token IDs matched across ranks and transports.

| Input tokens | TCP first token | TCP tok/s | RDMA first token | RDMA tok/s | Generated tokens each |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 23.607 s | 43.09 | 23.477 s | 43.06 | 30 |
| 16,384 | 47.856 s | 42.99 | 47.557 s | 42.58 | 33 |
| 32,768 | 97.199 s | 42.69 | 96.599 s | 41.80 | 33 |
| 65,536 | 200.100 s | 41.43 | 199.049 s | 41.87 | 33 |

I ran TCP first, then JACCL over RDMA. Each backend ran in fresh processes with strict selection and a checked BF16 transfer. Each request used a fresh cache, low reasoning effort and greedy sampling. Both ranks checked cache offsets and exchanged token hashes. The first-token clock started after tokenization and includes prefill. Decode counts tokens after the first, including the end token.

| Setting or observation | Value |
| --- | ---: |
| Context used for memory planning | 67,584 tokens |
| Chunk size | 128 tokens |
| Generation cap | 96 tokens |
| Excluded warmup | 512 input tokens per transport |
| Timed trials | 1 per length per transport |
| New system swapouts on either Mac | 0 |
| Peak MLX per rank, both transports | 28.640 GB on rank 0 and 28.644 GB on rank 1 |
| Total process reads over timed requests, both ranks | TCP 987,136 bytes and RDMA 868,352 bytes |

These measurements show performance for short answers to a single repeated-text retrieval task. They do not establish maximum context, performance on coding workloads or a consistent transport advantage.

![Terminal results for all eight requests with both peer counters](comparison.jpg)

The [compact trial CSV](long-recall.csv) transcribes the rounded controller timings in the screenshot. The [TCP](tcp-64k.jpg) and [RDMA](rdma-64k.jpg) controller logs show the end of each pass. The full logs remain on the test Macs. See [how to reproduce the test and export full-precision data](README.md#measure-long-context-retrieval).
