# NemoChonk 95B on two Mac Studios

Two 36 GiB M4 Max Mac Studios, one Thunderbolt 5 cable, macOS 27.3.1 and the [MLX oQ4e checkpoint](https://huggingface.co/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp). Each Mac ran 20 of the model’s 40 layers. The experiments below used different prompts and software paths. Compare transports within the standalone experiment only.

[Copy the test prompts](#copy-the-test-prompts) · [Web panel and EXO API](#web-panel-and-exo-api) · [TCP and RDMA](#tcp-and-rdma) · [Recalculate the results](#recalculate-the-results) · [Irradiate blog](https://www.irradiatellc.com/blog)

The [native EXO decoder test](exo-native/README.md) and [oMLX dashboard API trials](dashboard/README.md) use the proposed upstream code. The web panel below uses NemoSplit’s own controller.

For a separate test of [pipelined TCP and single-Mac SSD expert offload](experiments/README.md), see the historical prototype measurements and reproduction scripts. In that experiment, 8K model time to first token fell from 29.81 to 13.00 seconds with pipelining.

## Web panel and EXO API

**Live Safari request.** I asked how many layers two Macs would run if each had 20 distinct layers. The panel showed the correct calculation. The controller recorded 48 input tokens and 76 generated tokens. The second Mac acknowledged all 76 steps.

![NemoSplit Lab running in Safari, with the model ready and a reply showing two times twenty equals forty](exo/panel.jpg)

This run used a locally modified [EXO 1.0.71](https://github.com/exo-explore/exo/tree/fd707de30b42db4211d15da96b9052e1dc280ed1) API with a separate panel on the controller. The lab used TCP over Thunderbolt Bridge, fixed placement and a 32,768-token window. The stock dashboard’s model picker and RDMA through EXO remain unverified. The upstream EXO app was left unchanged.

| Test | Input | Generated | First model token | Generation | Observed reply |
| --- | ---: | ---: | ---: | ---: | --- |
| Safari panel after reload | 48 | 76 | 0.685 s | 18.53 tok/s | 2 × 20 = 40 layers |
| API arithmetic | 29 | 24 | 0.560 s | 17.59 tok/s | 391 |
| API archive lookup | 8,323 | 21 | 29.392 s | 16.83 tok/s | ORBIT-716 |
| API with server-sent events | 28 | 20 | 0.167 s | 19.71 tok/s | Tokyo and the completion marker |

[Download or inspect the four API and web measurements](exo/measurements.csv). Each row represents one request, batch size 1. The panel allowed 512 output tokens and the API checks allowed 256. Counts include reasoning and the stop token. Generation was greedy with low reasoning effort. Model timing excludes loading, tokenization and the handshake. Both the panel and the event-stream route buffered answers until the worker confirmed completion, so the first model token precedes visible text.

### The same Safari request on both Macs

**Controller** · The first half finished loading at layer 19. The API recorded a 76-step acknowledgement, 0.685 s to the first model token and 18.53 tok/s.

![Controller console showing the local web listener and the measured 76-step reply](exo/panel-controller.jpg)

**Worker** · The second half acknowledged 76 steps at the same input position. Its system swapout count remained at the pre-existing value of 212.

![Worker console showing position 48 and 76 acknowledged steps](exo/panel-worker.jpg)

### What the API returned

The archive test put a lookup code ahead of 690 records. The model recovered `ORBIT-716` after reading 8,323 input tokens, the longest verified prompt through this integration. Its prompt processing rate was 283.17 tok/s. A concurrent request received HTTP 409 while the benchmark completed.

![Live EXO API summary showing three successful responses and a busy-request rejection](exo/exo-results.jpg)

[Controller memory and timing counters](exo/exo-api.jpg) · [Worker acknowledgements for all three API requests](exo/worker-acks.jpg)

### Unloading both stages

After I clicked **Unload both**, both processes exited. The post-run checks found no listeners on 52416 or 52417. The worker already had 3.31 MB of swap in use. Neither Mac recorded a new swapout during the measured requests.

![Controller after unload with no listeners on the model and panel ports](exo/z-release.jpg)

![Worker after unload showing no listeners and pre-existing swap usage](exo/t-release.jpg)

## TCP and RDMA

**Standalone NemoSplit** ran the same model with MLX 0.32.5 and oMLX 0.8.8. TCP serialized arrays on each handoff. In the RDMA pass, JACCL carried model data while TCP still handled control. These timings include the difference in serialization costs. They measure application performance over the same cable.

### Short prompts

The runner did two warmups and five timed passes per transport. Every formatted prompt contained 42 input tokens and every reply hit the 128-token cap. All five output pairs matched. Median decode rose from **14.59 to 26.19 tok/s**, up 79.5%. Median first-token time fell from 204.42 to 199.54 ms.

![Terminal summary of the five matched TCP and RDMA trials](standalone/08-pair.jpg)

[Ten measured trials](data/paired-trials.csv) · [JACCL link and frame counts](standalone/09-rdma-link.jpg)

### Long prompts

One 512-token warmup preceded one measured request per length and transport, TCP first. The configured window was 67,584 tokens. The model retrieved “violet compass” in all eight requests and generated 30–33 tokens each. The largest input tested was 65,536 tokens.

To repeat this historical comparison, select the matching runner **on both Macs before installation**. Run this from the root of each fresh clone.

```sh
git switch --detach 42242bfc8e8ec6663f53055a7752d6599cc48d0e
```

Continue at the preflight in [step 2 of the matching guide](https://github.com/irradiate-cyber/NemoSplit/tree/42242bfc8e8ec6663f53055a7752d6599cc48d0e#2-install-on-a-fresh-pair). Keep that checkout for the entire comparison. Both `long20.py` and `compare_long.py` verify the original runner fingerprint. The newer pipelined runner has a different fingerprint. For ordinary chat, use the current [guided setup](../README.md).

![20 layers per Mac and side-by-side generation and first-token results for four prompt lengths](standalone/NemoChonk-long-20-20.jpg)

| Formatted input | TCP tok/s | RDMA tok/s | Generation gain | Full answer arrived earlier by |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 14.02 | 24.49 | 74.7% | 3.81 s |
| 16,384 | 14.03 | 24.58 | 75.2% | 7.21 s |
| 32,768 | 14.08 | 24.38 | 73.2% | 13.92 s |
| 65,536 | 9.96 | 21.15 | 112.4% | 33.76 s |

At 64K the full answer went from 271.48 to 237.73 seconds, a **12.4% reduction**. Most of the time went into processing the input. Full time equals first-token time plus the remaining token count divided by decode speed. Differences use unrounded measurements. One long trial per transport cannot establish a typical speedup.

![RDMA controller finding the two-word answer at 64K and decoding at 21.15 tok/s](standalone/13-live-64K.jpg)

![JACCL worker confirming 544 exchanges at 64K and 1,121 including warmup](standalone/14-long-transport-worker.jpg)

Each side recorded 1,085 model exchanges across the four measured RDMA requests, plus 36 for warmup. The highest MLX allocation on either Mac was 27.25 decimal GB. The runner uses no SSD expert offload. The sampled counters cannot establish that every memory page was resident throughout the run.

[Long-context measurements](data/long20a.csv) · [Recorded inputs for the comparison scripts](data/)

## Copy the test prompts

**Five timed trials on each transport.** The [short benchmark](../runner/benchmark.py) sends this exact [user message](../runner/compare.py) after the warmups. Use the checkpoint’s chat template with low reasoning, greedy generation, batch size 1, a 32,768-token window and 128 output tokens. The template brings the input to 42 tokens. Copy only the text inside the block, without an extra newline.

```text
Write a detailed, numbered guide to caring for a vegetable garden, including 30 different practical tips. Give a paragraph for each tip.
```

The two warmups ran in this order. Their results stay out of the medians.

```text
What is 17 times 23? Reply with just the integer.
```

```text
What is the capital of Japan? Give only the city name.
```

**8K through 64K.** This is the text before the [runner](../runner/split.py) inserts the records.

```text
The special object in the archive is a violet compass. Read the intervening records. RECORDS_BEGIN RECORDS_END What is the special object in the archive? Reply with only its color and noun.
```

The runner tokenizes 400 numbered cedar-tree records, repeats their IDs and trims the final block to fill the exact budget before ` RECORDS_END`. The last record can be partial. Use the [pinned long-prompt procedure](#long-prompts) for the measured inputs. The text above alone tests only recall of a nearby phrase. The recorded input digests are in the [controller log](data/long20a-tcp-rank0.jsonl).

**Safari panel.** Paste this into a fresh [EXO NemoLab](../extras/exo-lab/README.md) session with the panel limit set to 512.

```text
Two Macs each run 20 different layers of one model. No layers overlap. How many layers run in total? Answer in one sentence and show the calculation.
```

The [API probe](../extras/exo-lab/files/probe.py) sends the two warmup questions above plus the 690-record lookup with a 256-token limit. To reproduce the archive message separately, run this Python 3 snippet. The expected answer is `ORBIT-716`.

```python
prompt = "The archive code is ORBIT-716. Remember it.\n"
prompt += "".join(f"Entry {i} lists one type of tree near the lake.\n" for i in range(690))
prompt += "What is the archive code from the first line? Reply with only the code."
print(prompt, end="")
```

## Recalculate the results

From the repository root, run these commands with Python 3.12. They read the included records locally. No model, MLX installation or live cluster is required.

```sh
python3 -B runner/compare.py benchmarks/data/session20-tcp.jsonl benchmarks/data/session20-rdma.jsonl
python3 -B runner/compare_long.py benchmarks/data --tag long20a
```

The short records were reconstructed from full-precision controller output and matched the original files’ SHA-256 digests. The long comparison uses both ranks’ logs. The EXO lab CSV is separate. Its individual requests are unsuitable as a baseline for the paired transport tests.

[Return to the installation guide](../README.md)
