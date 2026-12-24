# NemoChonk Nano 95B through the oMLX dashboard API

**Two requests with 65,536 uncached input tokens each retrieved the right answer.** The model took about 131 seconds to generate the first token, then decoded at roughly 40 tokens/s. These are two observations from the oMLX fork over TCP. They measure recall of a single fact near the start of the prompt.

| Expected and returned | Input tokens | Output tokens | First model token | Prefill | Decode | Client elapsed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| violet compass | 65,536 | 34 | 131.347 s | 498.96 tok/s | 41.18 tok/s | 132.544 s |
| green compass | 65,536 | 32 | 131.023 s | 500.19 tok/s | 39.57 tok/s | 132.186 s |

The same worker processes answered both requests. A streaming arithmetic request and a simulated tool exchange ran between them, without a manual cache reset. The synthetic tool result came from a test client. We did not run a coding agent or contact a real build system.

## What ran

- **Software.** The tested oMLX fork was `63b80ab8f254ef8979d5384b2a30936a5f40a208` with the [MLX oQ4e checkpoint](https://huggingface.co/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp). This revision adds stage-specific cache estimates to earlier changes for prompt overlap and prefill memory checks.
- **Placement.** Two 36 GiB M4 Max Mac Studios used one Thunderbolt 5 cable and MLX ring over TCP. Rank 1 processed layers 0–19 and the coordinator, rank 0, processed layers 20–39. Each layer ran once. While rank 0 processed one prompt chunk, rank 1 could start the next.
- **Deployment.** We loaded, unloaded and reloaded through the dashboard's native Cluster API. The client submitted chat completions through a separate HTTPS adapter to oMLX. We did not exercise every step in the visual wizard.
- **Settings.** Interactive profile, auto-tuning, one prompt at a time, microbatch 1, 512-token outer steps and 128-token pipeline chunks. Each node had a 450 MB planning reserve. SSD expert offload, SSD prompt caching and multi-token prediction were off.
- **Budget.** The combined limit was 67,584 tokens, leaving 2,048 for output after 65,536 formatted input tokens. Both retrieval requests capped output at 128 tokens with temperature 0 and low reasoning effort. Chat formatting, history and tool definitions count toward the input limit.

Worker time to first token ends when the model generates the first token. Prefill rate divides uncached input tokens by that interval. Decode rate uses the remaining output tokens and the interval from first token to completion. Client elapsed covers the entire non-streaming call, including prompt processing. A worker generating its first token does not mean the client has displayed the answer.

## What changed under memory pressure

[Follow-up trials](balanced.csv) include refusals and cancellations as well as completed requests. The `policy` column distinguishes the coordinator policy from the worker policies.

1. On `9a4945b`, the worker guard used the negotiated 128-token workspace. A 32,768-token retrieval succeeded. At 65,536 tokens a worker estimated 27.42 GiB against a 27.38 GiB ceiling and refused the request.
2. On `63b80ab`, the workers admitted the 65,536-token request. The coordinator canceled it twice under Balanced, once during a concurrent build and again after that build finished. The second attempt lasted 89.258 seconds. One error arrived in an HTTP 200 body, so the response content matters.
3. **Both successful 64K trials used Aggressive only on the coordinator and Balanced on both workers.** This reduced the coordinator's OS reserve from 3 GiB to 1.5 GiB, leaving less room for other workloads. The worker prefill guards remained active.

**Measured.** oMLX reported 27,496,588,740 bytes of weights per stage. System swapout counters held steady across the two successful trials on both machines. Swap space was already in use and counters had risen during earlier loads. These observations cannot establish continuous memory residency.

**Estimated.** At 65,536 input tokens, each stage's four attention blocks account for 320 MiB of keys, values and index keys. Its 16 recurrent blocks add about 13.55 MiB of fixed state. The previous generic estimate charged 512 MiB. These calculations cover cache storage only. They exclude weights, temporary workspace and OS memory.

## Did overlapping prefill help?

The [earlier 32,768-token-budget trials](trials.csv) used `e17cd290ac5a48693c704bc7fdbfbbe9ad9fb71c`. Only 260 input tokens completed in both schedules. Across three trials each, median time to first token rose from **0.5538 s serial to 0.6515 s overlapped** (+17.6%). Median decode was 41.84 and 42.06 tok/s, respectively. The overlap path also skipped vocabulary projection during cache-only work.

The longer serial requests hit memory pressure. There is no matched long-prompt speedup measurement for this dashboard path. The file retains two warmups, 15 successful measured requests and four failures. Blank cells mean no measurement was recorded. `coordinator` and `lan_client` identify where the request originated.

The [direct oMLX decoder tests](../../README.md#test-the-omlx-fork) bypassed dashboard deployment and HTTP serving. The [standalone NemoSplit transport tests](../README.md) and [standalone prefill comparison](../experiments/README.md) used a separate runner. Their results cannot isolate the effect of this dashboard change. No dashboard RDMA comparison, sustained concurrent workload, restart recovery or broad long-context accuracy test was performed here.

## Recreate the prompts offline

Run [retrieval.py](retrieval.py) with Python 3 in this directory. It uses only the standard library and makes no network calls. Each case checks the SHA-256 of the exact user message against the recorded trial, then prints a single JSON request for `/v1/chat/completions`.

```sh
python3 retrieval.py blue > blue-request.json
python3 retrieval.py violet > violet-request.json
python3 retrieval.py green > green-request.json
```

Blue is the 32,768-token check. Violet and green each use 5,456 tree records and 14 padding words. The model's chat template determines the formatted count. Use `--model` to match your own deployment's model ID if necessary.

To check a replay, submit each request with your own client to an already loaded model and save the complete non-streaming JSON response. Run the corresponding check locally.

```sh
python3 retrieval.py violet --response violet-response.json
python3 retrieval.py green --response green-response.json
```

The checker requires the expected answer, exact formatted input count and an explicit zero cached-token count. A missing usage field leaves the run unverified. Collect timing and memory data separately from the worker logs.
