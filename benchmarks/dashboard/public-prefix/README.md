# Reusing the public part of a coding prompt

A first request with 65,536 input tokens took 108.01 seconds to start streaming. Asking a **different question** about the same synthetic Python module took 0.90 seconds to start. The visible answer began at 2.85 seconds. Both workers reported 65,408 reused tokens. Generation after the first token stayed in roughly the same range.

[Install and configure the optional oMLX build](../../../integrations/README.md#configure-nemochonk-in-omlx) · [Request measurements](requests.csv) · [Paired worker observations](workers.csv) · [Prompt generator](prompts.py)

## Observations on two 36 GB M4 Max Mac Studios

Each time column is in seconds from the client sending the HTTP request. **First delta** includes a reasoning delta. **Visible** starts at the first answer text. The last column measures new output IDs per second on the worker after its first generated ID, including reasoning. Reused input IDs never enter that rate.

| Input IDs | Reused IDs | Control first delta | Fill first delta | New question first delta | Repeat first delta | Repeat visible | Decode tok/s, fill / repeat |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 8,064 | 13.56 | 13.59 | 0.75 | 0.48 | 1.84 | 41.53 / 41.00 |
| 16,384 | 16,256 | 26.56 | 26.73 | 0.74 | 0.52 | 1.86 | 35.57 / 33.30 |
| 32,768 | 32,640 | 53.37 | 53.03 | 0.80 | 0.52 | 3.75 | 27.35 / 26.16 |
| 65,536 | 65,408 | 107.89 | 108.01 | 0.90 | 0.61 | 2.81 | 26.73 / 26.66 |

These are single observations, one per cell, in a fixed order. They measure best-case reuse on deliberately long, identical openings. Client overhead, independent loads, macOS paging, the amount of reasoning and background work can affect the numbers. The 32K window also overlapped a separate dashboard asset build check. These timings do not isolate a causal decode-speed improvement or support confidence intervals.

- The control used fixed two-token prediction, native streaming and bounded priority. We added the 4-bit prediction table and a public prefix checkpoint for the other three requests. At each length we filled the cache with the rounding task, asked the tracing question, then repeated the rounding task. Temperature was zero, reasoning effort low, output limit 128 and concurrency one.
- All 16 requests produced the expected visible answers. The control, fill and repeated rounding answers also matched at each length by SHA-256 of the concatenated reasoning deltas, newline and trimmed visible answer. This is a small functional check. It cannot establish general coding quality or identical results across arbitrary prompts.
- MLX Ring used TCP on one Thunderbolt 5 connection. The input worker ran layers 0–20. The output worker ran layers 21–39 plus the two-token prediction head. The signed deployment reserved 67,584 positions. Nano bounds input plus output to 65,664. The checkpoint was [NemoChonk Nano 95B A7B oQ4e MTP](https://huggingface.co/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp). Both Macs kept the original checkpoint on disk.
- The output worker measured **27,499,356,848 → 27,096,703,664 weight bytes**, saving 384 MiB by repacking its separate draft input table. The input worker measured 28,453,050,584 bytes with the option on. These are model weight counts, separate from process memory, Metal allocations and cache storage.
- The 64K checkpoint retained 432,753,664 bytes on the output worker and 350,637,056 bytes on the input worker. We used a 512 MiB limit per worker and a 2,048 MiB reserve. The 8K run used an eight-second expiry to test expiration. The others used 300 seconds.
- The paired worker counters showed no new system swapouts during the four groups of fill, follow-up and repeat requests. **Model loading did incur system swapouts** on the input Mac. For example, its counter advanced by 86,236 pages of 16 KiB (1.32 GiB) during the initial control load. We did not enable SSD expert offload. These system counters do not establish full model residency.
- The [tested fork](https://github.com/irradiate-cyber/omlx/commit/50f93a744affdd8a255c2392ae2afc9bc3d4f401) ran from the existing Mac QA environments. The control and first mismatch check preceded final changes to the settings form and preflight validation. They used the same worker code. The UI test covered the active deployment on the coordinator and an SSH-launched peer. We did not test fresh pairing, RDMA, agent clients or the standalone runner in these timings.

## Check that a hit is safe to use

The coordinator stores the length and a digest of one explicitly approved public opening. Any client of that deployment can reuse it. **Never approve confidential instructions or code.** Requests supply the prompt again. The two workers compare token IDs and agree on reuse before processing the suffix.

- An 8K follow-up with a changed opening caused one eviction per worker. Both reported zero reused tokens and zero retained bytes. That trial used the initial 384 MiB cache limit.
- After the eight-second expiry, the next matching request used zero cached IDs, then filled the cache again.
- With a deliberately conservative 8,192 MiB free-memory reserve, both workers declined caching on two matching 8K requests. Inference still answered both correctly. This exercises admission under a stricter reserve without creating real memory pressure. Simulated pressure and one-sided disagreement are covered separately in the fork tests.
- The live admin API rejected a missing login, a path outside the registered inventory and invalid inputs. Editing a signed prefix length or retention time required a fresh preview.

<details>
<summary>Before and after in the native Cluster dashboard</summary>

Before the change

![Earlier serving controls, fixed prediction on a 21/19 pair](before.png)

After applying the signed plan and reloading the page

![Four-bit prediction on, 16,256 public tokens, 512 MiB per Mac, 300 seconds](enabled.png)

</details>

## Recreate the public coding prompts

Use the same MLX-LM environment and checkpoint as the paired deployment. The generator needs only the local tokenizer. It checks the formatted lengths and fingerprints, writes an OpenAI-compatible request to standard output and sends nothing. Run once per input size (8192, 16384, 32768 or 65536).

```bash
MODEL="$HOME/.lmstudio/models/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp"
L=8192
python3 prompts.py "$MODEL" "$L" trace > trace.json
python3 prompts.py "$MODEL" "$L" fix > fix.json
python3 -c 'import json,sys; sys.stdout.write(json.load(open("trace.json"))["messages"][0]["content"])' > public-example.txt
echo "$((L-128))"
```

Use the contents of `public-example.txt` in **Set up public prefix** with **User** and **Low**. Set the token limit to the number printed by the last command. This selects only the shared opening, ending 128 IDs before either prompt ends. Check the proposed split, then apply the plan. If necessary, set the request model name to the ID listed by your coordinator.

Send `fix.json`, `trace.json`, then `fix.json` through the coordinator’s existing authenticated `POST /v1/chat/completions` interface. The fix should return `(n + 11) // CAPACITY`. The trace should return `41`. Check worker counters for zero, then two hits of the approved length. Clear the test prefix when finished.
