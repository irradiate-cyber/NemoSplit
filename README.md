# NemoSplit

**Run NemoChonk Nano 95B on two Apple silicon Macs over a single Thunderbolt 5 cable.** With the default split, each Mac holds about 26.64 GB of text weights. Rank 0 runs the embeddings and layers 0–19. Rank 1 runs layers 20–39 and the output head. TCP works on its own. With RDMA enabled, MLX's JACCL backend carries the tensors and token replies while TCP coordinates the run.

[![A cat stretched across two Mac Studios, each holding 20 layers](assets/nemosplit.jpg)](https://www.irradiatellc.com/blog/i-ran-nemochonk-95b-on-two-mac-studios-over-thunderbolt-5)

[Read the two-Mac write-up](https://www.irradiatellc.com/blog/i-ran-nemochonk-95b-on-two-mac-studios-over-thunderbolt-5) · [Get the matching MLX checkpoint](https://huggingface.co/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp) · [Apple’s distributed inference research](https://machinelearning.apple.com/research/mlx-distributed-inference)

The reference pair used two 36 GiB M4 Max Mac Studios, matching macOS 27.3.1 builds, MLX 0.32.5 and oMLX 0.8.8. Vision, multi-token prediction and SSD expert offloading were disabled. A fresh install on an independent pair is still untested.

## Choose how to run

Start with the [standalone setup](#2-install-on-a-fresh-pair) for the original runner. If you want the changes proposed upstream, use **one** of these commands from the NemoSplit checkout on each Mac. Each installs a separate source build under `~/Applications/NemoSplit-Forks/`. Both are experimental. Neither starts a server or changes your existing apps.

| Optional build | Install on both Macs | Included changes |
| --- | --- | --- |
| [oMLX PR #6981](https://github.com/jundot/omlx/pull/6981) | `bash setup.sh omlx` | [Dashboard setup for 4-bit prediction and a shared public prefix in RAM](integrations/README.md#configure-nemochonk-in-omlx) · [Patch](integrations/omlx.patch) |
| [EXO PR #2656](https://github.com/exo-explore/exo/pull/2656) | `bash setup.sh exo` | [Native decoder, 20/20 placement and bounded prompt processing](integrations/exo.patch) |

See [requirements, source-only setup and validation](integrations/README.md) first. Add `--check` to inspect prerequisites without installing. Keep only one model workload running at a time on a 36 GiB pair.

- **Standalone runner.** [Compare TCP and RDMA through 64K input tokens](benchmarks/README.md). In five matched short trials, median generation rose from 14.59 to 26.19 tok/s with RDMA.
- **[Download the experimental oMLX fork (source ZIP)](https://github.com/irradiate-cyber/omlx/archive/adadb510f820abbd6400947fe1bf75160cbd7dbe.zip).** This separate build splits NemoChonk inside oMLX’s cluster pipeline. [Get the source](#test-the-omlx-fork) or [compare prediction settings at 8K–64K](benchmarks/dashboard/prediction/README.md).
- **[Test the native EXO candidate](benchmarks/exo-native/README.md).** The [proposed EXO model family](https://github.com/exo-explore/exo/pull/2656) loads only the layers assigned to each Mac. The separate two-Mac test sends activations across Thunderbolt Bridge and checks text retrieval through 65,536 input tokens. Dashboard and server validation are separate steps.
- **[EXO NemoLab](extras/exo-lab/README.md).** This optional web panel uses a separate, modified copy of EXO 1.0.71 with configurable layer placement, TCP over Thunderbolt Bridge and either 32K or 64K total context. It buffers each answer until the worker confirms completion. It leaves the upstream EXO app unchanged and adds no native model picker support.
- **[Serve NemoSplit over HTTPS](extras/exo-lab/NETWORK.md#direct-https-for-a-trusted-lan).** Use the controller’s OpenAI-compatible `/v1/models` and `/v1/chat/completions` endpoints. For sessions longer than the default idle timeout, see [keep-loaded mode](#keep-nemosplit-loaded).

[![Live Safari session showing NemoSplit Lab answering that two Macs with 20 layers each run 40 layers](benchmarks/exo/panel.jpg)](benchmarks/README.md#web-panel-and-exo-api)

The Safari request above generated 76 tokens at **18.53 tok/s**. [See the controller and worker screenshots](benchmarks/README.md#the-same-safari-request-on-both-macs).

## Before you start

- Use a direct Thunderbolt 5 cable between trusted Macs. Keep Thunderbolt Bridge active. Both ends need different link-local `169.254.x.x` addresses on `bridge0`. The worker binds TCP 52416 on that interface for a single peer. Traffic is unencrypted and a source address check does not authenticate the peer. Use nonsensitive prompts. Do not expose the port to the internet.
- Keep memory free for macOS, caches and temporary buffers. Close idle model servers. If system memory pressure or swapouts rise, stop and investigate. The guard samples system counters and cannot prove continuous RAM residency.
- Place the **same complete checkpoint revision** on both Macs. Each needs roughly 58.5 GB of disk space for weights, plus space for setup. Compare file checksums if the copies came from different sources. The runner checks the layout, which covers metadata only. The model download is separate. Use the following exact folder, with `config.json`, the tokenizer, index and all shards directly inside it.

```text
~/.lmstudio/models/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp
```

To download it, [install the Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) and run this on each Mac. The command pins one revision so both Macs get the same files. If a download stops early, run it again.

```zsh
hf download mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp \
  --revision 61c1d01de54b593656b7120aadff1bf0b321c20f \
  --local-dir "$HOME/.lmstudio/models/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp"
```

**Did you download the model before December 22, 2026?** Two weight files were replaced that day. The old and new files have the same names, sizes and layout, so setup can't tell them apart. Run this in the model folder on both Macs.

```zsh
shasum -a 256 model-00001-of-00012.safetensors
```

The pinned revision starts with `389da715`. The older one starts with `a6df73fe`. If either Mac has the older file, run the download command on that Mac.

## 1. Enable RDMA on both Macs

For TCP only, skip this step. Save work and restart one Mac at a time. Keep a display and keyboard handy for the first sign-in. On our pair, searching System Settings for **RDMA** opened **Privacy & Security → Developer Tools → RDMA over Thunderbolt**. Turn it on, choose **Turn On & Restart**, then verify the switch stayed on. [Watch Apple demonstrate the switch at 7:11](https://developer.apple.com/videos/play/wwdc2026/233/?time=431).

On supported systems without the switch, follow [MLX’s Recovery instructions](https://ml-explore.github.io/mlx/build/html/usage/distributed.html#enabling-rdma). Shut down the Mac, hold the power button until startup options appear, choose **Options → Continue**, then **Utilities → Terminal**. Run `rdma_ctl enable` there and reboot. See also [Apple TN3205](https://developer.apple.com/documentation/technotes/tn3205-low-latency-communication-with-rdma-over-thunderbolt).

## 2. Install on a fresh pair

Open a native arm64 Terminal as your normal user on each Mac. Run these commands on both and confirm the Git revisions match.

```zsh
git clone https://github.com/irradiate-cyber/NemoSplit.git
cd NemoSplit
git rev-parse HEAD
```

Review the [guided setup](setup.sh) and [runtime installer](runtime/setup.zsh). For a read-only preflight, run `bash setup.sh worker --check` or `bash setup.sh controller --check` on the corresponding Mac. This checks local files and reports the bridge address if available. Step 4 tests the connection between Macs.

Run **one command on each Mac** from the checkout root. Choose the last row for the optional web panel.

| Mac | Setup command |
| --- | --- |
| Worker, rank 1 | `bash setup.sh worker` |
| Controller, rank 0 | `bash setup.sh controller` |
| Controller, rank 0 with EXO NemoLab | `bash setup.sh controller --with-exo-lab` |

Setup verifies `SHA256SUMS` and checks that the default model folder above has every weight file. It downloads uv, Python, pinned packages and oMLX for a private runtime under `~/Applications/NemoSplit` and installs the benchmark scripts under `~/Applications/NemoRDMA`. It reuses matching installations and stops on conflicting files. The optional lab creates `~/Applications/EXO-NemoLab` and stops if that path exists. Setup leaves network settings alone and starts no listeners.

### Start a TCP chat

Check that both fresh installs printed matching layout digests and verified Metal. Keep both terminals open. The installer fills in the addresses for the other Mac. Use the **standalone TCP chat** lines in this order.

1. Copy the controller’s printed `Start-Worker.command` line to the **worker** and run it.
2. Within four minutes, copy the worker’s printed `Ask-Controller.command` line to the **controller** and run it. Enter prompts there. Submit a blank line to end the session.
3. If the addresses change, run `bash setup.sh worker --check` on the worker and `bash setup.sh controller --check` on the controller to refresh the commands. If no usable bridge address appears, check the cable and step 3.

For a TCP chat, you can stop here. Steps 3–6 cover manual link checks, RDMA and benchmarking. For the optional web panel, use the separate [lab startup guide](extras/exo-lab/README.md#start-a-session) in place of the chat commands.

### If setup stops

Setup never deletes or overwrites an earlier installation. If it finds an incomplete or different one, it prints a `mv` command that moves the folder aside. Run that command, then run the same setup command again. You'll also see this when you update from an earlier version of NemoSplit. Benchmark results stay in the `results` folder inside the moved `NemoRDMA` folder.

If the EXO lab was the part that stopped, move only `~/Applications/EXO-NemoLab`, then rerun `bash setup.sh controller --with-exo-lab`. The main runtime is reused.

### Query from another computer

The lab listens on the controller’s loopback address by default. Use [an existing SSH tunnel or the opt-in HTTPS API](extras/exo-lab/NETWORK.md) to query it from another computer. Starting HTTPS mode disables the panel for that session.

### Keep NemoSplit loaded

The lab stops after 165 idle seconds by default. For [keep-loaded mode](extras/exo-lab/README.md#keep-the-model-loaded), use the same revision on both Macs and add `--keep-loaded` to both launch commands. Keep both terminals open. Memory guards and peer failures can still stop the session. Restart both processes after a reboot.

We verified HTTPS chat on a local prototype. The packaged [LAN server](extras/exo-lab/NETWORK.md#direct-https-for-a-trusted-lan) still needs the same two-Mac LAN test. The optional `--prefill pipeline` flag overlaps successive prompt chunks. [See the separate time-to-first-token measurements](benchmarks/experiments/README.md#repeat-with-the-integrated-tcp-runner).

## 3. Connect the pair

Keep one zsh session open on each Mac. Run this block on both. Note the displayed address on each Mac before answering the prompt with the **other Mac’s bridge address**. The worker should print rank 1 and the controller rank 0. After reboot, check both addresses again.

```zsh
cd "$HOME/Applications/NemoRDMA"
umask 077
PY=../NemoSplit/venv/bin/python
RANK=$(cat ../NemoSplit/rank.txt)
LOCAL=$(ipconfig getifaddr bridge0)
echo "Rank $RANK on $LOCAL"
read 'PEER?Other Mac bridge0 IPv4 address > '
route -n get "$PEER"
```

Confirm the route uses `bridge0`. If you want RDMA, run these checks on each Mac.

```zsh
ibv_devices
ibv_devinfo -v
"$PY" -Bs launch.py check
```

Look for `PORT_ACTIVE` and an IPv4-mapped GID on the physical RDMA port. If multiple ports are active, set `NEMO_RDMA_DEVICE` to the device connected to the peer on that Mac, for example `export NEMO_RDMA_DEVICE=rdma_en4`. If the check passes, proceed to step 4.

### Only if the active port lacks an IPv4-mapped GID

Our Ethernet DHCP leases and bridge addresses did not give the physical port an IPv4 mapping. [MLX 0.32.5 needs one](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/distributed/jaccl/lib/jaccl/rdma.cpp#L202-L229). Check `ifconfig` and `netstat -rn -f inet` on both Macs. Choose two unused host addresses on the same dedicated /30 subnet that does not overlap your LAN, VPN or bridge routes. Stop if you cannot verify those conditions. Use the interface corresponding to the active RDMA device on each Mac, for example `en4` for `rdma_en4`. Only add an alias if you need it.

```zsh
read 'PORT_IF?Physical Thunderbolt interface on this Mac > '
read 'TEMP_IP?Verified unused /30 host IPv4 for this Mac > '
ifconfig "${PORT_IF:?}"
sudo /sbin/ifconfig "${PORT_IF:?}" inet "${TEMP_IP:?}" netmask 255.255.255.252 alias
"$PY" -Bs launch.py check
```

Keep `LOCAL` and `PEER` set to the bridge addresses. Remove the alias at the end, including after a failed run. See step 6.

## 4. Run one command at a time

Start each command on the **worker first**, then on the controller within four minutes. Wait for both commands to finish before moving on. If one side fails, stop the other with Control-C. Use a fresh tag of 1–48 ASCII letters or digits for each comparison. The long run refuses to replace an existing rank file. Keep it identical on the two Macs and across both transports.

```zsh
TAG=pair01
MODE=tcp
```

Check the connection before loading weights, then try a four-layer probe. The probe tests communication and cannot demonstrate answer quality.

```zsh
"$PY" -Bsu launch.py link "$RANK" "$PEER" "$MODE"
"$PY" -Bsu launch.py probe "$RANK" "$PEER" "$MODE"
```

For an interactive text session, run the following on both sides, type at the controller, and finish with a blank line. Skip this step for a benchmark-only run.

```zsh
"$PY" -Bsu launch.py chat "$RANK" "$PEER" "$MODE"
```

### Overlap long prompts over TCP

[On two M4 Max Macs](benchmarks/experiments/README.md), median time to the first token fell from 29.68 to 13.02 seconds for an 8,192-token prompt. The same generated token IDs appeared in both schedules. There was no benefit at 128 tokens.

For long prompts, start **both Macs** with the following command instead of the chat command above. Use the same release on both. The 20/20 layer split and the memory guards stay in effect.

```zsh
"$PY" -Bsu launch.py chat "$RANK" "$PEER" tcp --prefill pipeline
```

While rank 1 processes the first 128 tokens, rank 0 computes the next chunk. Rank 0 checks the previous reply before sending another chunk and waits for the final token before decoding. This can shorten the wait for a first token. A short prompt that fits in one chunk has no work to overlap. Omit the flag for serial execution. The fixed benchmark preset uses serial prefill. RDMA pipelining is experimental. For the standalone TCP launchers, set `NEMO_PREFILL=pipeline` on both sides.

To compare schedules with fresh caches and the same loaded model, run this from the repository root on both Macs, worker first. The test needs the standard installation and checkpoint. It checks exact input and generated token digests across schedules and stops on a recall failure.

```zsh
~/Applications/NemoSplit/venv/bin/python -Bsu benchmarks/prefill.py "$RANK" "$PEER"
```

### Configure your session

Use the same `--cut`, `--context`, `--prefill` and `--keep-loaded` settings at startup on both Macs. The default cut is 20. A cut of 19 puts layers 0–18 on the controller and 19–39 on the worker. The allowed cuts are 18 through 22. Uneven splits change per-Mac memory needs, especially on the worker at 18. Check admission before relying on them. Changing the split or window requires unloading both stages.

```zsh
"$PY" -Bsu launch.py chat "$RANK" "$PEER" tcp --context 65536 --cut 20 --prefill pipeline --keep-loaded
```

The controller also accepts `--temperature 0.6 --top-p 0.9` for sampling. Leave temperature at zero for greedy decoding. A blank line ends the chat. Keeping the model loaded disables the idle timer, while the pressure and swapout checks stay active.

For browser conversations, reasoning effort, function calls and LAN clients, use [the opt-in Lab](extras/exo-lab/README.md). Its controls apply to one active session. Launch settings stay local, and tool execution belongs to the client. The API defaults to loopback.

### Short benchmark

For the short benchmark, two warmups precede five 42-token gardening prompts capped at 128 generated tokens. [Copy the exact prompts and check the settings](benchmarks/README.md#copy-the-test-prompts).

```zsh
"$PY" -Bsu launch.py bench "$RANK" "$PEER" "$MODE" "$TAG"
```

For the long benchmark, use the script below. It runs a 512-token warmup and one retrieval test each at 8K, 16K, 32K and 64K with a 67,584-token window and a 96-token reply cap. The shorter `launch.py recall` command only runs 8K and 16K. Leave Python assertions enabled.

```zsh
"$PY" -Bsu launch.py long "$RANK" "$PEER" "$MODE" "$TAG"
```

Now set `MODE=rdma` on **both Macs**, keeping the same tag. Repeat the link, probe and both benchmark commands. On both terminals confirm `JACCL verified` and `Link check passed rdma` before proceeding. Look for nonzero JACCL model frames during inference. A failed RDMA check stops the run. The reference pair sent 544 model frames at 64K. The expected retrieval answer is “violet compass.”

## 5. Compare the measurements

On the controller, the short benchmark saves two files. For the long comparison, copy the worker’s `pair01-tcp-rank1.jsonl` and `pair01-rdma-rank1.jsonl` from its `~/Applications/NemoRDMA/results/` into the controller's corresponding directory alongside the rank 0 files. Substitute your tag if different. Use an existing trusted transfer method such as AirDrop. Run on the controller only.

```zsh
"$PY" -B compare.py "results/${TAG}-tcp.jsonl" "results/${TAG}-rdma.jsonl"
"$PY" -B compare_long.py results --tag "$TAG"
```

The short comparison uses the medians of matched trials. The long comparison checks all four logs, including matching token digests, frame counts, memory counters and the bytes sent and received. Keep generation throughput separate from first-token and full-answer times. Run another pair with a new tag and reversed transport order to check for warmup effects.

## 6. Clean up

End both processes. Only if you added the temporary address in step 3, verify the variables still identify that address and port in the same terminal, then run the following on that Mac.

```zsh
sudo /sbin/ifconfig "${PORT_IF:?}" inet "${TEMP_IP:?}" -alias
ifconfig "$PORT_IF"
```

This removes only the alias. The macOS RDMA switch stays on. The scripts leave model files, network settings and the firewall alone.

## Test the oMLX fork

**For coding agents**, open the [Cluster dashboard controls](integrations/README.md#configure-nemochonk-in-omlx). With a 21/19 split, you can request more resident memory for the input Mac and save memory on the predicting Mac with a 4-bit draft table. The prediction cache and first-step reuse controls reduce repeated work within one answer. Separately, the shared prefix lets both Macs reuse a fixed public opening across requests. Only approve text every client may see. These options start off and apply only to the oMLX fork.

The [oMLX source on GitHub](https://github.com/irradiate-cyber/omlx/tree/adadb510f820abbd6400947fe1bf75160cbd7dbe) contains our proposed change in [upstream PR #6981](https://github.com/jundot/omlx/pull/6981). Run `bash setup.sh omlx` for a separate build of the fork. The `worker` and `controller` commands install the standalone NemoSplit runtime. To inspect the fork without building it, download the ZIP above or run these commands in a fresh directory on each Mac.

```zsh
git clone --no-checkout https://github.com/irradiate-cyber/omlx.git omlx-nano
git -C omlx-nano switch --detach adadb510f820abbd6400947fe1bf75160cbd7dbe
git -C omlx-nano rev-parse HEAD
```

Check that both Macs print the full revision above. The fork uses MLX 0.33.0 and runs separately from the standalone install. Compare [the four prediction settings at 8K through 64K](benchmarks/dashboard/prediction/README.md) and [earlier cold and warm prefix timings](benchmarks/dashboard/public-prefix/README.md).

**Earlier dashboard API tests on [63b80ab](https://github.com/irradiate-cyber/omlx/tree/63b80ab8f254ef8979d5384b2a30936a5f40a208).** The paired Macs loaded, unloaded and reloaded the model through the cluster API. Two uncached 65,536-token prompts returned the correct answers over TCP. First tokens took 131.35 and 131.02 seconds, followed by 41.18 and 39.57 tok/s. The coordinator needed Aggressive memory policy on this pair. Both workers stayed on Balanced. [See the settings, failed attempts, prompt generator and trial data](benchmarks/dashboard/README.md). We tested through a separate HTTPS adapter. The visual wizard, sustained concurrency and recovery after restart remain unverified.

**Earlier direct benchmark.** To reproduce the original decoder timings on oMLX revision `272b644`, follow the [two-Mac benchmark guide](benchmarks/upstream/README.md). The guide creates an isolated oMLX checkout and requires the complete checkpoint on both Macs.

We tested the oMLX planner, layer loader and text decoder directly on two 36 GiB M4 Max Mac Studios. Each Mac loaded 20 distinct decoder layers plus its own embedding and output head. [See timings, screenshots and trial data for TCP, RDMA and single-Mac SSD offload](benchmarks/upstream/RESULTS.md). The paired tests used no SSD expert offload. Some cold loads hit memory guards.

## Downloads and references

- [NemoChonk Nano 95B oQ4e on Hugging Face](https://huggingface.co/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp/tree/main) · Full MLX checkpoint for both Macs.
- [oMLX 0.8.8](https://github.com/jundot/omlx/releases/tag/v0.8.8) · Source of the decoder used by NemoSplit.
- [EXO 1.0.71](https://github.com/exo-explore/exo/releases/tag/v1.0.71) · Upstream release used by the [optional lab](extras/exo-lab/README.md).
- [Apple’s RDMA switch walkthrough](https://developer.apple.com/videos/play/wwdc2026/233/?time=431) · [MLX Recovery instructions](https://ml-explore.github.io/mlx/build/html/usage/distributed.html#enabling-rdma) · [Apple’s Mac Studio research](https://machinelearning.apple.com/research/mlx-distributed-inference).

## Offline tests and dependencies

From the checkout root, with Python 3.12 and NumPy installed, run

```zsh
python3 -B tests/test_setup.py -v
python3 -B tests/test_integrations.py -v
python3 -B -m unittest discover -s runner/tests -v
```

The setup tests use temporary folders and simulated macOS commands. The runner tests use local sockets, synthetic data and simulated MLX devices. A real two-Mac run is required to validate Metal, memory headroom and RDMA. The long benchmark checks a six-module source hash to preserve comparability with the reference code.

The installer fetches the decoder from [oMLX 0.8.8](https://github.com/jundot/omlx/tree/9e7ef0703f902d0bbcdd5e61f707aef590cc9359/omlx/patches/mistral_large5) and retains its [license](https://github.com/jundot/omlx/blob/v0.8.8/LICENSE) and [NOTICE](https://github.com/jundot/omlx/blob/v0.8.8/NOTICE). Other dependencies include [MLX](https://github.com/ml-explore/mlx), [MLX-LM](https://github.com/ml-explore/mlx-lm), [MLX-VLM](https://github.com/Neywa-Labs/mlx-vlm) and [uv](https://github.com/astral-sh/uv). Review the [model terms](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md) separately. This repository contains no model weights or installed runtime.
