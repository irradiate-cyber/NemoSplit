# NemoSplit

**Run NemoChonk Nano 95B on two Apple silicon Macs over a single Thunderbolt 5 cable.** Each Mac holds about 26.64 GB of text weights. Rank 0 runs the embeddings and layers 0–19. Rank 1 runs layers 20–39 and the output head. TCP works on its own. With RDMA enabled, MLX's JACCL backend carries the tensors and token replies while TCP coordinates the run.

[![A cat stretched across two Mac Studios, each holding 20 layers](assets/nemosplit.jpg)](https://www.irradiatellc.com/blog)

[Read the Irradiate blog](https://www.irradiatellc.com/blog) · [Get the matching MLX checkpoint](https://huggingface.co/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp) · [Apple’s distributed inference research](https://machinelearning.apple.com/research/mlx-distributed-inference)

This is an experimental, standalone text runner. The reference pair used two 36 GiB M4 Max Mac Studios, matching macOS 27.3.1 builds, MLX 0.32.5 and oMLX 0.8.8. Vision, multi-token prediction and SSD expert offloading were disabled. A fresh install on an independent pair is still untested. The optional `exo` command depends on a separate experimental fork. The commands below work independently of EXO.

## Before you start

- Use a direct Thunderbolt 5 cable between trusted Macs. Keep Thunderbolt Bridge active. Both ends need different link-local `169.254.x.x` addresses on `bridge0`. The worker binds TCP 52416 on that interface for a single peer. Traffic is unencrypted and a source address check does not authenticate the peer. Use nonsensitive prompts. Do not expose the port to the internet.
- Keep memory free for macOS, caches and temporary buffers. Close idle model servers. If system memory pressure or swapouts rise, stop and investigate. The guard samples system counters and cannot prove continuous RAM residency.
- Place the **same complete checkpoint revision** on both Macs. Each needs roughly 58.5 GB of disk space for weights, plus space for setup. Compare file checksums if the copies came from different sources. The runner checks the layout, which covers metadata only. The model download is separate. Use the following exact folder, with `config.json`, the tokenizer, index and all shards directly inside it.

```text
~/.lmstudio/models/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp
```

## 1. Enable RDMA on both Macs

For TCP only, skip this step. Save work and restart one Mac at a time. Keep a display and keyboard handy for the first sign-in. On our pair, searching System Settings for **RDMA** opened **Privacy & Security → Developer Tools → RDMA over Thunderbolt**. Turn it on, choose **Turn On & Restart**, then verify the switch stayed on.

On supported systems without the switch, follow [MLX’s Recovery instructions](https://ml-explore.github.io/mlx/build/html/usage/distributed.html#enabling-rdma). Shut down the Mac, hold the power button until startup options appear, choose **Options → Continue**, then **Utilities → Terminal**. Run `rdma_ctl enable` there and reboot. See also [Apple TN3205](https://developer.apple.com/documentation/technotes/tn3205-low-latency-communication-with-rdma-over-thunderbolt).

## 2. Install on a fresh pair

Use a native arm64 zsh Terminal as your normal user on each Mac. The installer downloads a checked uv archive, Python, pinned packages and a checked oMLX archive. Review [the installer](runtime/setup.zsh) first. It creates a private runtime in `~/Applications/NemoSplit`. The benchmark code goes in `~/Applications/NemoRDMA`. Use the same Git revision on both Macs. If those directories already exist, inspect them before proceeding. Setup leaves an existing runtime alone.

```zsh
git clone https://github.com/irradiate-cyber/NemoSplit.git
cd NemoSplit
git rev-parse HEAD
shasum -a 256 -c SHA256SUMS
```

Stop on any mismatch. Run **one** setup command on each Mac from the checkout root. On the worker, run

```zsh
zsh -f runtime/setup.zsh worker
```

On the controller, run

```zsh
zsh -f runtime/setup.zsh controller
```

Check that the layout digests match and both installations verified Metal. On both Macs, install the benchmark files from the same checkout.

```zsh
mkdir -m 700 "$HOME/Applications/NemoRDMA" &&
  cp runner/*.py "$HOME/Applications/NemoRDMA/"
```

The generated `.command` launchers run the original TCP-only runtime. Use the following Terminal commands for the comparison.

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

Start each command on the **worker first**, then on the controller within four minutes. Wait for both commands to finish before moving on. If one side fails, stop the other with Control-C. Use a fresh alphanumeric tag for each comparison. Keep it identical on the two Macs and across both transports.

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

For the short benchmark, two warmups precede five 42-token gardening prompts capped at 128 generated tokens.

```zsh
"$PY" -Bsu launch.py bench "$RANK" "$PEER" "$MODE" "$TAG"
```

For the long benchmark, use the script below. It runs a 512-token warmup and one retrieval test each at 8K, 16K, 32K and 64K with a 67,584-token window and a 96-token reply cap. The shorter `launch.py recall` command only runs 8K and 16K. Leave Python assertions enabled.

```zsh
PYTHONPATH=.:../NemoSplit MLX_METAL_FAST_SYNCH=0 EXO_FAST_SYNCH=false HF_HUB_OFFLINE=1 \
  "$PY" -Bsu long20.py "$RANK" "$MODE" "$TAG" "${LOCAL:?}" "${PEER:?}"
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

## Offline tests and dependencies

From the checkout root, with Python 3.12 and NumPy installed, run

```zsh
python3 -B -m unittest discover -s runner/tests -v
```

These tests use local sockets, synthetic data and simulated MLX devices. A real two-Mac run is required to validate Metal, memory headroom and RDMA. The long benchmark checks a six-module source hash to preserve comparability with the reference code.

The installer fetches the decoder from [oMLX 0.8.8](https://github.com/jundot/omlx/tree/9e7ef0703f902d0bbcdd5e61f707aef590cc9359/omlx/patches/mistral_large5) and retains its [license](https://github.com/jundot/omlx/blob/v0.8.8/LICENSE) and [NOTICE](https://github.com/jundot/omlx/blob/v0.8.8/NOTICE). Other dependencies include [MLX](https://github.com/ml-explore/mlx), [MLX-LM](https://github.com/ml-explore/mlx-lm), [MLX-VLM](https://github.com/Neywa-Labs/mlx-vlm) and [uv](https://github.com/astral-sh/uv). Review the [model terms](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md) separately. This repository contains no model weights or installed runtime.
