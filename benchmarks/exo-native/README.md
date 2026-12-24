# Check the native EXO decoder on two Macs

This test uses the [EXO source at d98e83c](https://github.com/irradiate-cyber/exo/tree/d98e83c6292b36a228700f3d1b6f86de9a9c6865) from [upstream PR #2656](https://github.com/exo-explore/exo/pull/2656). Each Mac loads 20 different layers of the same oQ4e text model. The first holds the input embedding and the second holds the output head. The test uses MLX ring over **TCP** on Thunderbolt Bridge. It needs no RDMA aliases.

The [test program](https://github.com/irradiate-cyber/exo/blob/d98e83c6292b36a228700f3d1b6f86de9a9c6865/src/exo/worker/engines/mlx/models/mistral_large5/tests/bridge.py) calls the EXO model family's loader and decoder directly. It sends each chunk through the two stages in sequence. It bypasses EXO discovery, scheduling, overlapping prefill, the dashboard and the HTTP server. [NemoSplit Lab](../../extras/exo-lab/README.md) runs a separate controller.

## Results on the reference pair

**[EXO d98e83c](https://github.com/irradiate-cyber/exo/commit/d98e83c6292b36a228700f3d1b6f86de9a9c6865) · 24 December 2026**

Two M4 Max Mac Studios with 36 GiB each, macOS 27.3.1, one Thunderbolt 5 cable, MLX ring TCP, Python 3.12.16, MLX 0.32.5 and mlx-lm 0.32.2. Each Mac loaded 20 layers and reported 26,641,638,860 active MLX bytes. Both ran the same oQ4e checkpoint with text only and no expert offload.

| Formatted input | First token | Generation | Output incl. EOS | MLX peak GB, input / output Mac |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 19.38 s | 30.67 tok/s | 33 | 27.27 / 27.26 |
| 16,384 | 38.46 s | 32.34 tok/s | 33 | 27.34 / 27.33 |
| 32,768 | 81.80 s | 32.28 tok/s | 33 | 27.41 / 27.41 |
| 65,536 | 176.16 s | 30.64 tok/s | 33 | 27.59 / 27.58 |

One pass per length in ascending order, with fresh caches. The first-token time on rank 0 includes processing the prompt and excludes loading. Generation counts all tokens after the first, including reasoning and the end token. It includes synchronization and guard overhead. Peak MLX allocations use decimal GB.

Both stages agreed on every generated token and returned the expected two-word phrase at each length. All eight local cache offsets matched the prompt plus generated tokens minus one. Both processes exited successfully. This is a direct model-family test. It bypasses EXO’s scheduler, dashboard, HTTP API and overlapping prefill.

Both used `--long --memory-guard process`. Neither Mac recorded a new system swapout or worker swap-in during this run. The lowest estimated headroom was 4.65 GB on the input Mac and 5.15 GB on the output Mac. The 16 MiB system allowance went unused. These measurements cannot establish continuous residency or attribute earlier swapouts to a particular process.

Full output token hashes differed from the earlier standalone NemoSplit reference at 8,192 input tokens. The two EXO stages still matched each other and retrieved the right phrase.

[Summary screenshot](summary.jpg) · [Input stage](rank0.jpg) · [Output stage](rank1.jpg) · [CSV](summary.csv) · [JSON](summary.json)

The screenshots show the summary and selected lines from each worker’s log. The earlier strict trials stopped during loading or 8K prompt processing. Reversing which Mac ran the input stage helped both workers finish loading. The successful trial kept that assignment. These measurements reflect one run, not a reliability study.

## Prepare both Macs

The example uses the standalone NemoSplit Python 3.12 environment to import just the EXO model family. The optional EXO application build uses its own Python 3.13 environment and different locked MLX dependencies. A pass here covers the decoder and network boundary only.

Use the [NemoSplit runtime and checkpoint](../../README.md#2-install-on-a-fresh-pair) on both machines. Stop any other model workloads. Use a trusted direct cable and nonsensitive inputs. The test opens a temporary, unencrypted connection between the two link-local addresses. On each Mac, run in zsh from a directory where you can create a new checkout.

```zsh
git clone https://github.com/irradiate-cyber/exo.git exo-nano-test
cd exo-nano-test
git switch --detach d98e83c6292b36a228700f3d1b6f86de9a9c6865
git rev-parse HEAD
NS="$HOME/Applications/NemoSplit"
PY="$NS/venv/bin/python"
MODEL="$HOME/.lmstudio/models/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp"
if [[ -s "$NS/model-dir.txt" ]]; then MODEL=$(cat "$NS/model-dir.txt"); fi
test -x "$PY" && test -f "$MODEL/model.safetensors.index.json" && echo "Runtime and model index found"
ipconfig getifaddr bridge0
sysctl kern.memorystatus_vm_pressure_level
```

Check that both Macs printed the success message, the revisions match, both pressures are 1 and the addresses are different and start with `169.254.`. Use an unused port on both hosts. Leave the pressure and swapout checks enabled. Each Mac needs at least 28.5 GB of available memory by the harness estimate before loading. If one stage stops, let both processes exit before retrying.

## Choose a memory guard

Both Macs must use the same mode. The default `strict` mode stops on any new macOS swapout, even one caused by a background application. Both modes require normal memory pressure. Both keep the zero-swapout rule until both stages have finished loading.

To reproduce the guarded test, add `--memory-guard process` immediately after `--long` on **both** Macs. During inference this mode requires at least 2 GB of estimated available memory. It allows a cumulative maximum of 16 MiB in system swapouts per Mac and stops at the third sample interval with an increase. Quiet intervals and new prompts do not reset the counts. A new worker swap-in stops the test at any stage, as does a missing or regressing counter.

The harness checks between 128-token prompt chunks, every 16 generated tokens and at stage boundaries. `system_swapout_bytes` covers the entire Mac. `worker_swapin_bytes` uses macOS task accounting for pages the worker retrieved from previously swapped memory. Neither identifies the owner of outgoing pages. A zero worker delta alone cannot prove continuous residency.

## Run the pair

On each Mac enter the same two addresses in the same order. Use rank 0 on the first Mac and rank 1 on the second. Start both commands close together. Keep the two log files for comparison.

```zsh
read "FIRST?First Mac bridge0 IPv4 address: "
read "SECOND?Second Mac bridge0 IPv4 address: "
read "RANK?This Mac's rank (0 or 1): "
PORT=52416
LOG_DIR=$(mktemp -d "$HOME/exo-nano.XXXXXXXX") || exit 1
echo "$LOG_DIR"
set -o pipefail
PYTHONPATH="$PWD/src/exo/worker/engines/mlx/models" HF_HUB_OFFLINE=1 \
  caffeinate -i "$PY" -Bsu -m mistral_large5.tests.bridge \
  --model "$MODEL" --hosts "$FIRST" "$SECOND" --port "$PORT" \
  --rank "$RANK" --long 2>&1 | tee "$LOG_DIR/rank$RANK.log"
rc=$?
printf 'PROCESS_EXIT %s\n' "$rc" | tee -a "$LOG_DIR/rank$RANK.log"
```

Each prompt hides the phrase “violet compass” before many unrelated records, then asks for it at the end. The script checks the formatted token IDs against the original NemoSplit prompts. Each length starts with fresh caches. The test uses 128-token chunks and allows up to 128 **additional** output tokens.

Expect both ranks to finish with `PASS 20/20` and exit successfully. For each length, compare both prompt and output hashes across the two logs. Check the correct answer, end-of-sequence token, both cache offsets per attention layer, peak MLX allocation and swapout delta. System-wide swap counters cannot establish continuous memory residency. A missing peer, pressure event or partial log makes the run incomplete.

Time to first token starts after loading and the prompt agreement check. The reported decode rate excludes the first token and includes the per-token agreement checks. These checks add overhead. Avoid comparing the numbers directly to API throughput or to JACCL runs.
