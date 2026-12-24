# Check the native EXO decoder on two Macs

This test uses the [EXO source at 0d6e4b0](https://github.com/irradiate-cyber/exo/tree/0d6e4b0e07717c754ad9d8586d450e0277e50303) from [upstream PR #2656](https://github.com/exo-explore/exo/pull/2656). Each Mac loads 20 different layers of the same oQ4e text model. The first holds the input embedding and the second holds the output head. The test uses MLX ring over **TCP** on Thunderbolt Bridge. It needs no RDMA aliases.

The [test program](https://github.com/irradiate-cyber/exo/blob/0d6e4b0e07717c754ad9d8586d450e0277e50303/src/exo/worker/engines/mlx/models/mistral_large5/tests/bridge.py) calls the EXO model family's loader and decoder directly. It sends each chunk through the two stages in sequence. It bypasses EXO discovery, scheduling, overlapping prefill, the dashboard and the HTTP server. [NemoSplit Lab](../../extras/exo-lab/README.md) runs a separate controller.

## Prepare both Macs

Use the [NemoSplit runtime and checkpoint](../../README.md#2-install-on-a-fresh-pair) on both machines. Stop any other model workloads. Use a trusted direct cable and nonsensitive inputs. The test opens a temporary, unencrypted connection between the two link-local addresses. On each Mac, run in zsh from a directory where you can create a new checkout.

```zsh
git clone https://github.com/irradiate-cyber/exo.git exo-nano-test
cd exo-nano-test
git switch --detach 0d6e4b0e07717c754ad9d8586d450e0277e50303
git rev-parse HEAD
NS="$HOME/Applications/NemoSplit"
PY="$NS/venv/bin/python"
MODEL=$(cat "$NS/model-dir.txt")
ipconfig getifaddr bridge0
sysctl kern.memorystatus_vm_pressure_level
```

Check that the revisions match, both pressures are 1 and the addresses are different and start with `169.254.`. Use an unused port on both hosts. Leave the pressure and swapout checks enabled.

## Run the pair

On each Mac enter the same two addresses in the same order. Use rank 0 on the first Mac and rank 1 on the second. Start both commands close together. Keep the two log files for comparison.

```zsh
read "FIRST?First Mac bridge0 IPv4 address: "
read "SECOND?Second Mac bridge0 IPv4 address: "
read "RANK?This Mac's rank (0 or 1): "
PORT=52416
set -o pipefail
PYTHONPATH="$PWD/src/exo/worker/engines/mlx/models" HF_HUB_OFFLINE=1 \
  caffeinate -i "$PY" -Bsu -m mistral_large5.tests.bridge \
  --model "$MODEL" --hosts "$FIRST" "$SECOND" --port "$PORT" \
  --rank "$RANK" --long 2>&1 | tee "rank-$RANK.log"
```

Each prompt hides the phrase “violet compass” before many unrelated records, then asks for it at the end. The script checks the formatted token IDs against the original NemoSplit prompts. Each length starts with fresh caches. The test uses 128-token chunks and allows up to 128 **additional** output tokens.

Expect both ranks to finish with `PASS 20/20` and exit successfully. For each length, compare both prompt and output hashes across the two logs. Check the correct answer, end-of-sequence token, both cache offsets per attention layer, peak MLX allocation and swapout delta. System-wide swap counters cannot establish continuous memory residency. A missing peer, pressure event or partial log makes the run incomplete.

Time to first token starts after loading and the prompt agreement check. The reported decode rate excludes the first token and includes the per-token agreement checks. These checks add overhead. Avoid comparing the numbers directly to API throughput or to JACCL runs.
