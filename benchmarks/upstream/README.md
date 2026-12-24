# Test a two-Mac oMLX pipeline

See the [TCP, RDMA and SSD results with terminal screenshots](RESULTS.md) and [15 timed trials](trials.csv).

This hardware check exercises a [specific oMLX candidate](https://github.com/irradiate-cyber/omlx/tree/272b644ad59fa41ae8f10682e850fac11765796e). It runs text generation directly through the cluster planner, assignment hooks, progressive loader and MLX ring. It starts no dashboard or HTTP API. The fixed prompt asks for 17 × 23.

Use two Apple silicon Macs with the [same oQ4e checkpoint](https://huggingface.co/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp/tree/61c1d01de54b593656b7120aadff1bf0b321c20f) already installed. For a run like ours, use an isolated environment with the [NemoSplit runtime](../../README.md), oMLX's dependencies and a clean checkout of the candidate. We used Python 3.12, MLX 0.32.5, MLX-LM 0.32.2, MLX-VLM 0.8.6 and the additional packages below. These are the versions we exercised, which differ from the upstream project's full pins.

From this repository's root on both Macs, in zsh, run the following. Use a fresh directory for the test. This assumes `uv` and `git` are on your path.

```zsh
NS="$HOME/Applications/NemoSplit"
PY="$NS/venv/bin/python"
MODEL=$(cat "$NS/model-dir.txt")
QA=$(mktemp -d)
git clone https://github.com/irradiate-cyber/omlx.git "$QA/omlx"
git -C "$QA/omlx" switch --detach 272b644ad59fa41ae8f10682e850fac11765796e
cp benchmarks/upstream/accept_nano.py "$QA/omlx/"
uv --no-config pip install --python "$PY" --target "$QA/deps" --no-deps --only-binary :all: openai-harmony==0.0.8 cohere-melody==0.15.3 psutil==7.2.2
cd "$QA/omlx"
ipconfig getifaddr bridge0
```

Choose rank 0 on one Mac and rank 1 on the other. This first command plans placement without loading any weights or opening a listener.

```zsh
RANK=0  # use 1 on the second Mac
PYTHONPATH="$PWD:$QA/deps" "$PY" -Bsu accept_nano.py --rank "$RANK" --model "$MODEL"
```

For the actual run, stop other model services and use a dedicated, trusted Thunderbolt connection. Set `FIRST` and `SECOND` on both machines to the two actual bridge IPv4 addresses in rank order. The MLX ring uses unencrypted TCP. The test opens a temporary connection on those addresses. Use the same unused port on both Macs and start both commands close together.

```zsh
PYTHONPATH="$PWD:$QA/deps" "$PY" -Bsu accept_nano.py --rank "$RANK" --model "$MODEL" \
  --hosts "$FIRST" "$SECOND" --port 52419 --wire
```

The optional `--wire` setting requests a process-local MLX working set bounded by admission, device and model limits. It leaves system settings alone. The independent watchdog exits on increased swapouts, elevated pressure or a 180-second timeout. If one process stops, let both ranks exit and check memory before proceeding.

On two 36 GiB M4 Max Mac Studios we observed 20 decoder blocks, 20 cache entries and **27,496,588,740 bytes of parameters per Mac**. The two ranks duplicate the embedding and output projection. Their block assignments are disjoint. Both returned the final answer **391** with matching token hashes and no new swapouts on the successful retry. Earlier loads stopped on memory pressure or swapouts. Always compare both hashes. This short check cannot establish parity with an unsplit reference, stable cold starts, long-context behavior, HTTP serving or JACCL performance.

## Measure the garden workload

Use the same checkout, model directory, `FIRST`, `SECOND` and rank as above. The garden benchmark sets a 240-second guard for each process. Start a fresh process on each Mac for each pass. Compare the results only after both processes print PASS. The TCP bridge carries unencrypted data, so use a dedicated, trusted cable.

For JACCL, first follow [the RDMA setup and address checks](../../README.md#1-enable-rdma-on-both-macs). Set `DEVICE0` and `DEVICE1` to the active RDMA devices in rank order, such as `rdma_en4` on each Mac. MLX 0.32.5 needs an IPv4-mapped GID on each physical port. This harness makes no interface changes. The macOS switch alone does not establish an operational link.

```zsh
PYTHONPATH="$PWD:$QA/deps" "$PY" -Bsu accept_nano.py --rank "$RANK" --model "$MODEL" \
  --hosts "$FIRST" "$SECOND" --port 52419 --wire --garden --backend jaccl \
  --devices "$DEVICE0" "$DEVICE1" 2>&1 | tee "jaccl-$RANK.log"
```

After both ranks exit, remove any temporary RDMA aliases you added. Keep the Thunderbolt Bridge addresses in place. Then repeat on both Macs.

```zsh
PYTHONPATH="$PWD:$QA/deps" "$PY" -Bsu accept_nano.py --rank "$RANK" --model "$MODEL" \
  --hosts "$FIRST" "$SECOND" --port 52419 --wire --garden --backend ring \
  2>&1 | tee "ring-$RANK.log"
```

The optional [separate SSD experiment](https://github.com/irradiate-cyber/NemoSplit/blob/5d2c8fd8d2d821e84d0f38a7eb9348f78fa84385/benchmarks/experiments/ssd_bench.py) requires the original single-Mac oMLX 0.8.8 runtime. Run it on one Mac after both distributed processes exit, outside the oMLX checkout and with the original installation on its normal path. Save its standard output to `ssd.log`.

From this benchmark directory, compare the two rank 0 logs and, optionally, the SSD log. The parser checks counts, memory samples and hashes. Always verify both full passes completed and review the raw logs for warnings.

```sh
python3 -B compare_nano.py /path/to/ring-0.log /path/to/jaccl-0.log --ssd-log /path/to/ssd.log
python3 -B -m unittest -v test_compare_nano
```

## Measure long-context retrieval

Use the same setup above. Copy `accept_nano.py` from this revision to the root of each isolated oMLX checkout. Copy `compare_recall.py` to the controller. Stop other model services and check memory on both Macs. Run each command on both ranks, starting the matching commands close together. Let both ranks finish the first pass before setting up the temporary RDMA addresses for the second pass.

```zsh
PYTHONPATH="$PWD:$QA/deps" caffeinate -i "$PY" -Bsu accept_nano.py --rank "$RANK" --model "$MODEL" \
  --hosts "$FIRST" "$SECOND" --port 52419 --wire --long --backend ring \
  2>&1 | tee "long-ring-$RANK.log"
```

Verify both physical ports have an IPv4-mapped GID as described above. A TCP connection during JACCL initialization exchanges connection information. The tensor transfers use RDMA.

```zsh
PYTHONPATH="$PWD:$QA/deps" caffeinate -i "$PY" -Bsu accept_nano.py --rank "$RANK" --model "$MODEL" \
  --hosts "$FIRST" "$SECOND" --port 52419 --wire --long --backend jaccl \
  --devices "$DEVICE0" "$DEVICE1" 2>&1 | tee "long-jaccl-$RANK.log"
```

Remove any temporary addresses you added, even if the run failed. Inspect both logs for the final `DONE` line. Run these checks on rank 0.

```zsh
"$PY" -B compare_recall.py long-ring-0.log long-jaccl-0.log
"$PY" -B compare_recall.py long-ring-0.log long-jaccl-0.log --csv > recall.csv
```

This uses a 67,584-token planning budget, one excluded 512-token warmup, then 8,192, 16,384, 32,768 and 65,536 actual input tokens. It builds each prompt with the same token IDs as the original [NemoSplit retrieval test](../data/long20a-tcp-rank0.jsonl). The model processes every token in 128-token chunks with a fresh cache per length. Greedy decoding stops at EOS or 96 generated tokens, including reasoning. The watchdog exits on pressure, new system swapouts or 30 minutes per pass.

The rank 0 clock starts after tokenization. TTFT includes prompt processing and the first prediction. The decode rate measures subsequent tokens including EOS. The output hash covers all generated token IDs. Check the recall and output columns before comparing speeds. This is one observation per length and transport on a repeated-text retrieval task. It does not establish maximum context or representative performance for unrelated workloads.
