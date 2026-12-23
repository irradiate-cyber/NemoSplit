# Query NemoSplit from another computer

The [EXO NemoLab](README.md) controller accepts one text generation at a time. Choose one of the two options below. The standalone RDMA benchmark has no HTTP listener. Both options here keep the 20/20 model split on the trusted direct Thunderbolt Bridge TCP link. That internal link is unencrypted. Keep port 52416 private. Use nonsensitive prompts.

## Existing SSH access

Start a normal local [lab session](README.md#start-a-session). If the client already has SSH access to the controller, substitute your SSH destination and run this on the **client**. Leave it open.

```sh
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:52417:127.0.0.1:52417 user@controller
```

On that client, open a second terminal. A successful query lists one model. You can also use the local chat commands from the lab guide. The tunnel gives the SSH user access to the **entire** local panel including unload. Stop the forward with Control-C.

```sh
curl -fsS http://127.0.0.1:52417/v1/models
```

## Direct HTTPS for a trusted LAN

This optional mode serves only `GET /v1/models` and `POST /v1/chat/completions`. It disables the browser panel, unload and benchmark routes for the session. Use a native API client. Browser requests with an Origin header, proxies that change the Host, URL query parameters and chunked request bodies are unsupported. A client must connect from an allowed address, trust the controller certificate and supply the bearer token. The lab reads a shared token on every request. It has no per-user accounts, quotas or internet-facing protections.

### 1. Set up the controller once

Replace **192.168.1.10** with the controller's actual private LAN IPv4 and **192.168.1.20** with the client IPv4. Leave the Macs’ two separate Thunderbolt addresses for the worker handshake. Use stable LAN addresses. The following creates a 90-day certificate for the controller IP, a private key and a random token. It refuses to overwrite an existing directory. It starts no server.

```zsh
cd "$HOME/Applications/EXO-NemoLab"
../NemoSplit/venv/bin/python -Bs lan.py init --ip 192.168.1.10
```

Securely transfer **only** `server.crt` and `token` from `~/.config/nemosplit-lan/` to the authorized client's private `~/.config/nemosplit-lan/` folder, for example over an existing verified SSH connection. Keep **server.key** on the controller. Protect the token like a password. On a Unix client, restrict the directory and the token to the current user.

```sh
chmod 700 "$HOME/.config/nemosplit-lan"
chmod 600 "$HOME/.config/nemosplit-lan/token"
```

### 2. Start the worker, then the controller

Run this on the worker and supply the controller’s **bridge0** address.

```zsh
NEMO_CONTEXT=32768 ~/Applications/NemoSplit/Start-Worker.command
```

On the controller, launch **one** of these and enter the worker’s **bridge0** address. Prefer binding only the controller's LAN interface. Repeat `--allow IP` for each additional trusted client.

```zsh
~/Applications/EXO-NemoLab/Start-EXO-Nemo.command --bind 192.168.1.10 --allow 192.168.1.20
```

To listen on **every IPv4 interface**, including VPN or other attached networks, the alternative is below. The same client restrictions apply. Clients still use the specific IP on the certificate. Never use 0.0.0.0 as the client destination. Neither option changes firewall rules. Do not forward this port through your router.

```zsh
~/Applications/EXO-NemoLab/Start-EXO-Nemo.command --bind 0.0.0.0 --allow 192.168.1.20
```

### 3. Query from the authorized client

For an OpenAI-style client the base URL is `https://192.168.1.10:52417/v1`. Configure the client to trust `server.crt` for this endpoint and read its API key from the token file. Keep certificate verification on. These shell examples pass the header through standard input to keep the token out of command arguments.

```sh
CFG="$HOME/.config/nemosplit-lan"
URL="https://192.168.1.10:52417/v1"
nemo_query() {
  printf 'Authorization: Bearer %s\n' "$(cat "$CFG/token")" |
    curl -fsS --cacert "$CFG/server.crt" -H @- "$@"
}
nemo_query "$URL/models"
```

```sh
nemo_query "$URL/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp","messages":[{"role":"user","content":"What is 17 times 23? Reply with just the integer."}],"max_tokens":256,"temperature":0,"reasoning_effort":"low"}'
```

Expect 391. The model buffers replies. A second generation returns 409. A missing or incorrect key returns 401, a disallowed address or host returns 403, and other authenticated routes return 404. The controller stops after 165 idle seconds. Finish a request before using Control-C and verify both consoles return to their shells. Restart both stages for another session. Run the controller launcher without options to restore the loopback-only panel.

To revoke access, stop the server and move the entire credentials directory aside privately on the controller. Run initialization again and distribute the replacement certificate and token only to authorized clients. Do this after an IP change, before certificate expiry or if a token is lost. A missing or empty token file blocks new requests even before shutdown.

### Validation

The published [Safari and EXO measurements](../../benchmarks/README.md) used the original local panel. HTTPS was tested with real loopback TLS and a simulated backend. Direct access from a separate LAN client to a loaded two-Mac model remains unverified. To rerun the isolated checks without model weights, run this on the installed controller.

```zsh
cd "$HOME/Applications/EXO-NemoLab"
../NemoSplit/venv/bin/python -Bs -m unittest -v test_lan
```
