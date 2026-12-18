# Run Qwen4-35B-A3B on omen.local (handoff plan)

**Goal:** a working local Qwen4 server on the Omen, with speeds measured on that hardware. No purchases.

**Status on 2026-12-17:** complete. Server running and left up, per user's choice; manual start after reboot (`restart: "no"` confirmed with user).

## Rules
- Work over `ssh omen.local` (key login works, user `amoreno`). Change nothing on the Mac.
- Don't use `sudo`; it needs the user's password. If a step seems to need it, stop and ask.
- Don't touch existing containers, Ollama models, the firewall, drivers or the unmounted 4 TB `backup` drive.
- Don't add `--agent` or `--tools` to the server. They expose file access over the API.
- The commands below were checked against the docs but have not been run.

## Known facts
- Ubuntu 24.04, i5-12400F (6 cores), 16 GB DDR4 with about 12 GB available, 465 GB free on `/`.
- RTX 3060 12 GB, driver 580.196.11, CUDA 13.0. Docker 29 has GPU access and works without `sudo`.
- `cmake`, `nvcc` and the `hf` tool are missing, so use Docker and `curl`. `tmux` and `jq` are installed.
- Port 8080 is taken; 8090 is free.
- Already broken before this work: `hatchet-hatchet-engine-1` (restart loop) and `observability-uptime-kuma-1` (unhealthy).

## Choices
- **Model:** `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`, build `IQ3_XXS`. Its authors measured no quality loss against the full model.
- **Engine:** official llama.cpp Docker image, pinned by digest.
- **Settings:** from discussion 55 on that model's Hugging Face page, posted for an RTX 3060 with 16 GB RAM. It averaged 65 tok/s on a 12,000-token answer.
- **Access:** only from the Omen itself. The Mac can use an SSH tunnel.

## Steps

### [x] 1. Record the starting state
```bash
ssh omen.local
df -h /; free -h; nvidia-smi; ss -ltn | grep 8090
mkdir -p ~/models/qwen4 && cd ~/models/qwen4
docker ps --format '{{.Names}} {{.Status}}' | sort > before.txt
```
Continue only if at least 100 GB is free, port 8090 is unused and the GPU is nearly idle.

### [x] 2. Download 57 GB
Run inside `tmux new -s qwen4` so a dropped connection doesn't stop it. Rerun to resume.
```bash
cd ~/models/qwen4
BASE=https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/38e9fe264223145a2c0b52e77d569da0a1161e9f
for f in Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf ngram/Qwen4-35B-A3B-ngram-BF16.gguf mmproj-Qwen4-35B-A3B-BF16.gguf; do
  curl -fL -C - --retry 10 -o "$(basename "$f")" "$BASE/$f"
done
```
An error 416 on a rerun means that file is already complete.

### [x] 3. Verify the files
```bash
cat > SHA256SUMS <<'EOF'
6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033  Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49  Qwen4-35B-A3B-ngram-BF16.gguf
93d26db1c905ea7fe0635cd85ff7622c477b94dc5d6fbe3f9926a14ad123d69a  mmproj-Qwen4-35B-A3B-BF16.gguf
EOF
sha256sum -c SHA256SUMS
```
All three must say `OK`. Delete and download again any file that fails.

### [x] 4. Create `~/models/qwen4/compose.yaml`
```yaml
services:
  qwen4:
    image: ghcr.io/ggml-org/llama.cpp@sha256:025ec789cb473b625f090fa3768ec0455bd5f072ea74bbb30614403a5d197837
    container_name: qwen4
    gpus: all
    restart: "no"
    ports:
      - "127.0.0.1:8090:8080"
    volumes:
      - ./:/models:ro
    command: >-
      -m /models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
      --ple /models/Qwen4-35B-A3B-ngram-BF16.gguf
      --mmproj /models/mmproj-Qwen4-35B-A3B-BF16.gguf
      -c 163840 -np 1 -t 6 -cram 0
      -ngl all -ncmoe 30 --moe-cache-mib 1024 --moe-cache-cpu-share 0
      -fa on -ctk q4_0 -ctv q4_0
      -ot per_layer_token_embd=CPU -lm mmap -lzm on
      -b 2048 -ub 2048 --cache-reuse 256
      --spec-type draft-mtp --spec-draft-n-max 2
      --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
      --reasoning on --jinja
```
That digest is the `server-cuda13` image. If it fails with a CUDA or driver error, use the CUDA 12 image instead: `sha256:bd2da299042a1d169a7ca237a2a87b99473ee18829c44900518c62cdcde19772`.

### [x] 5. Start it
```bash
docker compose pull
docker compose run --rm qwen4 --help | grep -E -- '--ple|--moe-cache-mib|draft-mtp'
docker compose up -d
docker compose logs -f
curl -s http://127.0.0.1:8090/health
```
The `grep` must find all three settings. Health must return `ok`.

### [x] 6. Check that answers are good
- Ask a factual question, then ask for a small Python function and run it.
- Send a real image as a base64 `image_url` to `/v1/chat/completions` and check the description.

### [x] 7. Measure speed
Save as `~/models/qwen4/bench.py` and run `python3 bench.py`. In a second terminal, run `vmstat 5` and `nvidia-smi`.
```python
import argparse, json, random, statistics, subprocess, typing, urllib.request

URL = "http://127.0.0.1:8090"

def post(path, body):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=1800))

def run(code, max_tokens=1000):
    msg = f"Run {random.random()}.\n{code}\n\nWrite a Python LRU cache class with a TTL, then explain it."
    body = {"messages": [{"role": "user", "content": msg}], "max_tokens": max_tokens, "cache_prompt": False}
    return post("/v1/chat/completions", body)["timings"]

source = "".join(open(m.__file__).read() for m in (argparse, subprocess, typing))
tokens = post("/tokenize", {"content": source})["tokens"]
assert len(tokens) >= 32000, len(tokens)
run("", 50)  # warm-up, not counted
for n in (0, 4000, 32000):
    code = post("/detokenize", {"tokens": tokens[:n]})["content"] if n else ""
    runs = [run(code) for _ in range(3)]
    med = lambda key: statistics.median(r[key] for r in runs)
    print(f"prompt {med('prompt_n'):.0f} tokens: wait {med('prompt_ms') / 1000:.1f} s, "
          f"read {med('prompt_per_second'):.0f} tok/s, write {med('predicted_per_second'):.1f} tok/s")
```

### [x] 8. Tune only if needed — not needed: write 61.5–69.4 tok/s at all sizes (target met). vmstat showed only minor page-in churn (avg swap-out 66 KiB/s, 0 in most samples; ~2 GB swap predates this setup), so the IQ2_S fallback was not triggered.
Change one thing at a time, run `docker compose up -d`, and measure again.
- **Under 50 tok/s:** set `-ctk q4_0 -ctv q4_0`. Next, try `-ncmoe 40 --moe-cache-mib 4800 -ub 1024`.
- **Out of GPU memory:** lower `--moe-cache-mib` to 1024, then remove the `--mmproj` line (this drops image support).
- **Steady swapping** (`si`/`so` in `vmstat` stay above 0 while it writes): run `docker compose down`, then switch to the smaller `IQ2_S` build. It's 13.4 GB, same `BASE` URL, file `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf`, SHA-256 `d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11`.

### [x] 9. Check the neighbors and report
```bash
docker ps --format '{{.Names}} {{.Status}}' | sort | diff before.txt -
```
Only `qwen4` and uptime text should differ. Tell the user the measured speeds, any settings you changed, and these commands:
- **Start:** `cd ~/models/qwen4 && docker compose up -d`
- **Stop and free the GPU:** `cd ~/models/qwen4 && docker compose down`
- **Use from the Mac:** `ssh -N -L 8090:127.0.0.1:8090 omen.local`, then open http://127.0.0.1:8090

## Done when
- Step 6 passes, speeds are measured at all three prompt sizes, and the other containers are unaffected.
- Target: about 50-70 tok/s. If it stays lower after step 8, report the real number and stop.

## Tell the user
- While Qwen4 runs, it uses nearly all GPU memory. Ollama, ComfyUI and `whisperqueue-whisper` may fail or slow down.

## Undo
Ask the user before deleting anything.
```bash
cd ~/models/qwen4 && docker compose down --rmi all
rm -r ~/models/qwen4
```
