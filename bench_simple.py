import argparse, asyncio, json, random, time, urllib.request

def send_one(url, model, prompt_len, out_len, seed, idx):
    rng = random.Random(seed * 10000 + idx)
    prompt = " ".join(rng.choices(["cuda", "vllm", "gpu", "kernel", "roofline", "memory", "bandwidth", "tensor"], k=prompt_len))
    payload = json.dumps({
        "model": model, "prompt": prompt,
        "max_tokens": out_len, "temperature": 0, "ignore_eos": True
    }).encode()
    req = urllib.request.Request(f"{url}/v1/completions", data=payload, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        data = json.loads(r.read().decode())
    dt = time.perf_counter() - t0
    toks = data["usage"]["completion_tokens"]
    return dt, toks

def pct(xs, p):
    if not xs: return 0.0
    xs = sorted(xs)
    k = int(round((len(xs) - 1) * p / 100.0))
    return xs[k]

async def run_closed(args):
    sem = asyncio.Semaphore(args.concurrency)
    async def worker(i):
        async with sem:
            return await asyncio.to_thread(send_one, args.url, args.model, args.in_len, args.out_len, args.seed, i)
    for i in range(args.warmup):
        await worker(100000 + i)
    t_start = time.perf_counter()
    res = await asyncio.gather(*[worker(i) for i in range(args.num_prompts)])
    wall = time.perf_counter() - t_start
    return res, wall

async def run_open(args):
    for i in range(args.warmup):
        await asyncio.to_thread(send_one, args.url, args.model, args.in_len, args.out_len, args.seed, 100000 + i)
    rng = random.Random(args.seed)
    tasks = []
    t_start = time.perf_counter()
    for i in range(args.num_prompts):
        tasks.append(asyncio.create_task(asyncio.to_thread(send_one, args.url, args.model, args.in_len, args.out_len, args.seed, i)))
        await asyncio.sleep(rng.expovariate(args.rate))
    res = await asyncio.gather(*tasks)
    wall = time.perf_counter() - t_start
    return res, wall

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["closed", "open"], required=True)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--model", default="qwen3-8b")
    p.add_argument("--in-len", type=int, default=512)
    p.add_argument("--out-len", type=int, default=256)
    p.add_argument("--num-prompts", type=int, default=100)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--rate", type=float, default=2.0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    res, wall = asyncio.run(run_closed(args) if args.mode == "closed" else run_open(args))
    lats = [r[0] for r in res]
    tot_tok = sum(r[1] for r in res)
    summary = {
        "mode": args.mode, "concurrency": args.concurrency, "rate": args.rate,
        "num_prompts": args.num_prompts, "wall_s": round(wall, 3),
        "req_per_s": round(len(res) / wall, 3),
        "out_tok_per_s": round(tot_tok / wall, 2),
        "e2e_p50_ms": round(pct(lats, 50) * 1000, 1),
        "e2e_p95_ms": round(pct(lats, 95) * 1000, 1),
        "e2e_p99_ms": round(pct(lats, 99) * 1000, 1),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    with open(args.out, "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
