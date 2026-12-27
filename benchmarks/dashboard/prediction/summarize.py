from pathlib import Path
import csv,statistics as stats,math
root=Path(__file__).resolve().parent
with (root/"requests.csv").open() as f:
    data=list(csv.DictReader(f))
modes=["baseline","cache","reuse","both"]
sizes=[8192,16384,32768,65536]
def require(condition):
    if not condition:
        raise ValueError("Unexpected workload, response or timing data")
def rate(r):
    result=(int(r["completion_tokens"])-1)/(float(r["finished_s"])-float(r["first_s"]))
    require(math.isclose(result,float(r["tps"])))
    return result
def row(m,n):
    return by_mode[m][n]
by_mode={m:[r for r in data if r["mode"]==m] for m in modes}
require(len(data)==60)
for j,m in enumerate(modes):
    group=by_mode[m]
    require([int(r["trial"]) for r in group]==list(range(15)))
    require([r["tag"] for r in group]==["warm"]+["G","O"]*5+["fix"]*4)
    require([int(r["prompt_tokens"]) for r in group]==[42]+[42,43]*5+sizes)
    for n,r in enumerate(group):
        require(int(r["cached_tokens"])==0)
        require((int(r["cache_rows"])>0)==bool(j&1) and (int(r["reused_rows"])>0)==bool(j&2))
        require(int(r["completion_tokens"])==64 if n<11 else r["correct"]=="True")
        if j==3:
            require(int(r["cache_rows"])+int(r["reused_rows"])==int(r["completion_tokens"])-1)
        for metric in ("input_id","reply_hash","completion_tokens","accepted","proposed"):
            require(r[metric]==row("baseline",n)[metric])
        rate(r)
print("Worker decode in tokens per second")
print("| Input | Baseline | Cache only | Reuse only | Both | Both vs baseline |")
print("| --- | ---: | ---: | ---: | ---: | ---: |")
for n,label in [(0,"Short mean")]+list(enumerate(["8K","16K","32K","64K"],11)):
    rates=[rate(row(m,n)) if n else stats.mean(map(rate,by_mode[m][1:11])) for m in modes]
    print(f"| {label} | "+" | ".join(f"{x:.2f}" for x in rates)+f" | {(rates[-1]/rates[0]-1)*100:+.1f}% |")
print("\nClient time to first streamed text or reasoning, in seconds")
print("| Input | Baseline | Cache only | Reuse only | Both |")
print("| --- | ---: | ---: | ---: | ---: |")
for n,label in enumerate(["8K","16K","32K","64K"],11):
    print(f"| {label} | "+" | ".join(f"{float(row(m,n)['ttft']):.2f}" for m in modes)+" |")
print("\nPooled decode rates for the four coding prompts (total post-first tokens / total decode time)")
for m,rs in by_mode.items():
    num=sum(int(r["completion_tokens"])-1 for r in rs[11:])
    den=sum(float(r["finished_s"])-float(r["first_s"]) for r in rs[11:])
    print(m,f"{num/den:.2f} tok/s",num,"post-first tokens",f"{den:.3f} s spent decoding")
