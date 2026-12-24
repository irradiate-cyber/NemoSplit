"""Exercise the live EXO routes over loopback. Uses public synthetic prompts only."""
import json
import time
from http.client import HTTPConnection
from concurrent.futures import ThreadPoolExecutor


def check(model,port,context=32768):
    def call(path,payload=None,status=200,origin=None):
        headers={"Content-Type":"application/json"}
        if origin:
            headers["Origin"]=origin
        conn=HTTPConnection("127.0.0.1",port,timeout=220)
        try:
            conn.request("GET" if payload is None else "POST",path,
                         None if payload is None else json.dumps(payload),headers)
            res=conn.getresponse()
            data=res.read().decode()
            if res.status!=status:
                raise AssertionError((path,res.status,status,data[:160]))
            return json.loads(data) if "application/json" in res.getheader("content-type","") else data
        finally:
            conn.close()
    path="/v1/chat/completions"
    assert "NemoChonk" in call("/")
    listed=call("/v1/models")["data"]
    assert len(listed)==1 and listed[0]["id"]==model and listed[0]["context_length"]==context
    print("GET panel 200, GET /v1/models 200",listed[0]["family"])
    def ask(q):
        return dict(model=model,messages=[dict(role="user",content=q)],max_tokens=256,
                    stream=False,reasoning_effort="low",temperature=0)
    payload=ask("What is 17 times 23? Reply with just the integer.")
    call(path,dict(payload,model="missing"),404)
    call(path,dict(payload,max_tokens=2049),400)
    call(path,dict(payload,tools=[]),400)
    call(path,ask([{"type":"image_url","image_url":{"url":"https://example.invalid/pixel"}}]),400)
    call(path,payload,403,"https://example.invalid")
    call(path,ask(" cedar"*(context+4096)),400)
    print("PASS unknown model, token cap, tools, image, foreign origin, oversized prompt")
    res=call(path,payload)
    text=res["choices"][0]["message"]["content"]
    u=res["usage"]
    print("EXO chat HTTP 200",repr(text[:66]),"tokens",u["prompt_tokens"],"+",u["completion_tokens"])
    assert "391" in text and res["model"]==model and u["total_tokens"]==u["prompt_tokens"]+u["completion_tokens"]
    prompt="The archive code is ORBIT-716. Remember it.\n"+"".join(f"Entry {i} lists one type of tree near the lake.\n" for i in range(690))+"What is the archive code from the first line? Reply with only the code."
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(call,"/bench/chat/completions",ask(prompt))
        time.sleep(.7)
        call(path,payload,409)
        print("PASS concurrent request HTTP 409")
        res=future.result()
    text=res["choices"][0]["message"]["content"]
    stats=res["generation_stats"]
    print("EXO bench HTTP 200",repr(text[:66]),"tokens",stats["prompt_tokens"],"+",stats["generation_tokens"])
    print("Prompt %.2f tok/s, decode %.2f tok/s"%(stats["prompt_tps"],stats["generation_tps"]))
    assert stats["prompt_tokens"]>8192 and "ORBIT-716" in text and stats["generation_tps"]>0
    s=call(path,dict(ask("What is the capital of Japan? Reply with just its name."),stream=True))
    assert s.strip().endswith("data: [DONE]") and "Tokyo" in s
    print("EXO SSE HTTP 200 Tokyo, DONE. PASS all route checks.")
