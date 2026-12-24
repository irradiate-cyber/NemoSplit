"""Optional single-call Chat Completions adapter. Only the client runs tools."""
import json
import re

NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
CALL = "[TOOL_CALLS]"
INPUT_ERRORS = (KeyError, TypeError, ValueError, RecursionError, OverflowError)
EXTRA = {"tools", "tool_choice", "parallel_tool_calls"}


def check(ok):
    if not ok:
        raise ValueError("Invalid sequential function call")


def object_pairs(items):
    result = dict(items)
    check(len(result) == len(items))
    return result


def definitions(tools):
    check(isinstance(tools, list) and 1 <= len(tools) <= 64)
    check(len(json.dumps(tools, allow_nan=False)) <= 131072)
    names = {}
    for tool in tools:
        check(isinstance(tool, dict) and set(tool) == {"type", "function"})
        check(tool["type"] == "function")
        fn = tool["function"]
        check(isinstance(fn, dict) and not fn.keys()-{"name","description","parameters","strict"})
        name = fn["name"]
        check(isinstance(name, str) and NAME.fullmatch(name) and name not in names)
        check(isinstance(fn.get("description",""), str) and fn.get("strict",False) is False)
        schema = fn.get("parameters", {"type":"object", "additionalProperties":False})
        check(isinstance(schema,dict) and schema.get("type") == "object")
        props, required = schema.get("properties",{}), schema.get("required",[])
        check(isinstance(props,dict) and isinstance(required,list))
        check(all(isinstance(key, str) and key in props for key in required))
        check(len(required) == len(set(required)))
        names[name] = schema
    return names


def arguments(name, raw, names):
    # Constrain the envelope and declared keys. Clients must validate their own
    # full schemas and authorize every action before executing it.
    check(isinstance(name,str) and name in names)
    check(isinstance(raw,str) and len(raw.encode()) <= 65536)
    data = json.loads(raw, object_pairs_hook=object_pairs)
    check(isinstance(data,dict))
    schema = names[name]
    check(set(schema.get("required",[])) <= data.keys())
    if schema.get("additionalProperties") is False:
        check(data.keys() <= schema.get("properties",{}).keys())
    return json.dumps(data, allow_nan=False, separators=(",",":"))


def history(messages, names):
    """Validate complete call/result pairs, then check ordinary turns upstream."""
    check(isinstance(messages,list))
    plain, seen, pending = [], set(), None
    for msg in messages:
        check(isinstance(msg,dict))
        role, text = msg.get("role"), msg.get("content")
        if pending:
            check(role == "tool" and msg.get("tool_call_id") == pending[0])
            check(not msg.keys()-{"role","content","tool_call_id","name"})
            check(msg.get("name",pending[1]) == pending[1] and isinstance(text,str))
            pending = None
        elif role == "assistant" and "tool_calls" in msg:
            check(plain and plain[-1].get("role") == "user")
            check(text is None or isinstance(text,str))
            # EXO includes a few null metadata fields in serialized responses.
            check(all(k in {"role", "content", "tool_calls"} or
                      (k in {"reasoning_content", "name", "tool_call_id", "function_call"} and v is None)
                      for k, v in msg.items()))
            calls = msg["tool_calls"]
            check(isinstance(calls,list) and len(calls) == 1)
            call = calls[0]
            check(isinstance(call,dict) and call.get("type") == "function")
            key, fn = call["id"], call["function"]
            check(isinstance(key,str) and re.fullmatch(r"[\w.-]{1,128}",key) and key not in seen)
            check(not call.keys() - {"id", "index", "type", "function"})
            check(call.get("index") is None or (type(call["index"]) is int and call["index"] == 0))
            check(isinstance(fn, dict) and not fn.keys() - {"name", "arguments", "id"})
            check(fn.get("id", key) == key)
            arguments(fn["name"],fn["arguments"],names)
            seen.add(key)
            pending = (key,fn["name"])
        else:
            plain.append(msg)
    check(pending is None)
    return plain


def validated(body):
    check(body.get("tool_choice","auto") == "auto")
    check(body.get("parallel_tool_calls",False) is False)
    base = {k:v for k,v in body.items() if k not in EXTRA}
    base["messages"] = history(body["messages"],definitions(body["tools"]))
    return base


def parse(text, stop, names):
    if CALL not in text:
        return None
    check(stop and text.startswith(CALL) and text.count(CALL) == 1)
    name, sep, raw = text[len(CALL):].partition("[ARGS]")
    check(sep and "[THINK]" not in text and "[/THINK]" not in text)
    return name, arguments(name,raw,names)
