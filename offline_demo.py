"""Deterministic HTTP fixture. No remote model or credential required."""
import json
import httpx
from agent_runtime import completion


def respond(request):
    payload = json.loads(request.content)
    msgs = payload["messages"]
    pos = max(i for i,m in enumerate(msgs) if m["role"] == "user")
    turn = msgs[pos:]
    question = turn[0]["content"]
    results = [json.loads(m["content"]) for m in turn if m["role"] == "tool"]
    reply = {"role":"assistant"}

    def call(name, args):
        reply.update(content=None, tool_calls=[dict(id=f"demo_{len(results)}", type="function",
            function=dict(name=name, arguments=json.dumps(args,ensure_ascii=False)))])

    if not results and msgs[0]["content"].endswith("已上传图片"):
        call("detect", {})
    elif results and isinstance(results[-1],dict):
        docs = results[-1]
        reply["content"] = "离线检索摘录（未调用大模型）\n\n" + "\n\n".join(
            f"【{k}】{v}" for k,v in list(docs.items())[:2])
    elif results and not results[-1]:
        reply["content"] = "未检出目标，请换图或清空图片后输入物品名。"
    else:
        if results:
            names = " ".join(dict.fromkeys(d["cn_name"] for d in results[-1]))
            question = names+" "+question
        elif pos >= 3 and question.startswith(("那","它","如果")):
            question = msgs[pos-2]["content"][:80]+" "+question
        call("search", {"query":question[:200]})
    return httpx.Response(200,json={"choices":[{"index":0,"message":reply,
        "finish_reason":"tool_calls" if reply.get("tool_calls") else "stop"}]})


def offline_model(messages, tools):
    return completion(messages, tools, transport=httpx.MockTransport(respond))
