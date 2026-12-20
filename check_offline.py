import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["YOLO_OFFLINE"] = "true"
from pathlib import Path
from PIL import Image
from agent_runtime import build, GUIDE
from offline_demo import offline_model
from knowledge import Library
from yolo_predict import predict_garbage


def run():
    kb = Library()
    pic = Path("examples/metal.jpg")
    history = []
    for q,image in [("玻璃瓶怎么扔？",False),("那如果碎了呢？",False),("图中物品怎么分类？",True)]:
        if image:
            history.clear()
        def detect():
            assert image
            return predict_garbage(Image.open(pic).convert("RGB"))[1][:12]
        graph = build(kb.search, detect, offline_model)
        history.append(dict(role="user",content=q))
        msgs = [dict(role="system",content=GUIDE+("已上传图片" if image else "无图片"))]+history
        out = graph.invoke(dict(messages=msgs,steps=0,trace=[]),{"configurable":{"thread_id":"check"}})
        trace = out["trace"]
        print(q, [t["工具"] for t in trace],trace[-1]["参数"],list(trace[-1]["结果"])[:4])
        assert [t["工具"] for t in trace] == (["detect","search"] if image else ["search"])
        assert len(trace[-1]["结果"])==4
        assert image or "玻璃瓶" in trace[-1]["参数"]
        history.append(out["messages"][-1])
        assert "离线检索摘录" in history[-1]["content"]
    print("PASS", pic.name)


if __name__ == "__main__":
    run()
