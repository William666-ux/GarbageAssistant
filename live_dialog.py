from evaluate_live import *
from PIL import Image
from yolo_predict import predict_garbage
kb=Library()
pic=Path("examples/metal.jpg")
for image,questions in [(True,["图中物品怎么分类？请先识别再查证。","如果它还有残留物呢？"]),(False,["玻璃瓶怎么扔？","那如果碎了呢？","换成陶瓷杯呢？"])]:
    history=[]
    for q in questions:
        meter=[]
        g=build(kb.search,lambda:predict_garbage(Image.open(pic).convert("RGB"))[1][:12] if image else "未上传图片",lambda m,t:completion(m,t,meter=meter))
        history.append(dict(role="user",content=q))
        out=g.invoke(dict(messages=[dict(role="system",content=GUIDE+("已上传图片" if image else "无图片"))]+history[-7:],steps=0,trace=[]),{"configurable":{"thread_id":"turn"}})
        ans=out["messages"][-1]["content"]
        history.append(dict(role="assistant",content=ans))
        with open("dialog.jsonl","a",encoding="utf8") as f:f.write(json.dumps(dict(question=q,answer=ans,trace=out["trace"],usage=meter),ensure_ascii=False)+"\n")
