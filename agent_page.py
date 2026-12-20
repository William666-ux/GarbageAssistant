import hashlib
from io import BytesIO
import streamlit as st
from PIL import Image
from agent_runtime import GUIDE, completion, build
from yolo_predict import predict_garbage


@st.cache_resource
def library():
    from knowledge import Library
    return Library()


def answer(question, query):
    docs = library().search(query)
    result = completion([dict(role="system",content=GUIDE),
                         dict(role="user",content=f"{question}\n资料：{docs}")])
    return result["content"]+"\n\n检索来源："+ "、".join(docs)


def page_agent():
    st.title("分类 Agent")
    from offline_demo import offline_model
    offline = st.checkbox("离线演示（模拟 DeepSeek 决策，真实本地工具）", value=True)
    if offline:
        st.info("仅本页面离线。按固定规则选择工具并摘录资料，未验证大模型能力。")
    else:
        st.caption("图片仅在本地检测。提问、工具结果与相关资料会发送至 DeepSeek。更换图片将重置对话。")
    pic = st.file_uploader("可选图片",type=["jpg","jpeg","png"],key="agent_pic")
    key = hashlib.sha256(pic.getvalue()).hexdigest() if pic else "text"
    key = (offline,key)
    if st.button("清空对话") or st.session_state.get("agent_key") != key:
        st.session_state.update(agent_key=key, history=[], pending=None)
    state = st.session_state
    if pic:
        st.image(pic,width=260)
    for msg in state.history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg.get("trace"):
                with st.expander("工具记录"):
                    st.json(msg["trace"])
    config = {"configurable":{"thread_id":"turn"}}
    inputs = None
    if state.pending:
        if not st.button("从最近检查点重试"):
            return
    else:
        q = st.chat_input("输入分类问题或追问",max_chars=1000)
        if not q:
            return
        def detect():
            if not pic:
                return "未上传图片"
            return predict_garbage(Image.open(BytesIO(pic.getvalue())).convert("RGB"))[1][:12]
        state.pending = build(lambda q:library().search(q),detect, offline_model if offline else completion)
        with st.chat_message("user"):
            st.write(q)
        state.history.append(dict(role="user",content=q))
        msgs = [{k:m[k] for k in ("role","content")} for m in state.history[-7:]]
        inputs = dict(messages=[dict(role="system",content=GUIDE+("已上传图片" if pic else "无图片"))]+msgs,trace=[],steps=0)
    try:
        with st.spinner("正在处理"):
            out = state.pending.invoke(inputs,config)
    except Exception as exc:
        st.error(f"执行中断（{type(exc).__name__}），请检查密钥、网络或本地模型，重试或清空对话。")
        return
    state.history.append(dict(role="assistant",content=out["messages"][-1]["content"],trace=out["trace"]))
    state.pending = None
    with st.chat_message("assistant"):
        st.write(state.history[-1]["content"])
        if out["trace"]:
            with st.expander("工具记录"):
                st.json(out["trace"])
