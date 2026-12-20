# Garbage Assistant · 多模态垃圾分类 Agent

用户上传物品照片或输入问题，助手在本机运行 YOLOv8m 检测，并从 Word 知识库检索投放依据。在线模式由 DeepSeek 选择工具，离线模式使用固定规则模拟模型回应。分类结果仅供参考，具体投放以当地规定为准。

## 快速运行

推荐 Python 3.10，在项目根目录执行以下命令。Windows 可以直接使用虚拟环境里的 Python。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run main.py
```

macOS 或 Linux 将上述 Python 路径换成 `.venv/bin/python`。首次检索需要联网下载 BAAI/bge-small-zh-v1.5，或提前准备本地缓存。已安装依赖的 Windows 用户可双击 run_demo.cmd。

1. 在左侧选择「分类 Agent」，默认勾选离线演示。上传 [示例图片](examples/metal.jpg)，询问“图中物品怎么分类？”，展开工具记录查看 detect 和 search。
2. 清空图片后输入“玻璃瓶怎么扔？”，再问“那如果碎了呢？”。切换模式、更换图片会重置历史。
3. 使用真实模型前，先在本机配置 DEEPSEEK_API_KEY 环境变量，重新启动应用，取消离线演示。DEEPSEEK_MODEL 默认 deepseek-flash。在线调用会产生费用，问题、近期对话、检测结果和知识片段将发送至模型服务，原图留在本机。普通问答及详细建议也需要在线接口。请勿提交凭据。

## 工作流

```text
Streamlit → decide → 有 tool_calls → execute → 更新状态 → decide
                  ↘ 无工具请求 → 返回答案与工具记录
```

- agent_runtime.py 使用 LangGraph 编排。detect 只访问当前图片，search 查询本地知识库。每题最多四轮工具，每轮最多执行四个调用。
- agent_page.py 保留最近三轮完整问答和当前问题作为输入。MemorySaver 仅支持当前会话任务恢复，服务重启后无法继续。
- knowledge.py 按段落和表格行索引，BGE 编码，Chroma 返回前四条证据。yolo_predict.py 使用 utils/garbage_yolov8m_best.pt。
- offline_demo.py 模拟 HTTP 响应。该模式可检查工具链，无法评价模型自主决策能力。

## 验证与评测

在已激活且装好依赖的环境运行。离线集成测试需要已缓存的 BGE 模型。

| 命令 | 作用 |
| --- | --- |
| python -m unittest test_agent | 模拟中断恢复、错误参数及轮次限制 |
| python check_offline.py | 本地图片、文本和追问集成测试 |
| python evaluate_local.py | 12 题检索对照 |
| python evaluate_live.py | 在线执行 100 题，按题号续跑，生成 live100.jsonl |
| python score_live.py | 统计本地 live100.jsonl |
| python evaluate_live.py --regression | 在线复测 13 题 |
| python score_live.py live_regression.jsonl | 统计复测结果 |
| python live_dialog.py 或 python check_page.py | 在线对话或图片页面交互测试 |

在线脚本会计费。重新做对照前先备份并隔离既有记录，避免跳过已完成题目。仓库不含个人运行日志。

历史首轮开发集共 100 题，首行类别匹配 95 题，引用编号有效 92 题，两项同时通过 87 题，首次检索 Hit@4 为 84%。模型共返回 193 次。修改提示词后仅复测 13 道问题，分类与编号检查均通过，指定证据命中 12 题。当前源码已包含修订提示，重新运行不等同于复现旧版结果。编号有效不代表所有结论都得到证据支持。

## 模型与数据

项目包含应用权重、训练初始权重和本地知识文档，无需重新训练。训练脚本另需准备 GarbageImageDataset/dataset/data.yaml 及对应图片和标注。完整训练数据、虚拟环境和训练输出未打包。

示例图来自 [Material Identification · Garbage Classification 3 v2](https://universe.roboflow.com/material-identification/garbage-classification-3/dataset/2)，数据配置标注 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。原测试样本 metal1000_jpg.rf.f972491130c59d3bff7e97b22e8e2980.jpg 仅重命名。模型和依赖遵循各自许可。
