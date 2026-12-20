from knowledge import Library

CASES = [
    ("矿泉水塑料瓶如何投放","T8-1"), ("旧电池往哪丢","T8-2"),
    ("香蕉的皮能堆进厨余桶吗","T8-3"), ("擦过嘴的纸巾怎么分","T8-4"),
    ("喝完奶茶剩的杯子怎么处理","T8-5"), ("外卖盒还能回收吗","T8-6"),
    ("快递纸箱扔哪个桶","T8-7"), ("药品过期怎么处理","T8-8"),
    ("玻璃瓶可以回收吗","T8-9"), ("坏掉的温度计","T3-5"),
    ("废旧灯管","T3-3"), ("脏陶瓷碎片和灰尘","T5-3")
]

if __name__ == "__main__":
    kb = Library()
    for prefix in ["", "请用简洁准确的语言回答，电子废弃物不要自行拆解，按当地规定分类，说明理由和注意事项。用户问题："]:
        ranks = []
        for q, gold in CASES:
            ids = list(kb.search(prefix+q))
            ranks.append(ids.index(gold)+1 if gold in ids else 0)
        print("prefixed" if prefix else "raw", ranks, "Hit@4", sum(bool(x) for x in ranks)/len(ranks),
              "MRR@4",sum(1/x for x in ranks if x)/len(ranks))
