import json,time,re,threading,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from agent_runtime import completion,build,GUIDE
from knowledge import Library

groups = [
("可回收物","2-1:报纸 杂志 书本 纸箱 纸板 快递纸盒 办公纸;2-2:塑料瓶 洗衣液瓶 塑料桶 干净塑料盒;2-3:玻璃瓶 玻璃杯 平板玻璃 玻璃罐;2-4:易拉罐 罐头盒 金属锅 金属衣架 铁盒;2-5:旧衣服 旧书包 床单 毛巾 窗帘"),
("有害垃圾","3-1:纽扣电池 充电电池 锂电池 蓄电池;3-2:过期药品 过期药片 过期胶囊;3-3:荧光灯管 节能灯 含汞灯泡;3-4:油漆桶 杀虫剂瓶 消毒剂瓶 农药瓶;3-5:水银温度计 水银血压计;3-6:废胶片 废相纸 墨盒 硒鼓"),
("厨余垃圾","4-1:剩饭 剩菜 面条 米饭 馒头 鱼虾肉类残渣;4-2:菜叶 果皮 果核 烂水果 土豆皮 玉米粒 苹果皮 香蕉皮 白菜叶 西瓜皮;4-3:茶叶渣 咖啡渣 中药药渣;4-4:蛋壳 鸡骨 鱼骨 小块骨头 鸡蛋壳 小鱼骨"),
("其他垃圾","4-5:大骨头 贝壳 榴莲壳 椰子壳 玉米棒;5-1:用过的纸巾 湿纸巾 口罩 尿不湿 卫生巾;5-2:油污纸盒 污染塑料袋 污染餐盒 脏抹布;5-3:陶瓷碗 陶瓷杯 陶瓷花盆 砖瓦 灰土;5-4:烟头 烟灰;5-5:铝塑复合袋 难分离包装"),
("其他垃圾","5-2:油污严重的外卖盒 沾油的纸箱 洗不干净的塑料袋 油污严重的纸板 污染严重的塑料餐盒 洗不干净的塑料盒 重油污纸盒")]
cases=[]
for label,rows in groups:
    for part in rows.split(";"):
        gold,items=part.split(":")
        for item in items.split():
            prefix={"可回收物":"干净干燥的","厨余垃圾":"无包装的"}.get(label,"")
            if gold=="5-2":prefix="严重污染且洗不净的"
            q=prefix+item+"属于哪一类？按知识库四分类，首行只写一个类别，次行简述理由并引用编号。"
            cases.append((q,label,"T"+gold))
assert len(cases)==100,len(cases)
if __name__=="__main__":
    import sys
    retry="--regression" in sys.argv
    path=Path("live_regression.jsonl" if retry else "live100.jsonl")
    kb=Library()
    lock=threading.Lock()
    def search(q):
        with lock:return kb.search(q)
    def run(pair):
        i,(q,label,gold)=pair
        meter=[]
        start=time.monotonic()
        row=dict(id=i,q=q,label=label,gold=gold,usage=meter)
        try:
            g=build(search,lambda:"无图片",lambda m,t:completion(m,t,meter=meter))
            out=g.invoke(dict(messages=[dict(role="system",content=GUIDE+"无图片"),dict(role="user",content=q)],steps=0,trace=[]),{"configurable":{"thread_id":str(i)}})
            row.update(answer=out["messages"][-1]["content"],trace=out["trace"])
        except Exception as e:row["error"]=type(e).__name__+str(getattr(getattr(e,"response",None),"status_code",""))
        row["seconds"]=round(time.monotonic()-start,3)
        with lock:
            with open(path,"a",encoding="utf8") as f:f.write(json.dumps(row,ensure_ascii=False)+"\n")
    done={json.loads(x)["id"] for x in path.read_text(encoding="utf8").splitlines()} if path.exists() else set()
    with ThreadPoolExecutor(8) as pool:list(pool.map(run,[(i,c) for i,c in enumerate(cases,1) if i not in done and (not retry or i in {5,6,52,55,56,60,62,99,25,36,38,45,57})]))
