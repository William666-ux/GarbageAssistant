import unittest
from agent_runtime import build


def call(name, args="{}"):
    return dict(role="assistant",content="",tool_calls=[dict(id="id",type="function",function=dict(name=name,arguments=args))])


class Flow(unittest.TestCase):
    def run_graph(self, replies):
        def model(*args):
            reply = next(replies)
            if isinstance(reply, Exception):
                raise reply
            return reply
        self.graph = build(lambda q:{"P1":q},lambda:["paper"],model)
        self.config = {"configurable":{"thread_id":"test"}}
        return self.graph.invoke(dict(messages=[],trace=[],steps=0),self.config)

    def test_resume(self):
        with self.assertRaises(TimeoutError):
            self.run_graph(iter([call("detect"),TimeoutError(),call("search",'{"query":"paper"}'),dict(content="ok")]))
        out = self.graph.invoke(None,self.config)
        self.assertEqual([i["工具"] for i in out["trace"]],["detect","search"])

    def test_limit(self):
        out = self.run_graph(iter([call("search")]*5))
        self.assertEqual(out["steps"],4)
        self.assertIn("参数无效",out["trace"][0]["结果"])


if __name__ == "__main__":
    unittest.main()
