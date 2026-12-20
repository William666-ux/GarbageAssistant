from streamlit.testing.v1 import AppTest
from pathlib import Path
from unittest.mock import patch
from io import BytesIO

if __name__=="__main__":
    data=Path("examples/metal.jpg").read_bytes()
    with patch("streamlit.file_uploader",side_effect=lambda *args,**kwargs:BytesIO(data)):
        app=AppTest.from_file("main.py",default_timeout=120).run()
        app.radio[0].set_value("📷 垃圾图片识别").run()
        app.button[0].click().run()
        assert app.session_state["detection"][1]
        app.button[1].click().run()
        print(app.exception,app.error)
        assert app.session_state["advice"]
        print(app.session_state["advice"][:80])
        app.slider[0].set_value(.5).run()
        assert app.session_state["advice"] is None and app.session_state["detection"] is None
        print("PASS")
