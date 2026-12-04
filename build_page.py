from pathlib import Path

HERE = Path(__file__).resolve().parent
d = (HERE / "data.json").read_text(encoding="utf-8")
t = (HERE / "template.html").read_text(encoding="utf-8")
(HERE / "index.html").write_text(t.replace("__DATA__", d.replace("</", "<\\/")), encoding="utf-8")
print("Wrote", HERE / "index.html")
