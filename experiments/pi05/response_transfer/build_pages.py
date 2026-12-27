"""Render the experiment and study notes to local, offline HTML."""

import html
import re
from pathlib import Path
from urllib.parse import unquote

import markdown

STYLE = """
*{box-sizing:border-box}html{scroll-padding-top:24px}
body{margin:0;color:#193346;background:#f1f6f8;font:17px/1.9 system-ui,"Noto Sans CJK SC",sans-serif}
main{max-width:1040px;margin:32px auto;background:white;padding:clamp(18px,5vw,60px);border-top:6px solid #097b79}
header{display:flex;justify-content:space-between;align-items:center;gap:14px;font-size:.9rem;color:#4a6577}
h1,h2,h3{line-height:1.45;color:#103553}h1{font-size:clamp(28px,4vw,40px);letter-spacing:-1px}
h2{margin:2.1em 0 .7em;border-top:1px solid #c7d8e1;padding-top:1.1em;font-size:1.55em}h3{font-size:1.18em;margin-top:1.8em;color:#007473}
strong{color:#103553}a{color:#006966;text-underline-offset:4px;overflow-wrap:anywhere}a:hover{color:#a14622}
.toc{padding:14px 24px;border-radius:8px;background:#edf6f6}.toc ul{list-style:none;margin:0;padding:0}.toc>ul>li>ul{display:none}
.toc>ul{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(335px,100%),1fr));gap:4px 22px}.toc a{text-decoration:none;font-size:.94rem}
.table{overflow:auto;margin:20px 0}table{border-collapse:collapse;width:100%;font-size:.91rem;line-height:1.6;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:11px 12px;border-bottom:1px solid #dde8ec;min-width:90px}th{color:white;background:#21455b}tr:nth-child(even){background:#f4f8f9}
pre{padding:18px;background:#143349;color:#ecf6f9;border-radius:7px;overflow:auto;line-height:1.65;font-size:.9rem}
p code{background:#e6f4f3;padding:1px 5px;border-radius:3px}img{width:100%;height:auto;display:block;margin:24px auto}
img[src$="views.jpg"]{max-width:700px}li{margin:.36rem 0}footer{margin-top:2rem;text-align:right}p,li{overflow-wrap:anywhere}
@media(max-width:660px){body{font-size:16px}main{margin:0}ul{padding-left:1.3rem}th,td{min-width:110px}}
@media print{body,main{background:white;margin:0;padding:0;font-size:10pt}h2,h3{break-after:avoid}img,tr,pre{break-inside:avoid}.toc,footer{display:none}th{color:#15344a}}
"""


def render(path, other, label):
    p = Path(path)
    content = p.read_text()
    title = html.escape(content.splitlines()[0][2:])
    md = markdown.Markdown(
        extensions=["tables", "fenced_code", "sane_lists", "toc"],
        extension_configs={"toc": {"toc_depth": "2-2"}},
    )
    body = md.convert(content)
    for stem in ("README", "tables", "method"):
        body = body.replace(f'href="{stem}.md"', f'href="{stem}.html"')
    body = body.replace("<table>", '<div class="table"><table>').replace(
        "</table>", "</table></div>"
    )
    body = body.replace("</h1>", "</h1>" + md.toc, 1)
    page = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title><style>{STYLE}</style></head>
    <body><main id="top"><header><span>FR3　/　π0.5　 ·　离线实验笔记</span><a href="{other}">{label} →</a></header>{body}<footer><a href="#top">回到目录 ↑</a></footer></main></body></html>"""
    p.with_suffix(".html").write_text(page)


def check():
    for path in ["README.html", "tables.html", "method.html"]:
        p = Path(path)
        page = p.read_text()
        assert page.count("<h2") >= 4
        for url in re.findall(r'(?:src|href)="([^"]+)"', page):
            if url.startswith("#"):
                assert f'id="{url[1:]}"' in page, url
            elif not url.startswith("https://"):
                assert (p.parent / unquote(url)).is_file(), url
        print(
            path,
            "verified",
            page.count("<table>"),
            "tables",
            page.count("<img "),
            "figures",
        )


if __name__ == "__main__":
    render("README.md", "tables.html", "查看分组表")
    render("tables.md", "README.html", "看实验记录")
    render("method.md", "README.html", "返回实验报告")
    check()
