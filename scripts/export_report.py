"""Build a locally viewable and printable version of the technical report."""
import base64
from pathlib import Path

from markdown_it import MarkdownIt


DOCS = Path(__file__).resolve().parents[1] / 'docs'


def main():
    source = DOCS / 'Go2 3DGS 长距离图像目标导航改进技术报告.md'
    body = MarkdownIt('commonmark', {'html': False}).enable('table').render(source.read_text())
    for name in ('system', 'trajectories', 'timeline', 'comparison'):
        relative = f'final/{name}.png'
        encoded = base64.b64encode((DOCS / relative).read_bytes()).decode('ascii')
        body = body.replace(f'src="{relative}"', f'src="data:image/png;base64,{encoded}"')
    page = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Go2 3DGS 长距离图像目标导航改进技术报告</title>
<style>
body{max-width:1080px;margin:auto;padding:4vw;color:#172b42;line-height:1.82;
font-family:"Noto Sans CJK SC","Microsoft YaHei",sans-serif}
header{border-top:6px solid #007764;color:#007764;font-weight:bold;padding:1em 0}
header a{float:right}h1{line-height:1.4;margin:.2em 0 1em}
h2{margin-top:2em;border-bottom:2px solid #dce5eb;padding-bottom:.3em}
h3,strong{color:#007764}a{color:#2465b7;text-underline-offset:.2em}
table{width:100%;font-size:.9em;border-collapse:collapse;line-height:1.5}
th,td{text-align:left;padding:.65em .5em;border-bottom:1px solid #dce5eb}
th{background:#172b42;color:white}tr:nth-child(even){background:#f1f6f7}
img{display:block;width:100%;break-inside:avoid}
pre{white-space:pre-wrap;overflow-wrap:anywhere;padding:1em;background:#f1f6f7}
@media(max-width:800px){table{display:block;overflow:auto}header a{float:none;display:block}}
@media print{body{font-size:10pt;padding:0}h1,h2,h3{break-after:avoid}
table,tr{break-inside:avoid}th{color:#172b42}a{color:inherit}pre{font-size:8pt}}
</style>
<header>机器人导航课程实验　/　MuJoCo
<a href="final/go2-22101-5.mp4">查看并排演示视频</a></header>
<main>""" + body + '</main></html>'
    (DOCS / 'report.html').write_text(page)


if __name__ == '__main__':
    main()
