"""Extract the authors' rendered figures from knitted HTML (R Markdown / Quarto / Jupyter HTML export).

Images embedded as base64 PNG are identified by the last section heading before them, or by their
1-based index ("#3=FigA"), e.g. when one heading holds many figures. Without a mapping, lists index,
size, heading and the last code line echoed before each image (structure only: use this first to
pick the figures without looking at them).

usage: python -I extract_html_figures.py <file.html>                       # list
       python -I extract_html_figures.py <file.html> <out_dir> "Heading A=FigA" "Heading B=FigB"
Writes <out_dir>/original_<name>.png and appends to <out_dir>/original_figures.yaml
(source file, heading, sha256 of the PNG) for the report's provenance table.
"""
import base64
from html import unescape
import hashlib
import os
import re
import sys


def images(html):
  for m in re.finditer(r'<img[^>]*?src="data:image/png;base64,([A-Za-z0-9+/=]+)"', html):
    heads = re.findall(r"<h[1-6][^>]*>(.*?)</h[1-6]>", html[:m.start()], flags=re.S)
    code = re.findall(r"<pre[^>]*><code>(.*?)</code></pre>", html[:m.start()], flags=re.S)
    lines = [l.strip() for l in unescape(re.sub(r"<[^>]+>", "", code[-1])).splitlines() if l.strip()] if code else []
    yield (re.sub(r"<[^>]+>", "", heads[-1]).strip() if heads else ""), (lines[-1] if lines else ""), base64.b64decode(m.group(1))


def main():
  src = sys.argv[1]
  html = open(src).read()
  if len(sys.argv) < 4:
    for i, (heading, code, png) in enumerate(images(html), 1):
      print(f"#{i:<3} {len(png):>9} bytes  {heading}  | {code}")
    return
  out_dir = sys.argv[2]
  wanted = dict(x.split("=", 1) for x in sys.argv[3:])
  os.makedirs(out_dir, exist_ok=True)
  found = 0
  with open(os.path.join(out_dir, "original_figures.yaml"), "a") as y:
    for i, (heading, code, png) in enumerate(images(html), 1):
      key = f"#{i}" if f"#{i}" in wanted else heading
      if key in wanted:
        name = wanted[key]
        with open(os.path.join(out_dir, f"original_{name}.png"), "wb") as f:
          f.write(png)
        y.write(f"{name}: {{source: '{src}', heading: '{heading}', index: {i}, sha256_png: {hashlib.sha256(png).hexdigest()}}}\n")
        found += 1
  print(f"extracted {found} of {len(wanted)} from {src}")
  if found < len(wanted):
    sys.exit(1)


if __name__ == "__main__":
  main()
