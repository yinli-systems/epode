"""se_html.py -- small stdlib HTML -> readable text converter for Stack Exchange posts (paragraphs, lists, code blocks, quotes; math $..$ kept)."""
import re, html
from html.parser import HTMLParser

class _P(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out = []; self.pre = 0; self.list = []; self.quote = 0; self.img = 0
    def _nl(self, n=2):
        s = "".join(self.out)
        if not s: return
        have = len(s) - len(s.rstrip("\n"))
        if have < n: self.out.append("\n" * (n - have))
    def handle_starttag(self, tag, attrs):
        if tag == "pre": self._nl(); self.out.append("```\n"); self.pre += 1
        elif tag == "code" and not self.pre: self.out.append("`")
        elif tag in ("p", "div", "br", "hr"): self._nl(1 if tag == "br" else 2)
        elif tag in ("ul", "ol"): self.list.append([tag, 0]); self._nl()
        elif tag == "li":
            self._nl(1)
            if self.list:
                self.list[-1][1] += 1
                self.out.append("  " * (len(self.list) - 1) + (f"{self.list[-1][1]}. " if self.list[-1][0] == "ol" else "- "))
        elif tag == "blockquote": self._nl(); self.quote += 1; self.out.append("> ")
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6"): self._nl(); self.out.append("#" * min(int(tag[1]) + 1, 6) + " ")
        elif tag == "img": self.out.append("[image]")
        elif tag in ("strong", "b"): self.out.append("**")
        elif tag in ("em", "i"): self.out.append("*")
    def handle_endtag(self, tag):
        if tag == "pre": self.pre -= 1; self._nl(1); self.out.append("```"); self._nl()
        elif tag == "code" and not self.pre: self.out.append("`")
        elif tag in ("p", "div", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6"):
            if tag in ("ul", "ol") and self.list: self.list.pop()
            self._nl()
        elif tag == "blockquote": self.quote -= 1; self._nl()
        elif tag in ("strong", "b"): self.out.append("**")
        elif tag in ("em", "i"): self.out.append("*")
    def handle_data(self, data):
        if self.pre: self.out.append(data)
        else:
            d = re.sub(r"\s+", " ", data)
            if self.quote and "\n" in "".join(self.out[-1:]): self.out.append("> ")
            self.out.append(d)

def html_to_text(h):
    p = _P(); p.feed(h); p.close()
    t = "".join(p.out)
    t = re.sub(r"[ \t]+\n", "\n", t); t = re.sub(r"\n{3,}", "\n\n", t)
    t = t.replace("**\n**", "\n").replace("****", "")
    return t.strip()
