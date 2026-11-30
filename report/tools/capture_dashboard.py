"""Capture the dashboard screenshots used in the report, at fixed selections, in light theme.

Needs a running dashboard (python -m streamlit run app.py) and Google Chrome.
Usage:  python report/tools/capture_dashboard.py [--url http://localhost:8501]
Writes report/screenshots/*.png. Each block is cropped from its heading to the next heading.
Requires the `websocket-client` package.
"""

import argparse
import base64
import json
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import websocket

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
OUT = Path(__file__).resolve().parents[1] / "screenshots"
PORT = 9334
WIDTH = 1000  # narrower than a desktop window so text is larger relative to the image
OVERVIEW_WIDTH = 1350  # the overview keeps the sidebar open, so it needs a wider window
SCALE = 3


class Page:
    def __init__(self, url: str):
        self.profile = tempfile.mkdtemp()
        self.chrome = subprocess.Popen(
            [CHROME, "--headless=new", "--disable-gpu", f"--remote-debugging-port={PORT}", "--hide-scrollbars",
             f"--user-data-dir={self.profile}", f"--window-size={WIDTH},900", "about:blank"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(50):
            try:
                tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json"))
                target = next(t for t in tabs if t["type"] == "page")
                break
            except Exception:
                time.sleep(0.2)
        self.ws = websocket.create_connection(target["webSocketDebuggerUrl"], timeout=60)
        self.counter = 0
        self.call("Page.enable")
        self.call("Emulation.setEmulatedMedia", features=[{"name": "prefers-color-scheme", "value": "light"}])
        self.resize(900)
        self.call("Page.navigate", url=url)
        time.sleep(3)
        self.settle()

    def call(self, method, **params):
        self.counter += 1
        self.ws.send(json.dumps({"id": self.counter, "method": method, "params": params}))
        while True:
            message = json.loads(self.ws.recv())
            if message.get("id") == self.counter:
                return message.get("result", {})

    def js(self, expression):
        return self.call("Runtime.evaluate", expression=expression, awaitPromise=True,
                         returnByValue=True).get("result", {}).get("value")

    def resize(self, height):
        self.call("Emulation.setDeviceMetricsOverride", width=WIDTH, height=int(height), deviceScaleFactor=SCALE,
                  mobile=False)

    def settle(self, timeout=60):
        start = time.time()
        while time.time() - start < timeout:
            state = self.js("(() => { const s = document.querySelector('[data-testid=\"stStatusWidget\"]');"
                            " return (s ? s.innerText : '') + '|' + document.querySelectorAll('.js-plotly-plot').length })()")
            if state and "Running" not in state and not state.endswith("|0"):
                time.sleep(2.5)
                return
            time.sleep(0.5)

    def full_height(self):
        height = self.js("document.querySelector('[data-testid=\"stMain\"]').scrollHeight")
        self.resize(height + 40)
        time.sleep(2)

    def click(self, expression):
        """expression: JS returning [x, y] of the element to click (viewport covers the whole page)."""
        point = self.js(expression)
        if not point:
            raise RuntimeError(f"nothing to click: {expression[:80]}")
        for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
            self.call("Input.dispatchMouseEvent", type=kind, x=point[0], y=point[1], button="left", clickCount=1)
            time.sleep(0.5)
        time.sleep(1.5)
        self.settle()
        self.full_height()

    def collapse_sidebar(self):
        self.js("(() => { const b = document.querySelector('[data-testid=\"stSidebarCollapseButton\"] button')"
                " || document.querySelector('[data-testid=\"stSidebarHeader\"] button'); if (b) b.click(); })()")
        time.sleep(1.5)
        self.settle()
        self.full_height()

    def shot(self, name, start, end=None, whole_width=False, pad=12, column=False):
        """Crop from the element whose text starts with `start` (or just below it with "after:<text>") to the top of the one starting with `end`,
        to the bottom of it with "bottom:<text>", or to the page end."""
        box = self.js(f"""(() => {{
            const find = t => [...document.querySelectorAll('h1,h2,h3,h4,p,div[data-testid="stMarkdownContainer"]')]
                               .find(e => e.innerText.trim().startsWith(t));
            const st = {json.dumps(start)};
            const first = find(st.startsWith('after:') ? st.slice(6) : st);
            const main = ({json.dumps(column)} ? first.closest('[data-testid="stColumn"]')
                          : document.querySelector('[data-testid="stMainBlockContainer"]')).getBoundingClientRect();
            const r0 = first.getBoundingClientRect();
            const a = st.startsWith('after:') ? {{top: r0.bottom + 4}} : r0;
            const e = {json.dumps(end)};
            const b = !e ? document.querySelector('[data-testid="stMain"]').scrollHeight
                    : e.startsWith('bottom:') ? find(e.slice(7)).getBoundingClientRect().bottom + 8
                    : find(e).getBoundingClientRect().top;
            const box = {json.dumps(column)} ? first.closest('[data-testid="stColumn"]')
                        : document.querySelector('[data-testid="stMainBlockContainer"]');
            const style = getComputedStyle(box);
            const left = parseFloat(style.paddingLeft), right = parseFloat(style.paddingRight);
            return [main.left + left, a.top + window.scrollY, main.width - left - right, b - a.top];
        }})()""")
        x, y, width, height = box
        if whole_width:
            x, width = 0, WIDTH
        clip = {"x": max(0, x - pad), "y": max(0, y - pad), "width": width + 2 * pad, "height": height + pad,
                "scale": 1}
        data = self.call("Page.captureScreenshot", format="png", captureBeyondViewport=True, clip=clip)["data"]
        (OUT / f"{name}.png").write_bytes(base64.b64decode(data))
        print("saved", name, [round(v) for v in box])

    def shot_from_top(self, name, end, pad=12):
        """Whole window width (sidebar included) from the top of the page to the bottom of the element whose text
        starts with `end`."""
        bottom = self.js(f"""(() => {{
            const e = [...document.querySelectorAll('h1,h2,h3,h4,p,div[data-testid="stMarkdownContainer"]')]
                      .find(e => e.innerText.trim().startsWith({json.dumps(end)}));
            return e.getBoundingClientRect().bottom + window.scrollY; }})()""")
        clip = {"x": 0, "y": 0, "width": WIDTH, "height": bottom + pad, "scale": 1}
        data = self.call("Page.captureScreenshot", format="png", captureBeyondViewport=True, clip=clip)["data"]
        (OUT / f"{name}.png").write_bytes(base64.b64decode(data))
        print("saved", name, [WIDTH, round(bottom)])

    def shot_chart(self, name, heading, pad=8):
        """Only the first chart after the heading that starts with `heading` (no headline or caption text)."""
        box = self.js(f"""(() => {{
            const h = [...document.querySelectorAll('h1,h2,h3')].find(e => e.innerText.trim().startsWith({json.dumps(heading)}));
            const chart = [...document.querySelectorAll('.js-plotly-plot')]
                          .find(c => h.compareDocumentPosition(c) & Node.DOCUMENT_POSITION_FOLLOWING);
            const r = chart.getBoundingClientRect();
            return [r.left, r.top + window.scrollY, r.width, r.height]; }})()""")
        x, y, width, height = box
        clip = {"x": x - pad, "y": y - pad, "width": width + 2 * pad, "height": height + 2 * pad, "scale": 1}
        data = self.call("Page.captureScreenshot", format="png", captureBeyondViewport=True, clip=clip)["data"]
        (OUT / f"{name}.png").write_bytes(base64.b64decode(data))
        print("saved", name, [round(v) for v in box])

    def close(self):
        self.chrome.terminate()


def radio(group, label):
    """JS returning the click point of option `label` in the control (button group or radio) labelled `group`."""
    return ("(() => { const boxes = [...document.querySelectorAll('[data-testid=\"stElementContainer\"]')]"
            f".filter(e => e.innerText.trim().startsWith({json.dumps(group)}));"
            " const box = boxes[boxes.length - 1];"
            f" const opt = [...box.querySelectorAll('button, label')].find(e => e.innerText.trim() === {json.dumps(label)});"
            " opt.scrollIntoView({block: 'center'}); const r = opt.getBoundingClientRect();"
            " return [r.left + r.width / 2, r.top + r.height / 2]; })()")


LARGEST = ("(() => { const b = [...document.querySelectorAll('button')].find(e => e.innerText.includes('Largest error'));"
           " const r = b.getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; })()")
RUN_DETAILS = ("(() => { const s = [...document.querySelectorAll('summary')].find(e => e.innerText.includes('Run details'));"
               " const r = s.getBoundingClientRect(); return [r.left + 20, r.top + r.height / 2]; })()")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8501/")
    url = parser.parse_args().url
    OUT.mkdir(parents=True, exist_ok=True)

    global WIDTH
    WIDTH = OVERVIEW_WIDTH
    page = Page(url)  # sidebar open, Scaffold split (the report shows one split type at a time), all seeds, validation
    try:
        page.click(radio("Split type", "Scaffold"))
        page.full_height()
        page.shot_from_top("overview", "RMSE on validation molecules")
    finally:
        page.close()
    WIDTH = 1000
    page = Page(url)
    try:
        page.collapse_sidebar()
        page.shot("characteristics", "after:Error rises most", "Functional groups:")  # skip the pooled headline
    finally:
        page.close()

    for split in ("Random", "Scaffold"):  # one split type at a time: all 3 seeds of that split
        page = Page(url)
        try:
            page.click(radio("Split type", split))
            page.collapse_sidebar()
            page.shot(f"residuals_{split.lower()}", "Error across the solubility range", "bottom:Teal: mean error", column=True)
            page.shot(f"groups_{split.lower()}", "Functional groups:", "Individual molecules", column=True)
            if split == "Scaffold":  # largest scaffold error (norbormide) and its detail
                page.click(LARGEST)
                page.shot("molecule", "Individual molecules", "bottom:Closest training molecule")
                page.shot_chart("heatmap", "Hard for every model")
        finally:
            page.close()

    page = Page(url)  # one run: seed 1, to show its training curves
    try:
        page.click(RUN_DETAILS)
        page.click(radio("Seed", "1"))
        page.collapse_sidebar()
        page.shot("training", "Training of", "Overall accuracy")
    finally:
        page.close()


if __name__ == "__main__":
    main()
