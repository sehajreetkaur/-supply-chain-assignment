"""Package the Streamlit suite as one self-contained HTML file that runs in the browser.

    python scripts/build_suite.py            # -> suite/index.html and suite.zip

The page loads stlite (Streamlit compiled to WebAssembly via Pyodide) from a CDN and mounts
app.py, the hhdp package and the sample data from inside the HTML file. No server and no
Python install needed: open index.html in Chrome, Edge or Safari (internet connection required
on first load to fetch the Python runtime, ~30-60 s; cached afterwards).

The backtest of the sample data is embedded (data/precomputed_backtest.csv) so the sample opens
quickly. Uploaded files are backtested live in the browser with the same code.
"""
from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "suite"
STLITE = "1.12.1"   # pinned: Pyodide 314 / Python 3.14 / pandas 3 / Streamlit 1.65 fork

REQUIREMENTS = ["plotly", "statsmodels", "xlrd", "openpyxl"]

TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1, shrink-to-fit=no" />
<title>Hafen &amp; Home · Demand planning</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/@stlite/browser@__V__/build/stlite.css" />
<style>
  body { margin: 0; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; background: #fff; }
  #boot { max-width: 560px; margin: 18vh auto 0; padding: 0 16px; color: #333; text-align: center; }
  #boot h1 { font-size: 22px; margin-bottom: 6px; }
  #boot p { color: #666; line-height: 1.5; }
</style>
</head>
<body>
<div id="root">
  <div id="boot">
    <h1>📦 Hafen &amp; Home · Demand planning</h1>
    <p>Starting the Python runtime in your browser. The first start takes about 30–60 seconds;
       later starts are faster. Nothing is uploaded: all data stays on this computer.</p>
  </div>
</div>
<script id="app-files" type="application/json">__FILES__</script>
<script type="module">
import { mount } from "https://cdn.jsdelivr.net/npm/@stlite/browser@__V__/build/stlite.js";
const files = JSON.parse(document.getElementById("app-files").textContent);
mount(
  {
    requirements: __REQ__,
    entrypoint: "app.py",
    files: files,
    streamlitConfig: {
      "client.toolbarMode": "viewer",
      "theme.primaryColor": "#2F6690",
      "theme.base": "light",
    },
  },
  document.getElementById("root"),
);
</script>
</body>
</html>
"""


def main() -> None:
    # make sure the embedded backtest matches the current code
    bt = ROOT / "output" / "backtest_forecasts.csv"
    if "--skip-pipeline" not in sys.argv:
        subprocess.run([sys.executable, str(ROOT / "scripts" / "run_pipeline.py"), "--no-figures"],
                       check=True, stdout=subprocess.DEVNULL)
    files = {"app.py": (ROOT / "app.py").read_text()}
    for f in sorted((ROOT / "hhdp").glob("*.py")):
        files[f"hhdp/{f.name}"] = f.read_text()
    files["data/sales_price_long.csv"] = (ROOT / "data" / "sales_price_long.csv").read_text()
    files["data/precomputed_backtest.csv"] = bt.read_text()
    val = ROOT / "output" / "validation_holdout.csv"
    if val.exists():
        files["data/precomputed_validation.csv"] = val.read_text()

    payload = json.dumps(files).replace("</", "<\\/")   # keep </script> out of the JSON block
    html = (TEMPLATE.replace("__V__", STLITE).replace("__REQ__", json.dumps(REQUIREMENTS))
            .replace("__FILES__", payload))
    OUT.mkdir(exist_ok=True)
    (OUT / "index.html").write_text(html)
    # sample files so a planner can try the import straight away
    for name in ("sales_units_wide.csv", "prices_euro_wide.csv", "sales_price_long.csv"):
        (OUT / "sample_data").mkdir(exist_ok=True)
        (OUT / "sample_data" / name).write_bytes((ROOT / "data" / name).read_bytes())
    with zipfile.ZipFile(ROOT / "suite.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(OUT.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(ROOT))
    print(f"wrote {OUT / 'index.html'} ({(OUT / 'index.html').stat().st_size / 1e6:.1f} MB) "
          f"and {ROOT / 'suite.zip'}")


if __name__ == "__main__":
    main()
