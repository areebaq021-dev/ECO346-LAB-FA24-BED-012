import os
import requests
import numpy as np
import pandas as pd
import geopandas as gpd
import mapclassify as mc
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Patch

BASE = "https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/"
os.makedirs("figures", exist_ok=True)

# D3: weighted vs unweighted
hh = pd.read_csv(BASE + "pslm_hh_subset.csv", low_memory=False)
m = gpd.read_file(BASE + "geo/pak_districts_pslm2019.gpkg")

for d in (hh, m):
    d["dist_code"] = d.dist_code.astype(str).str.replace(r"\.0$", "", regex=True)

v = hh.dropna(subset=["hh_inc_remit_for", "hhweight"]).copy()
v["r"] = v.hh_inc_remit_for > 0
v["wr"] = v.r * v.hhweight
g = v.groupby("dist_code")
shares = {
    "Weighted": 100 * g.wr.sum() / g.hhweight.sum(),
    "Unweighted": 100 * g.r.mean(),
}
m["n"] = m.dist_code.map(hh.groupby("dist_code").size())

cols = np.array(["#f7fbff", "#c6dbef", "#6baed6", "#2171b5", "#08306b"])
fig, ax = plt.subplots(1, 2, figsize=(14, 8))

for a, (name, s) in zip(ax, shares.items()):
    x = m.dist_code.map(s)
    b = mc.FisherJenks(x.dropna(), k=5).bins
    c = [cols[np.searchsorted(b, i)] if pd.notna(i) else "#bdbdbd" for i in x]
    m.plot(ax=a, color=c, edgecolor="#555555", linewidth=.3)
    m[m.n < 50].plot(ax=a, facecolor="none", edgecolor="orange", hatch="////")

    low = np.r_[s.min(), b[:-1]]
    h = [
        Patch(fc=col, ec="black", label=f"{l:.1f} to {u:.1f}%")
        for col, l, u in zip(cols, low, b)
    ]
    h += [
        Patch(fc="#bdbdbd", label="not surveyed"),
        Patch(fc="white", ec="orange", hatch="////", label="under 50 households"),
    ]

    a.legend(handles=h, loc="lower right", fontsize=7, title="% of households")
    a.set_title(f"{name}: foreign remittances, PSLM 2019-20\nWGS84 lat/lon")
    a.set_axis_off()
    print(name, "Khyber:", round(s["112"], 2), "class", np.searchsorted(b, s["112"]) + 1, "breaks", b.round(2))

fig.tight_layout()
fig.savefig("figures/d3_weighted_vs_unweighted.png", dpi=300, bbox_inches="tight")
plt.show()
