"""Draw the figures and fill the two-page report from the saved results (no number is typed by hand)."""
import json
import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import RESULTS, ROOT
from .stats import mean_change

BLUE, ORANGE, INK, INK2, GRID, AXIS = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
REP = ROOT / "report"


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=9, color=INK, fontweight="bold", pad=8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.grid(axis="y", color=GRID, lw=.7)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=7.5, length=0)


def figures(dev, hold):
    """dev and hold are (daily returns, table, headline)."""
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.9), gridspec_kw={"width_ratios": [1.4, 1.1, .9]})
    a, d = ax[0], pd.concat([dev[0], hold[0]])
    for n, c, l in (("no_news", BLUE, "No news"), ("news", ORANGE, "News")):
        y = d[n].cumsum() * 100
        a.plot(d.index, y, color=c, lw=1.4)
        a.annotate(l, (d.index[-1], y.iloc[-1]), xytext=(4, 0), textcoords="offset points", fontsize=8, color=INK,
                   va="center")
    a.axhline(0, color=AXIS, lw=.8)
    a.margins(x=0)
    a.axvspan(hold[0].index[0], d.index[-1], color="#f1f1f1", lw=0, zorder=0)
    a.text(hold[0].index[len(hold[0]) // 2], 4, "Holdout", fontsize=8, color=INK2, ha="center")
    style(a, "Cumulative return before costs (%)")
    a, x = ax[1], np.linspace(0, 20, 41)
    for (q, t, _), ls, l, xy, ha in ((dev, "-", "2007-2020", (6, 6), "left"),
                                     (hold, "--", "2021-2025 holdout", (-5, -13), "right")):
        a.plot(x, (q.no_news.mean() - q.turn_no_news.mean() * x / 1e4) * 25200, color=BLUE, lw=1.6, ls=ls, label=l)
        be = t.loc["no_news", "breakeven_bps"]
        a.plot([be], [0], "o", color=BLUE, ms=7, mec="white", mew=1.5, zorder=3)
        a.annotate(f"{be:.1f} bps", (be, 0), xytext=xy, textcoords="offset points", fontsize=8, color=INK, ha=ha)
    a.axhline(0, color=INK2, lw=.9)
    a.set_xlim(-4, 21)
    a.set_xlabel("Cost per trade (bps)", fontsize=8, color=INK2)
    a.legend(fontsize=7.5, frameon=False, loc="lower left", labelcolor=INK2)
    style(a, "No-news return after costs (% a year)")
    a = ax[2]
    for k, ((_, _, h), c, l) in enumerate(((dev, BLUE, "2007-2020"), (hold, "#a3caf5", "2021-2025 holdout"))):
        v = [h["H2"]["gap_low_vix_ann"] * 100, h["H2"]["gap_high_vix_ann"] * 100]
        b = a.bar(np.arange(2) + (k - .5) * .38, v, width=.35, color=c, label=l)
        a.bar_label(b, fmt="%.1f", fontsize=8, color=INK, padding=2)
    a.set_xticks([0, 1], ["Low VIX", "High VIX"])
    a.axhline(0, color=AXIS, lw=.8)
    a.set_ylim(0, max(q.get_height() for q in a.patches) * 1.45)
    a.legend(fontsize=7.5, frameon=False, loc="upper right", labelcolor=INK2)
    style(a, "No-news minus news (% a year)")
    fig.tight_layout(w_pad=2.5)
    fig.savefig(REP / "figure.png", dpi=200, facecolor="white")
    plt.close(fig)


def load(tag):
    f = RESULTS / f"{tag}_headline.json"
    return json.loads(f.read_text()), pd.read_csv(RESULTS / f"{tag}_table.csv", index_col=0)


def results_rows(dev, hold):
    def cells(res):
        h, t = res
        pc = lambda v, s: f"{v * 100:+.1f}% <span>(t {s:+.1f})</span>"
        n, w = t.loc["no_news"], t.loc["news"]
        v = h["H2"]
        return [pc(n.ann_ret, n.t), pc(w.ann_ret, w.t), pc(h["H1"]["gap_ann"], h["H1"]["t"]),
                pc(v["gap_high_vix_ann"] - v["gap_low_vix_ann"], v["diff_t"]),
                f"{n.breakeven_bps:.1f} bps", pc(n.net5_ann, n.net5_t), pc(n.net10_ann, n.net10_t),
                pc(n.net20_ann, n.net20_t)]
    names = ["No-news reversal, before costs", "News reversal, before costs", "<b>H1: gap</b>",
             "<b>H2: gap, high minus low VIX</b>", "No-news break-even cost", "No-news after 5 bps", "<b>H3: no-news after 10 bps</b>",
             "No-news after 20 bps"]
    return "".join(f"<tr><td>{a}<td>{b}<td>{c}" for a, b, c in zip(names, cells(dev), cells(hold)))


def main():
    dev, hold = load("dev"), load("holdout")
    h, t = dev
    hh, ht = hold
    daily = {k: pd.read_csv(RESULTS / f"{k}_daily.csv", index_col=0, parse_dates=True) for k in ("dev", "holdout")}
    figures((daily["dev"], t, h), (daily["holdout"], ht, hh))
    drop, drop_t = mean_change(daily["dev"].no_news, daily["holdout"].no_news)
    reg = pd.read_csv(RESULTS / "dev_regression.csv", index_col=0)
    rob = pd.read_csv(RESULTS / "dev_robustness.csv", index_col=0)
    cov = pd.read_csv(RESULTS / "coverage.csv", index_col=0)
    ctx = dict(
        rows=results_rows(dev, hold), be=f"{t.loc['no_news', 'breakeven_bps']:.1f}",
        gross=f"{t.loc['no_news', 'ann_ret'] * 100:.1f}", gross_t=f"{t.loc['no_news', 't']:.1f}",
        net10=f"{abs(t.loc['no_news', 'net10_ann']) * 100:.1f}",
        gap=f"{h['H1']['gap_ann'] * 100:.1f}", gap_t=f"{h['H1']['t']:.2f}", gap_p=f"{h['H1']['p']:.2f}",
        lo=f"{h['H1']['ci_ann'][0] * 100:.1f}", hi=f"{h['H1']['ci_ann'][1] * 100:.1f}",
        m=f"{h['matched']['gap_5d_bps']:.0f}", m_t=f"{h['matched']['t']:.1f}",
        x=f"{abs(reg.loc['signal_x_news', 'coef']):.1f}", s=f"{reg.loc['signal', 'coef']:.1f}",
        x_t=f"{reg.loc['signal_x_news', 't']:.1f}",
        vh=f"{h['H2']['gap_high_vix_ann'] * 100:.1f}", vl=f"{h['H2']['gap_low_vix_ann'] * 100:.1f}",
        v_t=f"{h['H2']['diff_t']:.1f}", turn=f"{t.loc['no_news', 'turnover_wk']:.1f}",
        mn=f"{h['mean_abs_move']['no_news'] * 100:.1f}", mw=f"{h['mean_abs_move']['news'] * 100:.1f}",
        best=f"{rob.loc['without_10_best_days', 'no_news_ann'] * 100:.1f}",
        best_t=f"{rob.loc['without_10_best_days', 'no_news_t']:.1f}",
        npos=str(int((rob.gap_ann > 0).sum())), nall=str(len(rob)), nsig=str(int((rob.gap_t > 1.96).sum())),
        be_max=f"{rob.no_news_breakeven_bps.max():.1f}",
        c07=f"{cov.loc[2007, 'priced_and_news_known'] * 100:.0f}", c13=f"{cov.loc[2013, 'priced_and_news_known'] * 100:.0f}",
        unc=str(h["missing_stress"]["uncovered_removed_members"]),
        stress=f"{h['missing_stress']['no_news_ann_if_0.25_of_them_lose_60%'] * 100:.1f}",
        h_gross=f"{ht.loc['no_news', 'ann_ret'] * 100:.1f}", h_gross_t=f"{ht.loc['no_news', 't']:.1f}",
        h_be=f"{ht.loc['no_news', 'breakeven_bps']:.1f}", h_net10=f"{abs(ht.loc['no_news', 'net10_ann']) * 100:.1f}",
        h_gap=f"{hh['H1']['gap_ann'] * 100:.1f}", h_gap_t=f"{hh['H1']['t']:.1f}",
        h_lo=f"{hh['H1']['ci_ann'][0] * 100:.1f}", h_hi=f"{hh['H1']['ci_ann'][1] * 100:.1f}",
        h_alpha=f"{hh['alpha']['no_news']['alpha_ann'] * 100:.1f}", h_beta=f"{hh['alpha']['no_news']['Mkt']:.2f}",
        h_vh=f"{hh['H2']['gap_high_vix_ann'] * 100:.1f}", h_vl=f"{hh['H2']['gap_low_vix_ann'] * 100:.1f}",
        h_v_t=f"{hh['H2']['diff_t']:.1f}", drop=f"{abs(drop) * 100:.1f}", drop_t=f"{drop_t:.1f}")
    html = (REP / "template.html").read_text(encoding="utf8")
    for k, v in ctx.items():
        html = html.replace("{{" + k + "}}", v)
    assert "{{" not in html
    (REP / "report.html").write_text(html, encoding="utf8")
    exe = next((p for p in (shutil.which("msedge"), r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                            r"C:\Program Files\Google\Chrome\Application\chrome.exe") if p and Path(p).exists()), None)
    if exe:
        subprocess.run([exe, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={REP / 'report.pdf'}", (REP / "report.html").as_uri()],
                       check=True, capture_output=True, timeout=60)


if __name__ == "__main__":
    main()
