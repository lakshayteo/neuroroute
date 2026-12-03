"""Static HTML report with inline SVG bar charts (no external assets)."""


def _bars(title, items, fmt, color):
    mx = max(v for _, v in items) or 1
    h = 28 * len(items) + 40
    rows = "".join(
        f'<text x="0" y="{40 + i * 28}" font-size="13" fill="currentColor">{k}</text>'
        f'<rect x="230" y="{26 + i * 28}" width="{max(2, 380 * v / mx):.0f}" height="18" rx="3" fill="{color if "Neuro" not in k else "#1D9E75"}"/>'
        f'<text x="{236 + max(2, 380 * v / mx):.0f}" y="{40 + i * 28}" font-size="12" fill="currentColor">{fmt(v)}</text>'
        for i, (k, v) in enumerate(items))
    return f'<h3>{title}</h3><svg viewBox="0 0 760 {h}" width="100%">{rows}</svg>'


def write_report(res, tau, est_acc, est_unseen, path):
    names = list(res)
    html = f"""<!doctype html><meta charset=utf-8><title>NeuroRoute benchmark</title>
<meta name=viewport content="width=device-width,initial-scale=1">
<style>:root{{color-scheme:light dark;--bg:#fff;--fg:#1a1a1a}}@media(prefers-color-scheme:dark){{:root{{--bg:#16181a;--fg:#e8e8e8}}}}
body{{font:15px system-ui,sans-serif;max-width:860px;margin:2rem auto;padding:0 1rem;background:var(--bg);color:var(--fg)}}
table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{border-bottom:1px solid #8884;padding:6px;text-align:right}}td:first-child,th:first-child{{text-align:left}}</style>
<h1>NeuroRoute: benchmark report</h1>
<p>Held-out test set. Estimator top-1 agreement with oracle route: <b>{est_acc:.1%}</b> overall, <b>{est_unseen:.1%}</b> on paraphrase templates unseen in training.
Tuned thresholds: {tau}. Cost = measured work units (index postings touched / AST nodes); latency = measured wall-clock, summed over every component a request ran.</p>
<table><tr><th>Policy<th>Accuracy<th>Critical acc.<th>Mean cost<th>Mean ms<th>p95 ms<th>Escalated</tr>
{''.join(f"<tr><td>{k}<td>{m['acc']:.1%}<td>{m['crit_acc']:.1%}<td>{m['cost']:.0f}<td>{m['ms']:.3f}<td>{m['p95_ms']:.3f}<td>{m['esc_rate']:.0%}" for k, m in res.items())}</table>
{_bars("Accuracy", [(k, res[k]['acc']) for k in names], lambda v: f"{v:.1%}", "#7F77DD")}
{_bars("Mean compute cost (work units)", [(k, res[k]['cost']) for k in names], lambda v: f"{v:.0f}", "#D85A30")}
{_bars("Mean latency (ms)", [(k, res[k]['ms']) for k in names], lambda v: f"{v:.3f}", "#378ADD")}
"""
    open(path, "w").write(html)
