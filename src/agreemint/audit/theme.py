"""Style sheet of the audit page, with a light and a dark theme (internal)."""
from __future__ import annotations

from ..colors import palette

__all__ = ["CSS", "color_overrides"]

CSS = """
:root{--surface:#ffffff;--panel:#ffffff;--ink:#0b0b0b;--ink-2:#52514e;--ink-3:#8a8984;--line:#e6e5e1;
--warn-bg:#fff6e0;--warn-line:#eda100;--info-bg:#e6f9f0;--info-line:#0e9f75;--empty:#f0efec;
--s1:#0e9f75;--s2:#8861d0;--s3:#eb6834;--s4:#2a78d6;--s5:#e34948;--s6:#2b519c;--s7:#eda100;--s8:#e87ba4;
--good:#0ca30c;--critical:#d03b3b;color-scheme:light}
:root[data-theme="dark"]{--surface:#1a1a19;--panel:#222220;--ink:#f0efec;--ink-2:#c3c2b7;--ink-3:#8f8e88;--line:#383835;
--warn-bg:#3a2f12;--warn-line:#c98500;--info-bg:#183026;--info-line:#12ad80;--empty:#2b2b29;--s1:#12ad80;--s2:#9d7fde;
--s3:#d95926;--s4:#3987e5;--s5:#e66767;--s6:#466fbd;--s7:#c98500;--s8:#d55181;color-scheme:dark}
*{box-sizing:border-box}body{margin:0;background:var(--surface);color:var(--ink);
font:15px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1040px;margin:0 auto;padding:32px 16px 64px}
h1{font-size:26px;margin:0 0 4px;letter-spacing:-.01em}h2{font-size:18px;margin:40px 0 6px}
header{display:flex;flex-wrap:wrap;align-items:flex-start;justify-content:space-between;gap:0 24px}
header>div:first-child{flex:1 1 420px;min-width:0}.brand{margin:5px 0 20px}
.logo{display:block;max-width:100%;height:auto}
.sub{color:var(--ink-2);margin:0 0 20px}.note{color:var(--ink-2);font-size:13.5px;margin:4px 0 12px;max-width:760px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:18px 0}
.tile{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.tile .k{color:var(--ink-2);font-size:13px}.tile .v{font-size:28px;font-weight:600;font-variant-numeric:tabular-nums}
.tile .d{color:var(--ink-3);font-size:12.5px}
.finding{border-left:3px solid var(--info-line);background:var(--info-bg);padding:9px 12px;border-radius:0 8px 8px 0;margin:8px 0}
.finding.warn{border-left-color:var(--warn-line);background:var(--warn-bg)}
.finding .tag{font-size:11.5px;font-weight:600;text-transform:uppercase;letter-spacing:.04em;color:var(--ink-2);margin-right:6px}
.chart{max-width:100%;height:auto;display:block;margin:8px 0 14px}.nowrap{white-space:nowrap}.chart text{font-size:12px}
.tick{fill:var(--ink-2)}.muted-t{color:var(--ink-3)}.muted{fill:var(--ink-3);font-size:11px}.val{font-size:12px;font-variant-numeric:tabular-nums}
.val-ink{fill:var(--ink);font-size:12px;font-variant-numeric:tabular-nums}
.grid{stroke:var(--line);stroke-width:1}.threshold{stroke:var(--ink-3);stroke-width:1.2;stroke-dasharray:5 4}
.cell-empty{fill:var(--empty)}.mark:hover rect,.mark:hover circle{opacity:.85}
.legend{display:flex;flex-wrap:wrap;gap:14px;margin:6px 0 0 44px;color:var(--ink-2);font-size:13px}
.key i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px;vertical-align:-1px}
.table-wrap{max-width:100%;overflow-x:auto;border:1px solid var(--line);border-radius:10px;background:var(--panel)}
table{border-collapse:collapse;width:100%;font-size:13.5px;font-variant-numeric:tabular-nums}
th,td{padding:7px 10px;text-align:left;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--ink-2);font-weight:600;font-size:12.5px;white-space:nowrap}tr:last-child td{border-bottom:0}
td.num{text-align:right}.pass{color:var(--good);font-weight:600}.fail{color:var(--critical);font-weight:600}
details{margin:10px 0}summary{cursor:pointer;color:var(--ink-2);font-size:13.5px}
code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12.5px}
.sig{color:var(--ink-3);font-size:12px;margin:-6px 0 10px;overflow-wrap:anywhere}.sig code{font-size:11.5px}
.read{color:var(--ink-2);font-size:13px;margin:-12px 0 18px;padding-left:0;list-style:none}
.read li{margin:1px 0}ol.sigs{color:var(--ink-3);font-size:12px;overflow-wrap:anywhere;padding-left:22px}
footer{margin-top:48px;color:var(--ink-3);font-size:12.5px}
.fig{margin:8px 0 14px;width:fit-content;max-width:100%}.fig .chart{margin:0}
.dl{display:flex;gap:6px;justify-content:flex-end;margin:0 0 4px}
.dl button{font:12px/1 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:var(--ink-2);background:var(--panel);
border:1px solid var(--line);border-radius:6px;padding:5px 9px;cursor:pointer}
.dl button:hover{color:var(--ink);border-color:var(--ink-3)}
@media print{.dl{display:none}}
"""

SERIES = 8


def color_overrides(colors) -> str:
    """CSS that replaces the series colors with the given ones."""
    if colors is None:
        return ""
    declarations = ";".join(f"--s{k + 1}:{c}" for k, c in enumerate(palette(colors)[:SERIES]))
    return f':root,:root[data-theme="dark"]{{{declarations}}}'
