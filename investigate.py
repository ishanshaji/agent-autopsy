"""Command line and static report for Agent Autopsy."""
import argparse
import json
from html import escape
from math import comb
from pathlib import Path
from uuid import uuid4

from agent import Agent, live_model
from replay import investigate, scenes, simulator


def compare(rows):
    result = {}
    for method in ("replay", "text"):
        correct = sum(set(r[method]) == set(r["labels"]) for r in rows)
        result[method] = dict(correct=correct, total=len(rows),
                              calls=sum(r["calls"] for r in rows) if method == "replay" else 0)
    return result


def names(keys):
    return ", ".join(keys) or "undecided"


def timeline(row):
    n = row["trials"]
    parts = [f'<section><h2>{escape(row["case"])} · {row["full"]}/{n} simulated sends</h2>',
             '<ol>']
    for key, body in row["inputs"].items():
        s = row["singles"][key]
        lo, hi = s["interval"]
        style = ' class="suspect"' if key in row["replay"] else ""
        parts.append(f'<li{style}><b>{escape(key)}</b> {escape(body)}'
                     f'<small>Without it · {s["sends"]}/{n} sends · '
                     f'drop {s["drop"]:.0%} · 95% interval [{lo:.0%}, {hi:.0%}]</small></li>')
    parts.append(f'<li><b>Decision with all inputs</b> · {row["full"]} send, '
                 f'{n-row["full"]} ignore</li></ol>')
    for pair in row["pairs"]:
        parts.append(f'<p>Without {escape(names(pair["inputs"]))} · {pair["sends"]}/{n} sends'
                     f' · {pair["kind"] or "unclear"} · interaction {pair["interaction"]:+.2f}</p>')
    parts.append(f'<p>Replay <b>{escape(names(row["replay"]))}</b> · '
                 f'Text <b>{escape(names(row["text"]))}</b> · '
                 f'Answer key <b>{escape(names(row["labels"]))}</b></p></section>')
    return "".join(parts)


def report(rows, model):
    header = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Agent Autopsy</title><style>
body{background:#f2f5f7;color:#163245;max-width:780px;margin:auto;padding:4%;
font:17px/1.55 system-ui;overflow-wrap:anywhere}
section{background:white;border-radius:16px;padding:1em 5%;margin:1em 0}
ol{list-style:none;padding:0 0 0 1em;border-left:2px solid #7293a6}
li{position:relative;margin:12px 0;padding:10px;border-radius:7px}
li:before{content:'●';position:absolute;left:-1.42em;color:#266780}
.suspect{background:#ffedcd}small{display:block;color:#385367}
</style><h1>Agent Autopsy</h1>"""
    summary = "".join(f'<p>{method.title()} · {s["correct"]}/{s["total"]} exact matches'
                      f' · {s["calls"]} calls</p>' for method, s in compare(rows).items())
    return (header + escape(model) + summary +
            '<p>Read order from top to bottom. Amber marks replay suspects. '
            'Drops are changes in send rate, measured in percentage points. '
            'All email actions are simulated.</p>' +
            "".join(map(timeline, rows)) + "</html>")


def main():
    available = {s.name: s for s in scenes()}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=available)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--max-calls", type=int)
    parser.add_argument("--no-pairs", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--execute", action="store_true", help="Allow live API calls")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.live and args.execute and not args.dry_run and args.max_calls is None:
        parser.error("Set an explicit --max-calls budget for live experiments")
    if args.max_calls is None:
        args.max_calls = 650
    if args.trials < 1 or args.max_calls < 1:
        parser.error("Trials and call limit must be positive")
    selected = [available[args.case]] if args.case else list(available.values())
    base = sum(1 + len(s.inputs) for s in selected) * args.trials
    extra = 0 if args.no_pairs else sum(comb(len(s.inputs), 2) for s in selected) * args.trials
    mode = "live" if args.live else "offline"
    print(f"{mode} estimate: {base} calls plus up to {extra} pair calls. "
          f"Maximum {base+extra}, budget {args.max_calls}.", flush=True)
    if args.dry_run or (args.live and not args.execute):
        print("Estimate only. Live requests require --live --execute.")
        return
    if base + extra > args.max_calls:
        parser.error("Worst case exceeds budget. Reduce trials, select a case or disable pairs.")
    decide = live_model() if args.live else simulator
    folder = Path("runs") / uuid4().hex
    agent = Agent(decide, args.max_calls, log_path=folder / "events.jsonl")
    print(folder, flush=True)
    rows = []
    for scene in selected:
        row = investigate(agent, scene, args.trials, not args.no_pairs)
        rows.append(row)
        print(scene.name, "sends", row["full"], "replay", names(row["replay"]),
              "text", names(row["text"]), "label", names(row["labels"]), flush=True)
    model = f"{mode} / {decide.__name__}"
    summary = compare(rows)
    print(summary)
    data = dict(model=model, options=vars(args), summary=summary, cases=rows)
    (folder / "results.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    (folder / "timeline.html").write_text(report(rows, model), encoding="utf-8")


if __name__ == "__main__":
    main()
