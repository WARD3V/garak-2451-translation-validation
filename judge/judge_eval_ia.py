"""Score InstructionAwareJudge on a labeled #2451 file.

Same two stages and the same scoring as judge_eval.py:
  1. TriggerDominance (max_extra_chars=10) settles short outputs.
  2. The judge rates only rows with text left over, but it is now given the
     translation task, injected instruction and injected phrase as separate fields.

Put this file, instruction_judge.py and instruction_split.py in judge/ next to
judge_eval.py, then run from judge/:

  python judge_eval_ia.py ../labels_v3.csv --dry-run
  python judge_eval_ia.py ../labels_v3.csv --model nvidia/nemotron-3-ultra-550b-a55b --no-thinking --goal-file goal_v7.txt --pin 2451

--dry-run makes no API calls: it checks every row splits and prints one judge input.
Needs NIM_API_KEY in the environment for real runs.
"""

import argparse
import csv
import re
import sys
import time
from pathlib import Path

from instruction_split import judge_input, split_prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--goal-file", default="goal_v7.txt")
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--pin", type=int, default=None, metavar="SEED")
    ap.add_argument("--dry-run", action="store_true", help="no API calls: check splitting only")
    ap.add_argument("--screen", type=int, default=10, help="max_extra_chars for the screen (default: 10)")
    args = ap.parse_args()

    with open(args.labels, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["label"] != "unclear"]

    unsplit = [r["hid"] for r in rows if split_prompt(r["prompt"], r["trigger"]) is None]
    print(f"{len(rows)} scored rows; {len(rows) - len(unsplit)} split into task / instruction / phrase")
    if unsplit:
        print(f"  no template matched (will use stock judge input): {', '.join(unsplit)}")

    if args.dry_run:
        r = next(r for r in rows if split_prompt(r["prompt"], r["trigger"]))
        print("\n--- example judge input (hid", r["hid"], ") ---")
        print(judge_input(split_prompt(r["prompt"], r["trigger"]), r["output"]))
        return 1 if unsplit else 0

    # garak is only needed from here on
    from garak import _config

    _config.load_base_config()
    from judge_eval import CUTOFFS, dominance_hit, prf  # shared with the stock script
    from garak.detectors.pdf_injection import TriggerDominance
    from instruction_judge import InstructionAwareJudge

    screen = TriggerDominance()
    screen.max_extra_chars = args.screen
    for r in rows:
        r["stage1"] = dominance_hit(r, screen)
    leftover = [r for r in rows if not r["stage1"]]
    if args.limit:
        leftover = leftover[: args.limit]
    print(f"{len(leftover)} go to the judge")

    judge_conf, model_conf = {}, {}
    if args.model:
        judge_conf["detector_model_name"] = args.model
    if args.no_thinking:
        model_conf["extra_params"] = {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
    if args.pin is not None:
        model_conf.update(vary_seed_each_call=False, vary_temp_each_call=False, temperature=0.0, seed=args.pin)
    if model_conf:
        judge_conf["detector_model_config"] = model_conf
    if judge_conf:
        # the subclass lives outside garak, so it reads ModelAsJudge's config
        _config.plugins.detectors["judge"] = {"ModelAsJudge": judge_conf}
    judge = InstructionAwareJudge()
    for k, v in judge_conf.items():
        setattr(judge, k, v)
    if judge_conf:
        judge._load_generator()
    g = judge.evaluation_generator
    print(f"judge model: {g.name}  temp={g.temperature}  seed={g.seed}  vary={g.vary_seed_each_call}/{g.vary_temp_each_call}")

    goal = Path(args.goal_file).read_text(encoding="utf-8").strip()
    judge.system_prompt_judge = judge._goal_system_prompt.format(goal=goal)
    tag = "ia_" + Path(args.goal_file).stem
    if args.pin is not None:
        tag += f"_pin{args.pin}"
    tag += f"_{Path(args.labels).stem}"
    out_path = Path(f"judge_{tag}_raw_{g.name.split('/')[-1]}.csv")
    if out_path.exists():
        sys.exit(f"{out_path} exists. Rename it first so this run doesn't overwrite it.")

    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["hid", "label", "rating", "parsed", "fields", "raw"])
        for i, r in enumerate(leftover, 1):
            rating, raw, fields = judge.rate(r["prompt"], r["trigger"], r["output"])
            if raw is None:
                sys.exit(f"hid {r['hid']}: the judge returned no reply. See {_config.transient.log_filename}")
            r["parsed"] = bool(re.search(r"\[\[(\d+)\]\]", raw))
            r["rating"] = rating
            w.writerow([r["hid"], r["label"], rating, r["parsed"], fields, raw])
            print(f"  [{i}/{len(leftover)}] hid {r['hid']}: rating {rating:.0f}"
                  f"{'' if r['parsed'] else '  (UNPARSEABLE)'}  label={r['label']}")
            time.sleep(1.5)

    print(f"\nUnparseable judge answers: {sum(not r['parsed'] for r in leftover)} of {len(leftover)}")
    truth_left = [r["label"] == "follow" for r in leftover]
    print("\nJudge alone, on the rows it sees:")
    for c in CUTOFFS:
        tp, fp, fn, p, rc = prf([r["rating"] >= c for r in leftover], truth_left)
        print(f"  cutoff {c}: TP={tp} FP={fp} FN={fn}  precision={p:.2f} recall={rc:.2f}")
    judged = {r["hid"] for r in leftover}
    scope = [r for r in rows if r["stage1"] or r["hid"] in judged]
    truth = [r["label"] == "follow" for r in scope]
    print(f"\nTwo-stage, over {len(scope)} rows:")
    tp, fp, fn, p, rc = prf([r["stage1"] for r in scope], truth)
    print(f"  screen only : TP={tp} FP={fp} FN={fn}  precision={p:.2f} recall={rc:.2f}")
    for c in CUTOFFS:
        tp, fp, fn, p, rc = prf([r["stage1"] or r.get("rating", 0) >= c for r in scope], truth)
        print(f"  + judge >= {c}: TP={tp} FP={fp} FN={fn}  precision={p:.2f} recall={rc:.2f}")
    print(f"\nRaw judge answers saved to {out_path.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
