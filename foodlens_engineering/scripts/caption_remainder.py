"""Confirm caption improvements off the 512 IDs used for reward screening."""
import argparse
from pathlib import Path
from foodlens.caption_metrics import score_captions
from foodlens.runtime import write_json
from scripts.ensemble import indexed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "subset", "baseline", "ranked", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    val = {k: r for k, r in indexed(args.manifest).items() if r["split"] == "val"}
    screened = indexed(args.subset)
    if len(val) != 1993 or len(screened) != 512 or not screened.keys() <= val.keys():
        raise ValueError("expected 512 screening images from the 1,993 validation images")
    refs = {k: [r["caption"]] for k, r in val.items() if k not in screened}
    result = {"population": "validation minus reward screen", "samples": len(refs)}
    for name in ("baseline", "ranked"):
        predictions = indexed(getattr(args, name))
        if predictions.keys() != val.keys():
            raise ValueError("incomplete validation predictions")
        texts = {i: predictions[i].get("caption", "") if predictions[i].get("status", "ok") == "ok"
                 else "" for i in refs}
        result[name] = score_captions(refs, texts)
    write_json(args.out, result)


if __name__ == "__main__":
    main()
