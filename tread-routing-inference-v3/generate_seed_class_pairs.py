"""Generate a class-balanced seed–class manifest for paired DiT experiments.

Classes can be supplied explicitly, loaded from a text file, or selected from a
dataset class range.  A fixed number of independent starting-noise seeds is
generated for every selected class.  The resulting JSON is directly readable by
``inference_routing_experiments.py``.
"""

import argparse
import json
import random
import re
from pathlib import Path


def parse_class_spec(value):
    """Parse comma-separated IDs and inclusive ranges, e.g. 0,3,10-15."""
    class_ids = []
    range_pattern = re.compile(r"^(\d+)-(\d+)$")
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        match = range_pattern.match(item)
        if match:
            start, end = map(int, match.groups())
            if end < start:
                raise ValueError(f"Invalid descending class range: {item}")
            class_ids.extend(range(start, end + 1))
        else:
            class_ids.append(int(item))
    if not class_ids:
        raise ValueError("No class IDs were provided")
    return class_ids


def load_class_file(path):
    """Read whitespace- or comma-separated class IDs/ranges from a text file."""
    content = Path(path).read_text(encoding="utf-8")
    return parse_class_spec(",".join(content.split()))


def validate_classes(class_ids, dataset_num_classes):
    if len(class_ids) != len(set(class_ids)):
        raise ValueError("The selected class list contains duplicate IDs")
    invalid = [
        class_idx
        for class_idx in class_ids
        if not 0 <= class_idx < dataset_num_classes
    ]
    if invalid:
        raise ValueError(
            f"Class IDs must be in [0, {dataset_num_classes - 1}]; "
            f"invalid values: {invalid[:10]}"
        )
    return list(class_ids)


def select_classes(args):
    if args.classes is not None:
        class_ids = parse_class_spec(args.classes)
        selection_method = "explicit"
    elif args.class_file is not None:
        class_ids = load_class_file(args.class_file)
        selection_method = "file"
    else:
        count = args.num_selected_classes
        if not 1 <= count <= args.dataset_num_classes:
            raise ValueError(
                "num_selected_classes must be between 1 and dataset_num_classes"
            )
        if args.class_selection == "first":
            class_ids = list(range(count))
        else:
            rng = random.Random(args.class_selection_seed)
            class_ids = sorted(rng.sample(range(args.dataset_num_classes), count))
        selection_method = args.class_selection
    return validate_classes(class_ids, args.dataset_num_classes), selection_method


def generate_pairs(
    class_ids,
    samples_per_class,
    noise_master_seed,
    seed_min,
    seed_max,
):
    if samples_per_class <= 0:
        raise ValueError("samples_per_class must be positive")
    total = len(class_ids) * samples_per_class
    if seed_max < seed_min or seed_max - seed_min + 1 < total:
        raise ValueError("The requested seed range does not contain enough unique seeds")

    noise_rng = random.Random(noise_master_seed)
    seeds = iter(noise_rng.sample(range(seed_min, seed_max + 1), total))
    pairs = []
    sample_id = 0
    for class_idx in class_ids:
        for noise_index in range(samples_per_class):
            pairs.append(
                {
                    "sample_id": sample_id,
                    "seed": next(seeds),
                    "class_idx": class_idx,
                    "noise_index_within_class": noise_index,
                }
            )
            sample_id += 1
    return pairs


def main(args):
    output = Path(args.output).resolve()
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"{output} already exists; pass --overwrite to replace it")

    class_ids, selection_method = select_classes(args)
    pairs = generate_pairs(
        class_ids=class_ids,
        samples_per_class=args.samples_per_class,
        noise_master_seed=args.noise_master_seed,
        seed_min=args.seed_min,
        seed_max=args.seed_max,
    )
    payload = {
        "format": "tread-class-balanced-seed-pairs-v2",
        "dataset_num_classes": args.dataset_num_classes,
        "num_selected_classes": len(class_ids),
        "selected_classes": class_ids,
        "class_selection": selection_method,
        "class_selection_seed": (
            args.class_selection_seed if selection_method == "random" else None
        ),
        "samples_per_class": args.samples_per_class,
        "count": len(pairs),
        "noise_master_seed": args.noise_master_seed,
        "noise_seed_range": [args.seed_min, args.seed_max],
        "pairs": pairs,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"Wrote {len(pairs)} pairs = {len(class_ids)} classes x "
        f"{args.samples_per_class} noises/class to {output}"
    )


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dataset-num-classes", type=int, default=1000)
    parser.add_argument("--samples-per-class", type=int, required=True)

    class_group = parser.add_mutually_exclusive_group(required=True)
    class_group.add_argument(
        "--classes",
        help="Exact class IDs/ranges, e.g. 0,7,42,100-112",
    )
    class_group.add_argument(
        "--class-file",
        help="Text file containing whitespace/comma-separated class IDs/ranges",
    )
    class_group.add_argument(
        "--num-selected-classes",
        type=int,
        help="Number of classes selected from 0..dataset-num-classes-1",
    )

    parser.add_argument(
        "--class-selection",
        choices=["random", "first"],
        default="random",
        help="Used only with --num-selected-classes",
    )
    parser.add_argument("--class-selection-seed", type=int, default=20260717)
    parser.add_argument("--noise-master-seed", type=int, default=20260718)
    parser.add_argument("--seed-min", type=int, default=0)
    parser.add_argument("--seed-max", type=int, default=2**31 - 1)
    parser.add_argument("--overwrite", action="store_true")
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
