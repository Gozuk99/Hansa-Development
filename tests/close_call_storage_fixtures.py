"""Exercise legacy storage mechanics directly without exposing old CLI writers."""

import pickle

from tools import capture_close_calls as collector
from training.practice_overlap import verify_practice_disjoint


def capture_fixture(argv):
    """Route synthetic legacy write fixtures to their low-level storage functions."""
    parser = collector._capture_parser()
    args = parser.parse_args(argv)
    if (
        args.show_capture
        or args.retire_practice
        or args.list_late_steps
        or args.list_close_steps
        or args.trusted_mature_model is None
    ):
        return collector.main(argv)
    try:
        if args.trusted_non_eval_practice:
            inputs = [
                collector.trusted_close_call_input(path) for path in args.saves[: args.max_inputs]
            ]
            verify_practice_disjoint([game for game, _ in inputs], args.held_out_suite)
        model, digest = collector._load_mature_model(args.trusted_mature_model)
        if args.trusted_non_eval_practice:
            report = collector.capture_practice(args, inputs, model, digest)
            print(collector.json.dumps(report, sort_keys=True))
            return 0
        if args.save_close_steps:
            report = collector.save_evaluation_close_calls(args, model, digest)
            print(collector.json.dumps(report, indent=2, sort_keys=True))
            return int(bool(report["summary"]["archives_rejected"] or report["storage"]["invalid"]))
        if args.evaluation_record:
            args.evaluation_record = args.evaluation_record[0]
            report = collector.capture_evaluation_step(args, model, digest)
        else:
            report = collector.run(args, model, digest)
    except (OSError, ValueError, RuntimeError, EOFError, pickle.UnpicklingError) as error:
        parser.exit(1, f"Capture stopped: {error}\n")
    print(collector.json.dumps(report, sort_keys=True))
    return int(report["invalid"] > 0)
