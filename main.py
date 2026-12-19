"""Command line entry point for training and evaluating the fruit picker policy."""

import argparse
import logging
from pathlib import Path

from config import Config
from trainer import Trainer


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train or evaluate a PPO fruit picker policy.")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--log-file", type=Path, help="Also write logs to this file")
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="Train a policy and save it to checkpoint_path")
    train.add_argument("-c", "--config", type=Path, required=True, help="Path to the JSON config")

    evaluate = commands.add_parser("eval", help="Evaluate the policy saved at checkpoint_path")
    evaluate.add_argument("-c", "--config", type=Path, required=True, help="Path to the JSON config")
    evaluate.add_argument("--episodes", type=int, default=5)
    evaluate.add_argument("--gui", action="store_true", help="Open the PyBullet GUI while evaluating")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if args.log_file:
        handlers.append(logging.FileHandler(args.log_file))
    logging.basicConfig(
        level=args.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s", handlers=handlers
    )

    trainer = Trainer(Config.from_json(args.config))
    if args.command == "train":
        trainer.train()
    else:
        result = trainer.evaluate(n_episodes=args.episodes, gui=args.gui)
        print(
            f"episodes={len(result.episodes)} mean_reward={result.mean_reward:.2f} "
            f"std_reward={result.std_reward:.2f} success_rate={result.success_rate:.2f}"
        )


if __name__ == "__main__":
    main()
