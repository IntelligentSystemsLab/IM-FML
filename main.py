"""Command-line entry point for IM-FML."""
import argparse
import importlib


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="IM-FML incentive-game simulations",
        epilog="Example: python main.py learners --episodes 4 --steps 16 "
               "--batch-size 8 --buffer-size 64 --learn-every 1",
    )
    commands = parser.add_subparsers(dest="command")

    learners = commands.add_parser("learners", help="Train or evaluate MADDPG learners")
    learners.add_argument("--episodes", type=positive_int, default=200000)
    learners.add_argument("--steps", type=positive_int, default=25)
    learners.add_argument("--batch-size", type=positive_int, default=512)
    learners.add_argument("--buffer-size", type=positive_int, default=1000000)
    learners.add_argument("--learn-every", type=positive_int, default=100)
    learners.add_argument("--seed", type=int, default=0)
    learners.add_argument("--output-dir", default="runs/maddpg")
    learners.add_argument("--evaluate", action="store_true")
    learners.add_argument("--log", action="store_true")

    publisher = commands.add_parser("publisher", help="Train or evaluate the DDPG publisher")
    publisher.add_argument("--episodes", type=positive_int, default=500)
    publisher.add_argument("--steps", type=positive_int, default=200)
    publisher.add_argument("--checkpoint", default="publisher")
    publisher.add_argument("--evaluate", action="store_true")

    baseline = commands.add_parser("baseline", help="Run a learner or publisher baseline")
    baseline.add_argument("algorithm", choices=("ddpg", "dqn", "ppo", "random", "greedy"))
    baseline.add_argument("--episodes", type=positive_int)
    baseline.add_argument("--steps", type=positive_int, default=25)
    baseline.add_argument("--log", action="store_true")

    commands.add_parser("equilibrium", help="Calculate the default analytical equilibrium")
    args = parser.parse_args(argv)

    # Load only the dependencies needed by the selected command.
    if args.command == "learners":
        from training.clients import main as train_clients
        if args.batch_size > args.buffer_size:
            learners.error("--batch-size must not exceed --buffer-size")
        train_clients(is_log=args.log, episodes=args.episodes, steps=args.steps,
                      batch_size=args.batch_size, buffer_size=args.buffer_size,
                      learn_every=args.learn_every, seed=args.seed,
                      output_dir=args.output_dir, evaluate=args.evaluate)
    elif args.command == "publisher":
        from training.publisher import train, eval as evaluate
        if args.evaluate:
            evaluate(checkpoint=args.checkpoint, steps=args.steps)
        else:
            train(episodes=args.episodes, steps=args.steps, checkpoint=args.checkpoint)
    elif args.command == "baseline":
        if args.algorithm in ("random", "greedy"):
            from baselines.random_greedy import random_strategy, greedy_strategy
            strategy = random_strategy if args.algorithm == "random" else greedy_strategy
            strategy(episodes=args.episodes or 500)
        else:
            module = importlib.import_module(f"baselines.{args.algorithm}")
            module.train_clients(is_log=args.log, episodes=args.episodes or 200000,
                                 steps=args.steps)
    elif args.command == "equilibrium":
        from utils.equilibrium import derive_solution
        derive_solution()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
