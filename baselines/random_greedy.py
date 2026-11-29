
import os
import math
import random
from utils.equilibrium import calculate_nash_equilibrium


def random_strategy(episodes=500):
    env_name = 'first_stage_subgame'
    log_dir = "logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    log_dir = log_dir + '/' + env_name + '/' + 'random'
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    # get number of log files in log directory
    current_num_files = next(os.walk(log_dir))[2]
    run_num = len(current_num_files)

    # create new log file for each run
    log_f_name = log_dir + '/' + env_name + "_log_" + str(run_num) + ".csv"

    # logging file
    log_f_game = open(log_f_name, "w+")
    log_f_game.write('episode,'
                     'Task Publisher Strategy,Task Publisher Utility, Acc\n')
    cmp = [0.1] * 4
    com = [0.1] * 4
    for i in range(1, episodes + 1):
        tp_strategy = random.uniform(100, 1000)
        NE, _ = calculate_nash_equilibrium(4, 0.2, tp_strategy, cmp, com)
        utility = 1500 * (1 - math.exp(-sum(NE) / 500)) - tp_strategy
        acc = 1 - math.exp(-sum(NE) / 500)
        log_f_game.write(
            '{},{},{},{}\n'.format(i, tp_strategy, utility, acc))

    log_f_game.close()


def greedy_strategy(episodes=500):
    env_name = 'first_stage_subgame'
    log_dir = "logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
 
    log_dir = log_dir + '/' + env_name + '/' + 'greedy'
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    # get number of log files in log directory
    current_num_files = next(os.walk(log_dir))[2]
    run_num = len(current_num_files)

    # create new log file for each run
    log_f_name = log_dir + '/' + env_name + "_log_" + str(run_num) + ".csv"

    # logging file
    log_f_game = open(log_f_name, "w+")
    log_f_game.write('episode,'
                     'Task Publisher Strategy,Task Publisher Utility, Acc\n')
    cmp = [0.1] * 4
    com = [0.1] * 4
    best_score = -math.inf
    tp_center = 100
    step_size = 50
    for i in range(1, episodes + 1):
        tp_strategy = random.uniform(max(100, tp_center-step_size), min(1000, tp_center+step_size))
        NE, _ = calculate_nash_equilibrium(4, 0.2, tp_strategy, cmp, com)
        utility = 1500 * (1 - math.exp(-sum(NE) / 500)) - tp_strategy
        acc = 1 - math.exp(-sum(NE) / 500)
        if utility >= best_score:
            best_score = utility
            tp_center = tp_strategy
            step_size *= 0.5
        log_f_game.write(
            '{},{},{},{}\n'.format(i, tp_strategy, utility, acc))

    log_f_game.close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Publisher random/greedy baselines")
    parser.add_argument("--strategy", choices=("random", "greedy"), default="greedy")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("episodes must be positive")
    random.seed(args.seed)
    (random_strategy if args.strategy == "random" else greedy_strategy)(args.episodes)
