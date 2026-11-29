import os
import numpy as np


def makelog(n_agents, scenario, log_dir="logs"):
    env_name = 'second_stage_subgame'
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    log_dir = log_dir + '/' + env_name + '/' + scenario
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    # get number of log files in log directory
    current_num_files = next(os.walk(log_dir))[2]
    run_num = len(current_num_files)

    # create new log file for each run
    log_f_name = log_dir + '/' + env_name + "_log_" + str(run_num) + ".csv"

    # logging file
    log_f_game = open(log_f_name, "w+")
    if n_agents == 3:
        log_f_game.write('episode,'
                         'Client1 Strategy,Client1 Utility,'
                         'Client2 Strategy,Client2 Utility,'
                         'Client3 Strategy,Client3 Utility\n')
    elif n_agents == 4:
        log_f_game.write('episode,'
                         'Client1 Strategy,Client1 Utility,'
                         'Client2 Strategy,Client2 Utility,'
                         'Client3 Strategy,Client3 Utility,'
                         'Client4 Strategy,Client4 Utility\n')
    elif n_agents == 5:
        log_f_game.write('episode,'
                         'Client1 Strategy,Client1 Utility,'
                         'Client2 Strategy,Client2 Utility,'
                         'Client3 Strategy,Client3 Utility,'
                         'Client4 Strategy,Client4 Utility,'
                         'Client5 Strategy,Client5 Utility\n')
    elif n_agents == 6:
        log_f_game.write('episode,'
                         'Client1 Strategy,Client1 Utility,'
                         'Client2 Strategy,Client2 Utility,'
                         'Client3 Strategy,Client3 Utility,'
                         'Client4 Strategy,Client4 Utility,'
                         'Client5 Strategy,Client5 Utility,'
                         'Client6 Strategy,Client6 Utility\n')
    elif n_agents == 2:
        log_f_game.write('episode,'
                         'Client1 Strategy,Client1 Utility,'
                         'Client2 Strategy,Client2 Utility\n')
    return log_f_game


def log(n_agents, log_f_game, episode, obs, ep_r):
    values = [episode]
    for i in range(n_agents):
        values.extend((np.round(obs[i][1] * 100, 0),
                       np.round(np.asarray(ep_r[i]).item(), 3)))
    log_f_game.write(",".join(str(value) for value in values) + "\n")
    log_f_game.flush()


def makelog_tp(scenario, log_dir="logs"):
    env_name = 'first_stage_subgame'
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    log_dir = log_dir + '/' + env_name + '/' + scenario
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
                     'Task Publisher Strategy,Task Publisher Utility\n')
    return log_f_game


def log_tp(log_f_game, episode, obs, ep_r):
    log_f_game.write(
        '{},{},{}\n'.format(episode, obs[0] * 100, ep_r))
