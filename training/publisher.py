import argparse

from environments.game import FirststageGame
from algorithms.ddpg import DDPG
import os

MAX_EPISODES = 500
MAX_EP_STEPS = 200
def build_agent():
    # Same four learners as the follower experiment.
    env = FirststageGame(4, cmp=[0.1] * 4, com=[0.10, 0.12, 0.14, 0.16])
    return env, DDPG(env.action_dim, env.state_dim, env.action_bound)


def train(episodes=MAX_EPISODES, steps=MAX_EP_STEPS, checkpoint="publisher"):
    env, rl = build_agent()
    # ############################# logging and checkpoint #############################
    env_name = 'game'
    log_dir = "game_logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    log_dir = log_dir + '/' + env_name + '/'
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    # get number of log files in log directory
    current_num_files = next(os.walk(log_dir))[2]
    run_num = len(current_num_files)

    # create new log file for each run
    log_f_name = log_dir + env_name + "_log_" + "convergence of tp_" + str(run_num) + ".csv"

    # logging file
    log_f_game = open(log_f_name, "w+")
    log_f_game.write('t,Task Publisher Strategy,Task Publisher Utility (scaled)\n')

    # checkpoint
    ########################################################################
    # start training
    for episode in range(episodes):
        s = env.reset()
        ep_r = 0.
        for _ in range(steps):
            # env.render()
            a = rl.choose_action(s)
            # print(a)

            s_, r, done = env.step(a)

            rl.store_transition(s, a, r/1000, s_)

            ep_r += r
            if rl.memory_full:
                # start to learn once has fulfilled the memory
                rl.learn()

            s = s_

        # print
        print('episode: %i | %s | ep_r: %.1f |strategy: %.3f' % (episode, '---', ep_r/steps, s[0]*100))

        # log in logging file
        log_f_game.write('{},{},{}\n'.format(episode, s[0]*100, ep_r/steps))
        log_f_game.flush()
    rl.save(checkpoint)
    log_f_game.close()
    rl.sess.close()


def eval(checkpoint="publisher", steps=100):
    env, rl = build_agent()
    rl.restore(checkpoint)

    for i in range(1):
        s = env.reset()
        ep_r = 0
        for _ in range(steps):
            # env.render()
            a = rl.choose_action(s)
            s, r, done = env.step(a)
            ep_r += r
            print(s, r)
            if done or _ == steps - 1:
                print('| %s | ep_r: %.1f | step: %i' % ('---' if not done else 'done', ep_r/steps, _+1)) 
                break


    rl.sess.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train or evaluate the publisher DDPG")
    parser.add_argument("--episodes", type=int, default=MAX_EPISODES)
    parser.add_argument("--steps", type=int, default=MAX_EP_STEPS)
    parser.add_argument("--checkpoint", default="publisher")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    if args.episodes < 1 or args.steps < 1:
        parser.error("episodes and steps must be positive")
    if args.evaluate:
        eval(checkpoint=args.checkpoint, steps=args.steps)
    else:
        train(episodes=args.episodes, steps=args.steps, checkpoint=args.checkpoint)
