import argparse
import os
import random
import torch
from datetime import datetime

import numpy as np
from algorithms.maddpg.maddpg import MADDPG
from algorithms.maddpg.buffer import MultiAgentReplayBuffer
from environments.game import SecondstageGame
from utils.equilibrium import calculate_SE
from utils.logging import makelog, log


def obs_list_to_state_vector(observation):
    state = np.array([])
    for obs in observation:
        state = np.concatenate([state, obs])
    return state


def main(is_log=False, episodes=200000, steps=25, batch_size=512,
         buffer_size=1000000, learn_every=100, seed=0,
         output_dir="runs/maddpg", evaluate=False):
    if min(episodes, steps, batch_size, buffer_size, learn_every) < 1 or batch_size > buffer_size:
        raise ValueError("Training counts must be positive and batch_size <= buffer_size")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    start_time = datetime.now().replace(microsecond=0)

    # ##################设置实验参数#####################
    scenario = 'agents_4'
    n_agents = 4
    cmp = [0.1] * n_agents
    com = [0.10, 0.12, 0.14, 0.16]
    # com = [0.1] * n_agents
    u = 0.2
    ###################################################

    env = SecondstageGame(n_agents, cmp=cmp, com=com, u=u)
    tao, _, _ = calculate_SE(n_agents, u, cmp, com)     # 计算task publisher SE策略
    print(f'**********************  Task Publisher SE Strategy: {tao}  ***************************\n')

    actor_dims = []
    for i in range(n_agents):
        actor_dims.append(env.observation_space)
    critic_dims = sum(actor_dims) 

    # action space is a list of arrays, assume each agent has same action space
    n_actions = 1
    maddpg_agents = MADDPG(actor_dims, critic_dims, n_agents, n_actions,
                           fc1=64, fc2=64,
                           alpha=1e-4, beta=1e-3, scenario=scenario,
                           chkpt_dir=os.path.join(output_dir, 'checkpoints'))

    memory = None if evaluate else MultiAgentReplayBuffer(buffer_size, critic_dims, actor_dims, n_actions, n_agents, batch_size=batch_size)

    # 实验参数
    PRINT_INTERVAL = 500
    N_GAMES = episodes
    MAX_STEPS = steps
    total_steps = 0
    score_history = []
    updates = 0
    best_score = -np.inf

    #  logging
    if is_log:
        log_f_game = makelog(n_agents, scenario, log_dir=os.path.join(output_dir, "logs"))

    # evaluate
    if evaluate:
        maddpg_agents.load_checkpoint()

    # mainloop
    for i in range(1, N_GAMES+1):
        obs = env.reset(tao=tao)
        score = 0
        # episode_step = 0
        ep_r = []
        # while not any(done):
        for j in range(MAX_STEPS):
            actions = maddpg_agents.choose_action(obs, evaluate=evaluate)
            obs_, reward, done = env.step(obs, actions)

            state = obs_list_to_state_vector(obs)
            state_ = obs_list_to_state_vector(obs_)

            if not evaluate:
                memory.store_transition(obs, state, actions, reward, obs_, state_, done)
                if total_steps % learn_every == 0:
                    losses = maddpg_agents.learn(memory)
                    if losses is not None:
                        updates += 1

            obs = obs_

            score += sum(reward)
            total_steps += 1
            # episode_step += 1

        for idx in range(n_agents):
            ep_r.append(reward[idx]*100)

        # print and log
        score_history.append(score)
        avg_score = np.mean(score_history[-100:])
        if not evaluate:
            if avg_score > best_score:
                maddpg_agents.save_checkpoint()
                best_score = avg_score

        # log
        if is_log:
            log(n_agents, log_f_game, i, obs, ep_r)

        # print
        if i % PRINT_INTERVAL == 0 or i == N_GAMES:
            print('========================================================')
            print('episode', i, 'average score:', avg_score)
            print()
            tplt = "{0:^10}\t{1:^10}\t{2:^10}"
            print(tplt.format("client i", "strategy", "utility"))
            for idx in range(n_agents):
                print(tplt.format(idx+1, np.round(obs[idx][1]*100, 0), np.round(ep_r[idx], 3)))
            print('========================================================\n')

    if not evaluate:
        maddpg_agents.save_checkpoint()
    if is_log:
        log_f_game.close()
    print(f"Optimizer updates per agent: {updates}")

    # print total training time
    print("============================================================================================")
    end_time = datetime.now().replace(microsecond=0)
    print("Started training at (GMT) : ", start_time)
    print("Finished training at (GMT) : ", end_time)
    print("Total training time  : ", end_time - start_time)
    print("============================================================================================")
    return updates


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train or evaluate MADDPG learners")
    parser.add_argument("--episodes", type=int, default=200000)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--buffer-size", type=int, default=1000000)
    parser.add_argument("--learn-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", default="runs/maddpg")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--log", action="store_true")
    args = parser.parse_args()
    main(is_log=args.log, episodes=args.episodes, steps=args.steps,
         batch_size=args.batch_size, buffer_size=args.buffer_size,
         learn_every=args.learn_every, seed=args.seed,
         output_dir=args.output_dir, evaluate=args.evaluate)
