import time
import math
import numpy as np
from utils.equilibrium import calculate_nash_equilibrium


class SecondstageGame(object):
    def __init__(self, n_agents, cmp, com, u=0.2, dqn=False):
        self.n_agents = n_agents
        self.observation_space = 2
        self.max_datasize = 100.
        self.min_datasize = 0.
        self.cmp = cmp
        self.com = com
        self.tao = 0
        self.u = u

        # for DQN
        self.dqn = dqn
        self.n_actions = [np.array([-1]), np.array([-0.1]), np.array([0]), np.array([0.1]), np.array([1])]

    def step(self, obs, actions, dqn=False):
        # observation
        obs_ = []
        strategy_list = []
        if self.dqn == True:
            for i in range(self.n_agents):
                strategy = (obs[i][1] + self.n_actions[actions[i]].item())
                # 判断策略是否超出限定值
                if strategy > self.max_datasize:
                    strategy = self.max_datasize
                elif strategy < self.min_datasize:
                    strategy = self.min_datasize
                obs_.append(np.array([obs[i][0], strategy], dtype=float))
                strategy_list.append(strategy)
        else:
            for i in range(self.n_agents):
                strategy = (obs[i][1] + np.asarray(actions[i]).item())
                # 判断策略是否超出限定值
                if strategy > self.max_datasize:
                    strategy = self.max_datasize
                elif strategy < self.min_datasize:
                    strategy = self.min_datasize
                obs_.append(np.array([obs[i][0], strategy], dtype=float))
                strategy_list.append(strategy) 

        # reward
        reward = []
        for i in range(self.n_agents):
            # reward，参照效用设置
            r = strategy_list[i] / (sum(strategy_list) + 1e-7) * self.tao * (1 - self.u) \
                - self.com[i] * strategy_list[i] * 100 - self.cmp[i] * strategy_list[i] * 100
            r /= 100
            reward.append(r)

        # done
        done = [False] * self.n_agents
        # print(reward)
        return obs_, reward, done

    def reset(self, tao):
        self.tao = tao
        obs = []
        for i in range(self.n_agents):
            # 观测当前task publisher奖励，以及当前的策略
            obs.append(np.array([self.tao/100, 0/100], dtype=float))  # 放缩操作, find it useful
        return obs


class FirststageGame(object):
    action_bound = [-1, 1]
    state_dim = 2
    action_dim = 1

    def __init__(self, n_agents, cmp, com, u=0.2):
        self.strategy = np.array([0.0])
        self.n_agents = n_agents
        self.cmp = cmp
        self.com = com
        self.u = u

    def step(self, action, w=1500, fi=500):
        done = False
        action = np.clip(action, *self.action_bound)
        self.strategy += action

        if self.strategy[0] <= 1:
            self.strategy[0] = 1.0
        elif self.strategy[0] >= 10:
            self.strategy[0] = 10.0

        total_data, _ = calculate_nash_equilibrium(self.n_agents, self.u, self.strategy[0]*100, self.cmp, self.com)
        total_data = sum(total_data)

        # reward
        r = float(w * (1 - math.exp(-total_data / fi)) - self.strategy[0] * 100) / 1000

        # state
        s = np.concatenate((self.strategy, [total_data / 1000]))
        return s, r, done

    def reset(self):
        self.strategy = np.random.uniform(1, 10, size=1)
        total_data = 0

        # state
        s = np.concatenate((self.strategy, [total_data / 1000]))

        return s


if __name__ == "__main__":
    env = SecondstageGame(n_agents=3, cmp=[0.1, 0.1, 0.1], com=[0.1, 0.2, 0.3], u=0, dqn=False)
    obs = env.reset(450)
    print(obs)
    actions = [np.array([0.3]), np.array([-0.5]), np.array([0.5])]
    # actions = [1, 2, 3]
    obs_, reward, done = env.step(obs, actions)
    print(obs_)
    print(reward)
    print(done)
