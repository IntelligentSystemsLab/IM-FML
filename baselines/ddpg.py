import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import numpy as np
from utils.logging import makelog, log
from environments.game import SecondstageGame
from utils.equilibrium import calculate_SE


class Agent(object):
    def __init__(self, a_dim, s_dim, a_lr, c_lr, a_bound, gamma=0.99, tau=0.01, memory_capacity=100000, batch_size=512):
        self.memory_capacity = memory_capacity
        self.batch_size = batch_size
        self.memory = np.zeros((self.memory_capacity, s_dim * 2 + a_dim + 1), dtype=np.float32)
        self.pointer = 0
        self.memory_full = False
        self.sess = tf.Session()
        self.a_replace_counter, self.c_replace_counter = 0, 0

        self.a_dim, self.s_dim, self.a_bound = a_dim, s_dim, a_bound[1]
        self.S = tf.placeholder(tf.float32, [None, s_dim], 's')
        self.S_ = tf.placeholder(tf.float32, [None, s_dim], 's_')
        self.R = tf.placeholder(tf.float32, [None, 1], 'r')

        with tf.variable_scope('Actor'):
            self.a = self._build_a(self.S, scope='eval', trainable=True)
            a_ = self._build_a(self.S_, scope='target', trainable=False)
        with tf.variable_scope('Critic'):
            # assign self.a = a in memory when calculating q for td_error,
            # otherwise the self.a is from Actor when updating Actor
            q = self._build_c(self.S, self.a, scope='eval', trainable=True)
            q_ = self._build_c(self.S_, a_, scope='target', trainable=False)

        # networks parameters
        self.ae_params = tf.get_collection(tf.GraphKeys.GLOBAL_VARIABLES, scope='Actor/eval')
        self.at_params = tf.get_collection(tf.GraphKeys.GLOBAL_VARIABLES, scope='Actor/target') 
        self.ce_params = tf.get_collection(tf.GraphKeys.GLOBAL_VARIABLES, scope='Critic/eval')
        self.ct_params = tf.get_collection(tf.GraphKeys.GLOBAL_VARIABLES, scope='Critic/target')

        # target net replacement
        self.soft_replace = [[tf.assign(ta, (1 - tau) * ta + tau * ea), tf.assign(tc, (1 - tau) * tc + tau * ec)]
                             for ta, ea, tc, ec in zip(self.at_params, self.ae_params, self.ct_params, self.ce_params)]

        q_target = self.R + gamma * q_
        # in the feed_dic for the td_error, the self.a should change to actions in memory
        td_error = tf.losses.mean_squared_error(labels=q_target, predictions=q)
        self.ctrain = tf.train.AdamOptimizer(c_lr).minimize(td_error, var_list=self.ce_params)

        a_loss = - tf.reduce_mean(q)    # maximize the q
        self.atrain = tf.train.AdamOptimizer(a_lr).minimize(a_loss, var_list=self.ae_params)

        self.sess.run(tf.global_variables_initializer())

    def choose_action(self, s):
        return self.sess.run(self.a, {self.S: s[None, :]})[0]

    def learn(self):
        # soft target replacement
        self.sess.run(self.soft_replace)

        indices = np.random.choice(self.memory_capacity, size=self.batch_size)
        bt = self.memory[indices, :]
        bs = bt[:, :self.s_dim]
        ba = bt[:, self.s_dim: self.s_dim + self.a_dim]
        br = bt[:, -self.s_dim - 1: -self.s_dim]
        bs_ = bt[:, -self.s_dim:]

        self.sess.run(self.atrain, {self.S: bs})
        self.sess.run(self.ctrain, {self.S: bs, self.a: ba, self.R: br, self.S_: bs_})

    def store_transition(self, s, a, r, s_):
        transition = np.hstack((s, a, r, s_))
        index = self.pointer % self.memory_capacity  # replace the old memory with new memory
        self.memory[index, :] = transition
        self.pointer += 1
        if self.pointer > self.memory_capacity:      # indicator for learning
            self.memory_full = True

    def _build_a(self, s, scope, trainable):
        with tf.variable_scope(scope):
            l1 = tf.layers.dense(s, 64, activation=tf.nn.relu, name='l1', trainable=trainable)
            l2 = tf.layers.dense(l1, 64, activation=tf.nn.relu, name='l2', trainable=trainable)
            a = tf.layers.dense(l2, self.a_dim, activation=tf.nn.tanh, name='a', trainable=trainable)
            return tf.multiply(a, self.a_bound, name='scaled_a')

    def _build_c(self, s, a, scope, trainable):
        with tf.variable_scope(scope):
            n_l1 = 100
            w1_s = tf.get_variable('w1_s', [self.s_dim, n_l1], trainable=trainable)
            w1_a = tf.get_variable('w1_a', [self.a_dim, n_l1], trainable=trainable)
            b1 = tf.get_variable('b1', [1, n_l1], trainable=trainable)
            net = tf.nn.relu(tf.matmul(s, w1_s) + tf.matmul(a, w1_a) + b1)
            return tf.layers.dense(net, 1, trainable=trainable)  # Q(s,a)

    def save(self, checkpoint):
        saver = tf.train.Saver()
        import os
        os.makedirs("game_preTrained", exist_ok=True)
        saver.save(self.sess, "game_preTrained/" + checkpoint, write_meta_graph=False)

    def restore(self, checkpoint):
        saver = tf.train.Saver()
        saver.restore(self.sess, 'game_preTrained/' + checkpoint)


class DDPG(object):
    def __init__(self, s_dim, a_dim, n_agents, a_lr, c_lr):
        self.agents = []
        self.n_agents = n_agents
        for agent_idx in range(self.n_agents):
            self.agents.append(Agent(s_dim=s_dim, a_dim=a_dim,
                                     a_lr=a_lr, c_lr=c_lr, a_bound=[-1, 1]))
            tf.reset_default_graph()

    def choose_action(self, raw_obs):
        actions = []
        for agent_idx, agent in enumerate(self.agents):
            action = agent.choose_action(raw_obs[agent_idx])
            actions.append(action)
        return actions

    def learn(self):
        for agent in self.agents:
            agent.learn()

    def store_transition(self, obs, actions, rewards, obs_):
        # print(rewards)
        for agent_idx, agent in enumerate(self.agents):
            agent.store_transition(obs[agent_idx], actions[agent_idx], rewards[agent_idx], obs_[agent_idx])


def train_clients(is_log=False, episodes=200000, steps=25):
    # ##################设置实验参数#####################
    # set params
    scenario = 'ddpg'
    n_agents = 4
    cmp = [0.1] * n_agents
    com = [0.10, 0.12, 0.14, 0.16]
    # com = [0.1] * n_agents
    u = 0.2
    ###################################################
    #  set env
    env = SecondstageGame(n_agents, cmp=cmp, com=com, u=u)
    tao, _, _ = calculate_SE(n_agents, u, cmp, com)  # 计算task publisher SE策略
    print(f'**********************  Task Publisher SE Strategy: {tao}  ***************************\n')

    ddpg_agents = DDPG(s_dim=2, a_dim=1, n_agents=n_agents, a_lr=1e-4, c_lr=1e-3)

    # 实验参数
    episode = episodes
    step = steps
    PRINT_INTERVAL = 500

    #  logging
    if is_log:
        log_f_game = makelog(n_agents, scenario)

    # ________________main loop__________________
    for i in range(1, episode + 1):
        obs = env.reset(tao)
        ep_r = []
        for j in range(1, step + 1):
            actions = ddpg_agents.choose_action(obs)

            obs_, reward, done = env.step(obs, actions)

            ddpg_agents.store_transition(obs, actions, reward, obs_)

            if ddpg_agents.agents[0].memory_full:
                ddpg_agents.learn()

            obs = obs_

            # total_step += 1

        for idx in range(n_agents):
            ep_r.append(reward[idx] * 100)

        # log
        if is_log:
            log(n_agents, log_f_game, i, obs, ep_r)

        # print
        if i % PRINT_INTERVAL == 0:
            print('========================================================')
            print('episode', i)
            print()
            tplt = "{0:^10}\t{1:^10}\t{2:^10}"
            print(tplt.format("client i", "strategy", "utility"))
            for idx in range(n_agents):
                print(tplt.format(idx + 1, np.round(obs[idx][1] * 100, 0), np.round(ep_r[idx], 3)))
            print('========================================================\n')


    if is_log:
        log_f_game.close()
    for agent in ddpg_agents.agents:
        agent.sess.close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train learner baseline")
    parser.add_argument("--episodes", type=int, default=200000)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--log", action="store_true")
    args = parser.parse_args()
    if args.episodes < 1 or args.steps < 1:
        parser.error("episodes and steps must be positive")
    train_clients(is_log=args.log, episodes=args.episodes, steps=args.steps)
