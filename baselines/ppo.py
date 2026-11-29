import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import numpy as np
from environments.game import SecondstageGame, FirststageGame
from utils.equilibrium import calculate_SE
from utils.logging import makelog, log


class Buffer(object):

    def __init__(self):
        self.states = []
        self.actions = []
        self.rewards = []

    def buffer(self, v_s_, gamma=0.9):
        discounted_r = []
        for r in self.rewards[::-1]:
            v_s_ = r + gamma * v_s_
            discounted_r.append(v_s_)
        discounted_r.reverse()

        bs, ba, br = np.vstack(self.states), np.vstack(self.actions), np.vstack(discounted_r)

        return bs, ba, br

    def clear(self):
        self.states = []
        self.actions = []
        self.rewards = []


class Agent(object):

    def __init__(self, s_dim=3, a_dim=1, a_lr=1e-4, c_lr=2e-4, epsilon=0.2):
        self.sess = tf.Session() 
        self.tfs = tf.placeholder(tf.float32, [None, s_dim], 'state')
        self.s_dim = s_dim
        self.a_dim = a_dim
        self.buffer = Buffer()
        self.method = [
            dict(name='kl_pen', kl_target=0.01, lam=0.5),  # KL penalty
            dict(name='clip', epsilon=0.2),  # Clipped surrogate objective, find this is better
        ][1]  # choose the self.method for optimization

        # critic
        with tf.variable_scope('critic'):
            l1 = tf.layers.dense(self.tfs, 64, tf.nn.relu)
            l2 = tf.layers.dense(l1, 64, tf.nn.relu)
            self.v = tf.layers.dense(l2, 1)
            self.tfdc_r = tf.placeholder(tf.float32, [None, 1], 'discounted_r')
            self.advantage = self.tfdc_r - self.v
            self.closs = tf.reduce_mean(tf.square(self.advantage))
            self.ctrain_op = tf.train.AdamOptimizer(c_lr).minimize(self.closs)

        # actor
        pi, pi_params = self._build_anet('pi', trainable=True)
        oldpi, oldpi_params = self._build_anet('oldpi', trainable=False)
        with tf.variable_scope('sample_action'):
            self.sample_op = tf.squeeze(pi.sample(1), axis=0)  # choosing action
        with tf.variable_scope('update_oldpi'):
            self.update_oldpi_op = [oldp.assign(p) for p, oldp in zip(pi_params, oldpi_params)]

        self.tfa = tf.placeholder(tf.float32, [None, self.a_dim], 'action')
        self.tfadv = tf.placeholder(tf.float32, [None, 1], 'advantage')
        with tf.variable_scope('loss'):
            with tf.variable_scope('surrogate'):
                # ratio = tf.exp(pi.log_prob(self.tfa) - oldpi.log_prob(self.tfa))
                ratio = pi.prob(self.tfa) / (oldpi.prob(self.tfa) + 1e-5)
                surr = ratio * self.tfadv
            if self.method['name'] == 'kl_pen':
                self.tflam = tf.placeholder(tf.float32, None, 'lambda')
                kl = tf.distributions.kl_divergence(oldpi, pi)
                self.kl_mean = tf.reduce_mean(kl)
                self.aloss = -(tf.reduce_mean(surr - self.tflam * kl))
            else:  # clipping self.method, find this is better
                self.aloss = -tf.reduce_mean(tf.minimum(
                    surr,
                    tf.clip_by_value(ratio, 1. - self.method['epsilon'], 1. + self.method['epsilon']) * self.tfadv))

        with tf.variable_scope('atrain'):
            self.atrain_op = tf.train.AdamOptimizer(a_lr).minimize(self.aloss)

        # tf.summary.FileWriter("log/", self.sess.graph)

        self.sess.run(tf.global_variables_initializer())

    def update(self, s_, update_steps=10):
        v_s_ = self.get_v(s_)
        bs, ba, br = self.buffer.buffer(v_s_)
        self.sess.run(self.update_oldpi_op)
        # print(bs, br)
        adv = self.sess.run(self.advantage, {self.tfs: bs, self.tfdc_r: br})
        # adv = (adv - adv.mean())/(adv.std()+1e-6)     # sometimes helpful

        # update actor
        if self.method['name'] == 'kl_pen':
            for _ in range(update_steps):
                _, kl = self.sess.run(
                    [self.atrain_op, self.kl_mean],
                    {self.tfs: bs, self.tfa: ba, self.tfadv: adv, self.tflam: self.method['lam']})
                if kl > 4 * self.method['kl_target']:  # this in in google's paper
                    break
            if kl < self.method['kl_target'] / 1.5:  # adaptive lambda, this is in OpenAI's paper
                self.method['lam'] /= 2
            elif kl > self.method['kl_target'] * 1.5:
                self.method['lam'] *= 2
            self.method['lam'] = np.clip(self.method['lam'], 1e-4,
                                         10)  # sometimes explode, this clipping is my solution
        else:  # clipping self.method, find this is better (OpenAI's paper)
            [self.sess.run(self.atrain_op, {self.tfs: bs, self.tfa: ba, self.tfadv: adv}) for _ in range(update_steps)]

        # update critic
        [self.sess.run(self.ctrain_op, {self.tfs: bs, self.tfdc_r: br}) for _ in range(update_steps)]
        self.buffer.clear()

    def _build_anet(self, name, trainable):
        with tf.variable_scope(name):
            l1 = tf.layers.dense(self.tfs, 64, tf.nn.relu, trainable=trainable)
            l2 = tf.layers.dense(l1, 64, tf.nn.relu, trainable=trainable)
            mu = tf.layers.dense(l2, self.a_dim, tf.nn.tanh, trainable=trainable)
            sigma = tf.layers.dense(l2, self.a_dim, tf.nn.softplus, trainable=trainable)
            norm_dist = tf.distributions.Normal(loc=mu, scale=sigma)
        params = tf.get_collection(tf.GraphKeys.GLOBAL_VARIABLES, scope=name)
        return norm_dist, params

    def choose_action(self, s):
        s = s[np.newaxis, :]
        a = self.sess.run(self.sample_op, {self.tfs: s})[0]
        a = np.clip(a, -1, 1)

        self.buffer.states.append(s)
        self.buffer.actions.append(a)
        return a

    def get_v(self, s):
        if s.ndim < 2:
            s = s[np.newaxis, :]
        return self.sess.run(self.v, {self.tfs: s})[0, 0]

    def buffer_clear(self):
        self.buffer.clear()


class PPO(object):
    def __init__(self, s_dim, a_dim, n_agents, a_lr, c_lr, epsilon):
        self.agents = []
        self.n_agents = n_agents
        for agent_idx in range(self.n_agents):
            self.agents.append(Agent(s_dim=s_dim, a_dim=a_dim,
                                     a_lr=a_lr, c_lr=c_lr,
                                     epsilon=epsilon))
            tf.reset_default_graph()

    def choose_action(self, raw_obs):
        actions = []
        for agent_idx, agent in enumerate(self.agents):
            action = agent.choose_action(raw_obs[agent_idx])
            actions.append(action)
        return actions

    def learn(self, obs_):
        for idx, agent in enumerate(self.agents):
            agent.update(obs_[idx])

    def buffer_clear(self):
        for agent in self.agents:
            agent.buffer_clear()


def test(batch=32, EP_MAX=1000, EP_LEN=200):
    import gym  # Optional: only used by this unrelated legacy demo.
    env = gym.make('Pendulum-v0').unwrapped
    ppo = Agent()
    all_ep_r = []

    for ep in range(EP_MAX):
        s = env.reset()
        # buffer_s, buffer_a, buffer_r = [], [], []
        ppo.buffer.clear()
        ep_r = 0
        for t in range(EP_LEN):  # in one episode
            env.render()
            a = ppo.choose_action(s)
            s_, r, done, _ = env.step(a)
            # normalize reward, find to be useful
            ppo.buffer.rewards.append((r + 8) / 8)
            s = s_
            ep_r += r

            # update ppo
            if (t + 1) % batch == 0 or t == EP_LEN - 1:
                ppo.update(s_)

        if ep == 0:
            all_ep_r.append(ep_r)
        else:
            all_ep_r.append(all_ep_r[-1] * 0.9 + ep_r * 0.1)
        print(
            'Ep: %i' % ep,
            "|Ep_r: %i" % ep_r,
        )


def train_clients(is_log=False, episodes=200000, steps=25):
    # ##################设置实验参数#####################
    # set params
    scenario = 'ppo'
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

    ppo_agents = PPO(s_dim=2, a_dim=1, n_agents=n_agents, a_lr=1e-4, c_lr=1e-3, epsilon=0.2)

    # 实验参数
    episode = episodes
    step = steps
    batch = 32
    total_step = 0
    PRINT_INTERVAL = 500

    #  logging
    if is_log:
        log_f_game = makelog(n_agents, scenario)

    # ________________main loop__________________
    for i in range(1, episode + 1):
        obs = env.reset(tao)
        ppo_agents.buffer_clear()
        ep_r = []
        for j in range(1, step + 1):
            actions = ppo_agents.choose_action(obs)

            obs_, reward, done = env.step(obs, actions)

            for m in range(n_agents):
                ppo_agents.agents[m].buffer.rewards.append(reward[m])

            # # update nodes agent
            # if total_step % batch == 0:
            #     ppo_agents.learn(obs_)

            obs = obs_

            total_step += 1

        # update nodes agent
        ppo_agents.learn(obs_)  # Consume the rollout before clearing it next episode.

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
    for agent in ppo_agents.agents:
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
    # test()
    train_clients(is_log=args.log, episodes=args.episodes, steps=args.steps)
