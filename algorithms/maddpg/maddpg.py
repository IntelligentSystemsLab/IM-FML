import os


import torch as T
import torch.nn.functional as F
from .agent import Agent


class MADDPG:
    def __init__(self, actor_dims, critic_dims, n_agents, n_actions,
                 scenario='simple', alpha=0.01, beta=0.01, fc1=64,
                 fc2=64, gamma=0.99, tau=0.01, chkpt_dir='tmp/maddpg/'):
        self.agents = []
        self.n_agents = n_agents
        self.n_actions = n_actions
        chkpt_dir = os.path.join(chkpt_dir, scenario)
        for agent_idx in range(self.n_agents):
            self.agents.append(Agent(actor_dims[agent_idx], critic_dims,
                                     n_actions, n_agents, agent_idx, alpha=alpha, beta=beta, 
                                     chkpt_dir=chkpt_dir))

    def save_checkpoint(self):
        # print('... saving checkpoint ...')
        for agent in self.agents:
            agent.save_models()

    def load_checkpoint(self):
        # print('... loading checkpoint ...')
        for agent in self.agents:
            agent.load_models()

    def choose_action(self, raw_obs, evaluate=False):
        actions = []
        for agent_idx, agent in enumerate(self.agents):
            action = agent.choose_action(raw_obs[agent_idx], evaluate=evaluate)
            actions.append(action)
        return actions

    def learn(self, memory):
        if not memory.ready():
            return None

        actor_states, states, actions, rewards, actor_new_states, states_, dones = memory.sample_buffer()
        device = self.agents[0].actor.device
        states = T.as_tensor(states, dtype=T.float, device=device)
        states_ = T.as_tensor(states_, dtype=T.float, device=device)
        rewards = T.as_tensor(rewards, dtype=T.float, device=device)
        dones = T.as_tensor(dones, dtype=T.bool, device=device)
        local_states = [T.as_tensor(s, dtype=T.float, device=device) for s in actor_states]
        next_states = [T.as_tensor(s, dtype=T.float, device=device) for s in actor_new_states]
        old_actions = T.cat([T.as_tensor(a, dtype=T.float, device=device) for a in actions], dim=1)

        # Targets and other agents' actions must not share an actor's backward graph.
        with T.no_grad():
            next_actions = T.cat([agent.target_actor(s) for agent, s in zip(self.agents, next_states)], dim=1)
            policy_actions = [agent.actor(s) for agent, s in zip(self.agents, local_states)]
            targets = [
                rewards[:, i] + agent.gamma * agent.target_critic(states_, next_actions).flatten()
                * (~dones[:, i]).float()
                for i, agent in enumerate(self.agents)
            ]

        losses = []
        for i, agent in enumerate(self.agents):
            critic_loss = F.mse_loss(agent.critic(states, old_actions).flatten(), targets[i])
            agent.critic.optimizer.zero_grad()
            critic_loss.backward()
            agent.critic.optimizer.step()
            agent.critic.optimizer.zero_grad(set_to_none=True)

            # Build a fresh graph for this actor only; retain dQ/da but not critic gradients.
            for parameter in agent.critic.parameters():
                parameter.requires_grad_(False)
            joint_actions = list(policy_actions)
            joint_actions[i] = agent.actor(local_states[i])
            actor_loss = -agent.critic(states, T.cat(joint_actions, dim=1)).mean()
            agent.actor.optimizer.zero_grad()
            actor_loss.backward()
            agent.actor.optimizer.step()
            for parameter in agent.critic.parameters():
                parameter.requires_grad_(True)
            losses.append((actor_loss.item(), critic_loss.item()))

        for agent in self.agents:
            agent.update_network_parameters()
        return losses
