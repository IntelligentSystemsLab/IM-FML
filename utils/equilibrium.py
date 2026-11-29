"""
calculate Nash equilibrium of second-stage subgame and Stackelberg Equilibrium(SE) of first-stage subgame
"""
import math
import random


def calculate_nash_equilibrium(M, u, tao, cmp, com):
    if M < 2 or len(cmp) != M or len(com) != M:
        raise ValueError("M must be >= 2 and match both cost arrays")
    costs = [a + b for a, b in zip(cmp, com)]
    if not all(math.isfinite(c) and c > 0 for c in costs):
        raise ValueError("Combined costs must be finite and positive")
    if not math.isfinite(tao) or tao <= 0 or not 0 <= u < 1:
        raise ValueError("Payment must be positive and fee rate in [0, 1)")
    if any((M - 1) * c >= sum(costs) for c in costs):
        raise ValueError("Closed-form solver requires all learners to contribute positively")
    nash_equilibrium = []
    reward = []
    for i in range(len(cmp)):
        strategy = (M-1)*(1-u)*tao/(sum(cmp)+sum(com))*(1-(M-1)*(cmp[i]+com[i])/(sum(cmp)+sum(com)))
        nash_equilibrium.append(strategy)
    for i in range(len(nash_equilibrium)):
        reward.append(nash_equilibrium[i]/sum(nash_equilibrium)*tao*(1-u) - (cmp[i]+com[i])*nash_equilibrium[i])
    return nash_equilibrium, reward


def calculate_SE(M, u, cmp, com, w=1500, fi=500):
    SE_utility = -math.inf
    SE_strategy = 0
    acc = 0
    for tao in range(100, 1001):
        equilibrium_strategy, _ = calculate_nash_equilibrium(M, u, tao, cmp, com)
        total_data = sum(equilibrium_strategy)
        utility = w * (1 - math.exp(-total_data / fi)) - tao
        if utility > SE_utility:
            SE_utility = utility
            SE_strategy = tao
            acc = 1 - math.exp(-total_data / fi)

    return SE_strategy, SE_utility, acc
    

def derive_solution(n_agents=4, u=0.2, cmp=0.1, w=1500):
    # 设置参数
    n_agents = n_agents
    cmp = [cmp] * n_agents
    # com = [0.1, 0.12, 0.14, 0.16]
    com = [0.1] * n_agents
    u = u

    SE_strategy, SE_utility, acc = calculate_SE(n_agents, u, cmp, com, w)
    nash_equilibrium, reward = calculate_nash_equilibrium(n_agents, u, SE_strategy, cmp, com)

    # print
    print('========================================================')
    print(f'SE strategy:{SE_strategy}\tSE utility:{SE_utility}\tSE Acc:{acc}')
    print('--------------------------------------------------------')
    tplt = "{0:^10}\t{1:^10}\t{2:^10}"
    print(tplt.format("client i", "Strategy", "Utility"))
    for idx in range(n_agents):
        print(tplt.format(str(idx + 1), round(nash_equilibrium[idx], 0), round(reward[idx], 3)))
    print('========================================================\n')


if __name__ == "__main__":
    derive_solution()
