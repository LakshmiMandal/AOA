import gym
import os
# os.environ['PYTHONHASHSEED']=str(1)
import random
import numpy as np
if not hasattr(np, 'bool8'):
    np.bool8 = np.bool_
import sys
import numpy as np
import time

from numpy.random import choice
from numpy.random import randint
from scipy.special import softmax
from collections import deque
from scipy.stats import bernoulli
import matplotlib.pyplot as plt



# --- Environment ---
env = gym.make('Acrobot-v1')
n_actions = env.action_space.n
n_states = env.observation_space.shape[0]

state_size,action_size =n_states, n_actions

# --- Linear features for each state-action pair ---
def phi(state, action):
    feat = np.zeros((n_actions, n_states))
    feat[action] = state
    return feat.flatten()  # shape: (n_actions * n_states,)

# --- Initialize parameters ---
theta = np.zeros(n_actions * n_states)  # Policy weights
# w = np.zeros(n_states)                  # Value function weights
# r_bar = 0.0                             # Estimate of average reward

# --- Policy: softmax over linear preferences ---
def get_policy(state,th):
    prefs = np.array([th @ phi(state, a) for a in range(n_actions)])
    max_pref = np.max(prefs)
    exp_prefs = np.exp(prefs - max_pref)
    probs = exp_prefs / np.sum(exp_prefs)
    return probs

def choose_action(state,th):
    probs = get_policy(state,th)
    return np.random.choice(n_actions, p=probs)


if __name__ == "__main__":
    if not os.path.exists("./reward_log"):
        os.makedirs("./reward_log")
    no_seeds=10
    for rnd_s in range(no_seeds):
        print("check file no:",rnd_s)
        # start_time=time.time()
        # np.random.seed(701)
        # rand=random.randint(1,1000)
        # random.seed(rand)

        total_runs = 10000

        # an=0.6
        # bn=1

        average_reward = 0
        # make A2C agent
        # agent = A2CAgent(state_size, action_size,rnd_s)

        returns=deque(maxlen=1000)
        delta=0.6
        m=0
        a_sum=0
        rewards=0
        rewards1=0
        rewards2=0
        # total_cost=0

        b_prev=1
        count=0
        rv=bernoulli.rvs(p=0.5, size=(action_size * state_size))
        Delta=np.array(rv)
        Delta[Delta==0]=-1

        ep_val=[]
        avg_reward=[]
        # avg_cost=[]
        f=open('./reward_log/SPSA_re_seq_logFile_avgReward'+str(rnd_s),"w+")
        # state = env.reset()
        for ep in range(total_runs):
            state = env.reset()
            done = False
            ep_reward = 0
            t=0
            ep_val.append(ep)
            while not done:
                # print("Initial state is:", state.shape, state)

                if(t<50000):
                    a=1/(t+1)
                    b=1/((t+1)** 0.66)
                else:
                    a=10/(t+1)
                    b=10/((t+1)** 0.66)
   
                action = choose_action(state,theta)
                next_state, reward, done, _ = env.step(action)
                # returns.append(reward)
                rewards+=reward
                rewards2= rewards2+reward
                ep_reward+=reward

                theta1=np.copy(theta)
                theta1=theta1+ (delta*Delta)
                action1 = choose_action(state,theta1)
                if not done:
                    next_state1, reward1, done1, _ = env.step(action1)
                    rewards1= rewards1+reward1

                if(a_sum > b_prev or a_sum==b_prev):
                    m=t+1
                    # b_prev=(1/(m**0.66))
                    b_prev=b
                    count+=1
                    if(m==1):
                        a_sum=1    
                    theta+=(a_sum*(rewards1 - rewards2)/delta)*Delta

                    a_sum=0
                    rewards1=0
                    rewards2=0
                    t+=1

                else:
                    a_sum+=a

                
                state = next_state
   
            
            f.write("{}\n".format(round(ep_reward,8)))

            if(ep%100==0):
                print("episode is: {}, average reward: {}".format(ep,ep_reward))

            # end_time = time.time()
            # print("Execution time in sec", end_time - start_time)