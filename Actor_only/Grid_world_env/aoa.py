import os
os.environ['PYTHONHASHSEED']=str(0)
import random
import numpy as np
import sys
import numpy as np
import time

from numpy.random import choice
from numpy.random import randint
from scipy.special import softmax
from collections import deque
from scipy.stats import bernoulli
import matplotlib.pyplot as plt


class A2CAgent:
    def __init__(self, state_size, action_size,rnd_s):
        
        self.render = False
        self.load_model = False
        # get size of state and action
        self.state_size = state_size
        self.action_size = action_size
        self.value_size = 1
        self.size=int(np.sqrt(state_size))
        self.action_table = [0,-1,1,-self.size,self.size]
        
        self.r=np.loadtxt('./store_reward/store_reward_file'+str(rnd_s)+'.txt', dtype="uint8", delimiter=' ')
       
        self.ff=self.size
        self.d=self.state_size//self.ff #d is the dimension of state feature vector
        self.l=20 #number of randomly generated 1 in the state feture vector of dimention d

        self.feature_mat=np.zeros((state_size, self.d))

        for st in range (0,self.state_size-1):
            self.feature_mat[st:]=self.feat(st)

    def get_next(self,state,action):
        #print(state)
        state_index=state
        next_state_index = state_index + self.action_table[action]
        

        if next_state_index > self.state_size-1 or next_state_index < 0:
            next_state_index = state_index
            reward=0
        else:
            reward=self.r[state_index]               
        
        return next_state_index,reward
    
    def feat(self,state):
        res=np.zeros(self.d)
        for i in range(self.l):
            loc_1 = np.random.randint(0, self.d-1)
            res[loc_1]=1
        return res

    def phi(self,state,action):
        res1=np.zeros(action_size*(self.d))
        res1[(action*(self.d)):((action+1)*(self.d))]=self.feature_mat[state]
        return res1     
  
    
if __name__ == "__main__":
    
    # start_time=time.time()
    if not os.path.exists("./reward_log"):   
        os.makedirs("./reward_log") 
    no_seeds=15
    for rnd_s in range(no_seeds):
        print("check file no:",rnd_s)
        state_size = 100*100 #env.observation_space.shape[0]
        action_size = 5 #env.action_space.n
        
        total_runs = 100000


        average_reward = 0
        # make agent
        agent = A2CAgent(state_size, action_size,rnd_s)
                
        returns=deque(maxlen=10000)
        
        theta = np.zeros(agent.d*action_size)

        delta=0.6
        m=0
        m_list=[]
        m_list.append(m)
        a_sum=0 
        state = 0
        rewards=0
        rewards1=0
        rewards2=0
        
        b_prev=1
        count=0
        rv = bernoulli.rvs(p=0.5, size=(action_size*(agent.d)))
        Delta=np.array(rv)
        Delta[Delta==0]=-1

        t_val=[]
        avg_reward=[]
        f=open('./reward_log/SPSA_re_seq_logFile_avgReward'+str(rnd_s),"w+")
        for t in range(total_runs):
            # print("Initial state is:", state.shape, state)
            t_val.append(t)
            if(t<50000):
                a=1/(t+1)
                b=1/((t+1)** 0.66)
            else:
                a=10/(t+1)
                b=10/((t+1)** 0.66)     
            probs=softmax([np.dot(agent.phi(state,k),theta) for k in range(action_size)])
            
            action=choice(action_size,p=probs/np.sum(probs))          
            next_state, reward = agent.get_next(state,action)
            
            returns.append(reward)
            rewards+=reward
            rewards2+=reward

            theta1=np.copy(theta)    
            probs1=softmax([np.dot(agent.phi(state,k),(theta1+(delta*Delta))) for k in range(action_size)])
            action1=choice(action_size,p=probs1/np.sum(probs1))
            next_state1, reward1 = agent.get_next(state,action1)
            rewards1+=reward1
                                
            if(a_sum > b_prev or a_sum==b_prev):
                m=t+1
                m_list.append(m)
                # b_prev=(1/(m**0.66))
                b_prev=b
                count+=1
                if(m==1):
                    a_sum=1
                theta+=(a_sum*(rewards1 - rewards2)/delta)*Delta

                a_sum=0
                rewards1=0
                rewards2=0 
                            
            else:  
                a_sum+=a 

            # average_reward=rewards/(t+1)
            average_reward=np.mean(returns)
            avg_reward.append(average_reward)
            f.write("{}\n".format(round(average_reward,8)))  
            if(t%10000==0):
                print("time is: {}, average reward: {}, state:{},{}".format(t, average_reward, state,next_state))
                
            state = next_state    
            # end_time = time.time()
            # print("Execution time in sec", end_time - start_time)     