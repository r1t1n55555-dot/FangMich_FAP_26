import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

env = gym.make("FrozenLake-v1" , is_slippery = False)
# print(env.observation_space , env.action_space)


q_table = np.zeros((env.observation_space.n , env.action_space.n))
episodes = 2000
epsilon = 1
lr = 0.1
gamma = 0.9
decayRate = 0.995
rewards = []
def train(episodes , lr , gamma , q_table , rewards , epsilon , decayRate):
    for episode in range(episodes):
        state , info = env.reset()
        total_reward = 0
        end = False
        while not end:
            
            if np.random.random() < epsilon:
                action = env.action_space.sample()
            else:
                action = np.argmax(q_table[state])
            
            next_step , reward , terminated , truncated , info = env.step(action)
            old_value = q_table[state , action]
            
            if terminated or truncated:
                next_max = 0
            else:
                next_max = np.max(q_table[next_step])
            
            q_table[state , action] =old_value + lr*(reward + gamma*next_max - old_value)
            
            total_reward += reward
            state = next_step
            end = terminated or truncated
        
        epsilon = max(0.005 , epsilon * decayRate)
        #print(total_reward)
        rewards.append(total_reward)
train(episodes , lr , gamma , q_table , rewards , epsilon , decayRate)
# print(np.mean(rewards[1900:2000]))
#plt.figure(figsize=(100,50))

fig , ax = plt.subplots(3,2 , figsize=(14,7))
plt.subplots_adjust(
    hspace=1, 
    wspace=1  
)
#plotting the original with ep = 2000 , lr = 0.1 , discount factor = 0.9
ax[0 , 0].plot(range(episodes) , rewards)
ax[0,0].set_title("Rewards Vs Episodes (Episodes = 2000 , lr = 0.1 , discount factor = 0.9)")

#changing episodes to 200
episodes = 200
q_table2 = np.zeros((env.observation_space.n , env.action_space.n))
rewards = []
train(episodes , lr , gamma , q_table2 , rewards , epsilon , decayRate)
ax[0 , 1].plot(range(episodes) , rewards)
ax[0,1].set_title("Rewards Vs Episodes (Episodes = 200 ,  lr = 0.1 , discount factor = 0.9)")

#Episodes 200  , lr = 0.5
episodes = 200
lr = 0.5
q_table3 = np.zeros((env.observation_space.n , env.action_space.n))
rewards = []
train(episodes , lr , gamma , q_table3 , rewards , epsilon , decayRate)
ax[1,0].plot(range(episodes) , rewards)
ax[1,0].set_title("Rewards Vs Episodes (Episodes = 200 ,  lr = 0.5 , discount factor = 0.9)")

#episode = 1000 , lr = 0.1 , discount factor  = 0.95
episodes = 1000
lr = 0.1
gamma = 0.95
rewards = []
q_table4 = np.zeros((env.observation_space.n , env.action_space.n))
train(episodes , lr , gamma , q_table4 , rewards , epsilon, decayRate)
ax[1,1].plot(range(episodes) , rewards)
ax[1,1].set_title("Rewards Vs Episodes (Episodes = 1000 ,  lr = 0.1 , discount factor = 0.95)")

#episodes = 1000  ,lr = 0.1 , discount factor = 0.8 , epsilon decay = 0.9
gamma = 0.8
decayRate = 0.9
rewards = []
q_table5 = np.zeros((env.observation_space.n , env.action_space.n))
train(episodes , lr , gamma , q_table5 , rewards , epsilon, decayRate)
ax[2,0].plot(range(episodes) , rewards)
ax[2,0].set_title("(Episodes = 1000,discount factor = 0.8 ,decayRate = 0.9)")

#episodes = 5000  ,lr = 0.1 , discount factor = 0.9 , epsilon decay = 0.999
gamma = 0.9
decayRate = 0.999
rewards = []
episodes = 5000
q_table6 = np.zeros((env.observation_space.n , env.action_space.n))
train(episodes , lr , gamma , q_table6 , rewards , epsilon, decayRate)
ax[2,1].plot(range(episodes) , rewards)
ax[2,1].set_title("(Episodes = 5000,discount factor = 0.9 , decayRate = 0.999)")

plt.tight_layout()
plt.show()


test_episodes = 100
success = 0

for episode in range(test_episodes):
    state, info = env.reset()
    done = False

    while not done:
        action = np.argmax(q_table[state])

        next_state, reward, terminated, truncated, info = env.step(action)

        state = next_state
        done = terminated or truncated

    success += reward

success_rate = success / test_episodes * 100

print("Testing on initially trained model Success rate:", success_rate, "%")
