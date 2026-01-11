import gymnasium as gym
import numpy as np

env = gym.make("Taxi-v3", render_mode="ansi")
print (env.metadata["render_modes"])
Q = np.zeros((env.observation_space.n, env.action_space.n))

alpha = 0.1
gamma = 0.6
epsilon = 0.1

for episode in range(10000):
    state, _ = env.reset()
    done = False
    while not done:
        if np.random.rand() < epsilon:
            action = env.action_space.sample()
        else:
            action = np.argmax(Q[state])
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        Q[state, action] = Q[state, action] + alpha * (
            reward + gamma * np.max(Q[next_state]) - Q[state, action]
        )
        state = next_state
env.close()
print("Training finished.\n")

# Test run
test_env = gym.make("Taxi-v3", render_mode="human")  # <-- human render here
state, _ = test_env.reset()
done = False
while not done:
    action = np.argmax(Q[state])  # greedy action
    state, reward, terminated, truncated, _ = test_env.step(action)
    done = terminated or truncated
    test_env.render()

test_env.close()
