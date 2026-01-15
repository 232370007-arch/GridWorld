import streamlit as st
import numpy as np
import random

# ---------------- GRID WORLD SETUP ----------------
GRID_SIZE = 5
ACTIONS = ["UP", "DOWN", "LEFT", "RIGHT"]
ACTION_DELTA = {
    "UP": (-1, 0),
    "DOWN": (1, 0),
    "LEFT": (0, -1),
    "RIGHT": (0, 1)
}

GOAL_STATE = (4, 4)
NEGATIVE_STATE = (3, 3)
OBSTACLES = [(1, 1), (2, 1)]

STEP_REWARD = -0.1
GOAL_REWARD = 10
NEGATIVE_REWARD = -10

# ---------------- MDP FUNCTIONS ----------------
def is_valid(state):
    x, y = state
    return 0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE and state not in OBSTACLES

def get_next_state(state, action):
    dx, dy = ACTION_DELTA[action]
    new_state = (state[0] + dx, state[1] + dy)
    if is_valid(new_state):
        return new_state
    return state

def reward(state):
    if state == GOAL_STATE:
        return GOAL_REWARD
    if state == NEGATIVE_STATE:
        return NEGATIVE_REWARD
    return STEP_REWARD

# ---------------- VALUE ITERATION ----------------
def value_iteration(gamma, iterations=20):
    V = np.zeros((GRID_SIZE, GRID_SIZE))

    for _ in range(iterations):
        new_V = V.copy()
        for i in range(GRID_SIZE):
            for j in range(GRID_SIZE):
                state = (i, j)
                if state in OBSTACLES or state in [GOAL_STATE, NEGATIVE_STATE]:
                    continue

                values = []
                for a in ACTIONS:
                    next_state = get_next_state(state, a)
                    r = reward(next_state)
                    values.append(r + gamma * V[next_state])

                new_V[state] = max(values)
        V = new_V
    return V

# ---------------- POLICY ITERATION ----------------
def policy_iteration(gamma, iterations=10):
    policy = np.random.choice(ACTIONS, size=(GRID_SIZE, GRID_SIZE))
    V = np.zeros((GRID_SIZE, GRID_SIZE))

    for _ in range(iterations):
        # Policy Evaluation
        for _ in range(10):
            for i in range(GRID_SIZE):
                for j in range(GRID_SIZE):
                    state = (i, j)
                    if state in OBSTACLES or state in [GOAL_STATE, NEGATIVE_STATE]:
                        continue
                    action = policy[state]
                    next_state = get_next_state(state, action)
                    V[state] = reward(next_state) + gamma * V[next_state]

        # Policy Improvement
        for i in range(GRID_SIZE):
            for j in range(GRID_SIZE):
                state = (i, j)
                if state in OBSTACLES or state in [GOAL_STATE, NEGATIVE_STATE]:
                    continue

                best_action = None
                best_value = -1e9
                for a in ACTIONS:
                    next_state = get_next_state(state, a)
                    val = reward(next_state) + gamma * V[next_state]
                    if val > best_value:
                        best_value = val
                        best_action = a

                policy[state] = best_action
    return V, policy

# ---------------- STREAMLIT UI ----------------
st.title("Grid World MDP Visualization")

algorithm = st.selectbox("Select Algorithm", ["Value Iteration", "Policy Iteration"])
gamma = st.slider("Discount Factor (γ)", 0.1, 0.99, 0.9)

if st.button("Run Algorithm"):
    if algorithm == "Value Iteration":
        V = value_iteration(gamma)
        st.subheader("Value Function")
        st.dataframe(V)
    else:
        V, policy = policy_iteration(gamma)
        st.subheader("Value Function")
        st.dataframe(V)
        st.subheader("Policy")
        st.dataframe(policy)
