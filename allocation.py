import numpy as np
import pandas as pd
import random
import matplotlib.pyplot as plt
import pickle
import streamlit as st

st.set_page_config(page_title="Student Topic Allocation", layout="wide")

st.title("Student Topic Allocation using Greedy Algorithm")

students = ["A", "B", "C", "D", "E"]
topics = ["AI", "Robotics", "ML"]

preferences = {
    "A": ["AI", "Robotics", "ML"],
    "B": ["Robotics", "AI", "ML"],
    "C": ["ML", "AI", "Robotics"],
    "D": ["AI", "ML", "Robotics"],
    "E": ["Robotics", "ML", "AI"]
}

# -----------------------------
# Greedy Allocation
# -----------------------------
def greedy_allocation(students, topics, preferences):

    allocation = {}
    available_topics = topics.copy()

    for student in students:

        for pref in preferences[student]:

            if pref in available_topics:
                allocation[student] = pref
                available_topics.remove(pref)
                break

        if student not in allocation:
            allocation[student] = None

    return allocation


# -----------------------------
# Satisfaction Score
# -----------------------------
def satisfaction_score(allocation, preferences):

    score = 0

    for student, topic in allocation.items():

        if topic is None:
            continue

        rank = preferences[student].index(topic)
        score += (3 - rank)

    return score


# -----------------------------
# Random Allocation
# -----------------------------
def random_allocation(students, topics):

    allocation = {}

    shuffled_topics = topics.copy()
    random.shuffle(shuffled_topics)

    for i, student in enumerate(students):

        if i < len(shuffled_topics):
            allocation[student] = shuffled_topics[i]
        else:
            allocation[student] = None

    return allocation


# -----------------------------
# Count Unassigned
# -----------------------------
def count_unassigned(allocation):

    return list(allocation.values()).count(None)


# -----------------------------
# Preference Distribution
# -----------------------------
def preference_distribution(allocation, preferences):

    distribution = {
        "1st_choice": 0,
        "2nd_choice": 0,
        "3rd_choice": 0,
        "unassigned": 0
    }

    for student, topic in allocation.items():

        if topic is None:
            distribution["unassigned"] += 1

        else:
            rank = preferences[student].index(topic)

            if rank == 0:
                distribution["1st_choice"] += 1
            elif rank == 1:
                distribution["2nd_choice"] += 1
            else:
                distribution["3rd_choice"] += 1

    return distribution


# -----------------------------
# Average Satisfaction
# -----------------------------
def average_satisfaction(allocation, preferences):

    total_score = 0
    n = len(allocation)

    for student, topic in allocation.items():

        if topic is None:
            continue

        rank = preferences[student].index(topic)
        score = 3 - rank
        total_score += score

    return total_score / n


# -----------------------------
# Run Experiments
# -----------------------------
greedy_scores = []
random_scores = []

greedy_unassigned = []
random_unassigned = []

for i in range(100):

    shuffled_students = students.copy()
    random.shuffle(shuffled_students)

    g_result = greedy_allocation(shuffled_students, topics, preferences)
    r_result = random_allocation(students, topics)

    greedy_scores.append(satisfaction_score(g_result, preferences))
    random_scores.append(satisfaction_score(r_result, preferences))

    greedy_unassigned.append(count_unassigned(g_result))
    random_unassigned.append(count_unassigned(r_result))


# -----------------------------
# Metrics Display
# -----------------------------
col1, col2 = st.columns(2)

col1.metric("Greedy Avg Score", round(np.mean(greedy_scores),2))
col2.metric("Random Avg Score", round(np.mean(random_scores),2))

col3, col4 = st.columns(2)

col3.metric("Greedy Avg Unassigned", round(np.mean(greedy_unassigned),2))
col4.metric("Random Avg Unassigned", round(np.mean(random_unassigned),2))


# -----------------------------
# Histogram Comparison
# -----------------------------
st.subheader("Algorithm Performance Comparison")

fig, ax = plt.subplots()

ax.hist(greedy_scores, bins=10, alpha=0.6, label="Greedy")
ax.hist(random_scores, bins=10, alpha=0.6, label="Random")

ax.legend()
ax.set_title("Satisfaction Score Distribution")
ax.set_xlabel("Score")
ax.set_ylabel("Frequency")

st.pyplot(fig)


# -----------------------------
# Final Greedy Result
# -----------------------------
final_result = greedy_allocation(students, topics, preferences)

avg_sat = average_satisfaction(final_result, preferences)
unassigned = count_unassigned(final_result)

st.subheader("Final Allocation Results")

st.write("Average Satisfaction:", avg_sat)
st.write("Unassigned Students:", unassigned)

dist = preference_distribution(final_result, preferences)

st.write("Preference Distribution:", dist)


# -----------------------------
# Bar Chart
# -----------------------------
fig2, ax2 = plt.subplots()

ax2.bar(list(dist.keys()), list(dist.values()))

ax2.set_title("Preference Rank Distribution")
ax2.set_xlabel("Preference Level")
ax2.set_ylabel("Number of Students")

st.pyplot(fig2)


# -----------------------------
# Save Model
# -----------------------------
model_data = {
    "students": students,
    "topics": topics,
    "preferences": preferences,
    "final_allocation": final_result
}

with open("greedy_allocation_model.pkl", "wb") as f:
    pickle.dump(model_data, f)

st.success("Model saved as greedy_allocation_model.pkl")