import numpy as np
import pandas as pd
import random
import matplotlib.pyplot as plt
import pickle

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

    count = 0

    for topic in allocation.values():
        if topic is None:
            count += 1

    return count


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


print("Greedy Avg Score:", np.mean(greedy_scores))
print("Random Avg Score:", np.mean(random_scores))

print("Greedy Avg Unassigned:", np.mean(greedy_unassigned))
print("Random Avg Unassigned:", np.mean(random_unassigned))


# -----------------------------
# Histogram Comparison
# -----------------------------
plt.hist(greedy_scores, bins=10, alpha=0.6, label="Greedy")
plt.hist(random_scores, bins=10, alpha=0.6, label="Random")

plt.legend()
plt.title("Algorithm Performance Comparison")
plt.xlabel("Satisfaction Score")
plt.ylabel("Frequency")

plt.show()


# -----------------------------
# Final Greedy Result
# -----------------------------
final_result = greedy_allocation(students, topics, preferences)

avg_sat = average_satisfaction(final_result, preferences)
print("Average Satisfaction:", avg_sat)

unassigned = count_unassigned(final_result)
print("Unassigned Agents:", unassigned)

dist = preference_distribution(final_result, preferences)

print("Preference Distribution:", dist)


# -----------------------------
# Bar Chart
# -----------------------------
plt.bar(list(dist.keys()), list(dist.values()))

plt.title("Preference Rank Distribution")
plt.xlabel("Preference Level")
plt.ylabel("Number of Students")

plt.show()


# -----------------------------
# Save Model / Results
# -----------------------------
model_data = {
    "students": students,
    "topics": topics,
    "preferences": preferences,
    "final_allocation": final_result
}

with open("greedy_allocation_model.pkl", "wb") as f:
    pickle.dump(model_data, f)

print("Model saved as greedy_allocation_model.pkl")