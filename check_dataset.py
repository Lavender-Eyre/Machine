import pickle


with open(
"large_exploration_dataset.pkl",
"rb"
) as f:

    data=pickle.load(f)


print(
"number of transitions:",
len(data)
)


print(
data[0]
)