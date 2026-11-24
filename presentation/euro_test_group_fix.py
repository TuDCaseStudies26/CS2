import pandas as pd

# path from root of directory
euro_test_path = "./data/EuroTest.csv"
save_path = "./data/EuroTestFix.csv"

# load data
df = pd.read_csv(euro_test_path)

# the last 30 matches are not groupstage in the test dataset
# the rest is groupstage
last_group_idx = len(df) - 31

# set the groupstage vals to 1 for the groupstage games
df.loc[:last_group_idx, "GroupStage"] = 1

# there are games, that were decided in overtime. So they played 30 minutes
# longer than a normal game. probably problematic for poisson distribution
# we use a dict with a team tuple as key and the result of the game in the
# regular time as the value
# there were also games decided in the penalty shit, but we only change results
# that were different for the first 90 minutes and the overtime
games_in_overtime = {
    ("England", "Slovakia"): (1, 1),
    ("Spain", "Germany"): (1, 1),
}

# only non groupstage matches are relevant
for (t1, t2), (s1, s2) in games_in_overtime.items():
    temp_mask = (df["Team"] == t1) & (df["Opponent"] == t2) & (df["GroupStage"] == 0)
    df.loc[temp_mask, "Goals"] = s1
    temp_mask = (df["Team"] == t2) & (df["Opponent"] == t1) & (df["GroupStage"] == 0)
    df.loc[temp_mask, "Goals"] = s2

# save the dataframe
df.to_csv(save_path)
