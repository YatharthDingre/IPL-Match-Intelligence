import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st


st.title("IPL Match Intelligence")
st.write("Enter the match situation before an over starts.")
st.caption("For standard 20-over matches only. Predictions are estimates, not guarantees.")

project_folder = Path(__file__).resolve().parent
model_folder = project_folder / "models" / "final_v1"
data_folder = project_folder / "data" / "processed"

@st.cache_data
def load_dropdown_names(path):
    return pd.read_csv(path, usecols=["batting_team", "bowling_team", "venue"], low_memory=False)

try:
    with open(model_folder / "model_metadata.json", encoding="utf-8") as file:
        metadata = json.load(file)
    with open(model_folder / "venue_aliases.json", encoding="utf-8") as file:
        venue_aliases = json.load(file)

    if sklearn.__version__ != metadata["versions"]["scikit_learn"]:
        st.error("Please use the same project .venv that was used to save the models.")
        st.stop()

    runs_model = joblib.load(model_folder / metadata["models"]["next_over_runs"])
    wicket_model = joblib.load(model_folder / metadata["models"]["next_over_wicket"])
    ten_model = joblib.load(model_folder / metadata["models"]["next_over_10plus_base"])
    ten_calibrator = joblib.load(model_folder / metadata["models"]["next_over_10plus_calibrator"])
    win_model = joblib.load(model_folder / metadata["models"]["match_win"])

    names = load_dropdown_names(data_folder / "ipl_cleaned.csv")
except Exception as error:
    st.error("Could not load the saved models or cleaned data. Check the project folders.")
    st.write(str(error))
    st.stop()


team_aliases = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiants": "Rising Pune Supergiant"
}
teams = pd.concat([names["batting_team"], names["bowling_team"]]).dropna().astype(str).str.strip()
teams = teams.replace(team_aliases)
venues = names["venue"].dropna().astype(str).str.strip().replace(venue_aliases)
team_options = sorted(teams[teams != ""].unique())
venue_options = sorted(venues[venues != ""].unique())

st.header("Match-win predictor")
st.caption("The match-win prediction is available for an active second-innings chase.")
st.subheader("Match details")
batting_team = st.selectbox("Batting team", ["Select batting team"] + team_options)
bowling_team = st.selectbox("Bowling team", ["Select bowling team"] + team_options)
venue = st.selectbox("Venue", ["Select venue"] + venue_options)
innings_name = st.selectbox("Innings", ["Second innings", "First innings"])
if innings_name == "First innings":
    st.info("Match-win prediction is available only in the second innings. You can choose next-over predictions below.")

st.subheader("Current match situation")
completed_overs = st.number_input("Completed overs", min_value=0, max_value=19, value=0, step=1)
st.caption("Enter complete overs only. For example, enter 8 before the 9th over. Partial overs such as 8.2 are not supported.")
current_runs = st.number_input("Current team runs", min_value=0, value=0, step=1)
current_wickets = st.number_input("Wickets lost", min_value=0, max_value=9, value=0, step=1)
previous_over_runs = st.number_input("Runs scored in the previous over", min_value=0, value=0, step=1)
st.caption("At the start of the first over, enter 0 for previous-over runs.")

if innings_name == "Second innings":
    target = st.number_input("Target runs to win", min_value=1, value=160, step=1)
else:
    target = 0

with st.expander("Optional: choose next-over predictions"):
    predict_runs = st.checkbox("Estimated next-over runs")
    predict_wicket = st.checkbox("Wicket probability in the next over")
    predict_ten = st.checkbox("Probability of 10 or more runs in the next over")

if st.button("Predict"):
    if batting_team == "Select batting team" or bowling_team == "Select bowling team":
        st.error("Please select both the batting team and the bowling team.")
    elif batting_team == bowling_team:
        st.error("Batting team and bowling team must be different.")
    elif venue == "Select venue":
        st.error("Please select a venue.")
    elif innings_name == "First innings" and not (predict_runs or predict_wicket or predict_ten):
        st.error("For the first innings, please choose at least one optional next-over prediction.")
    elif completed_overs == 0 and (current_runs != 0 or current_wickets != 0 or previous_over_runs != 0):
        st.error("Before the first over, runs, wickets and previous-over runs must be zero.")
    elif previous_over_runs > current_runs:
        st.error("Previous-over runs cannot be greater than the current team score.")
    elif innings_name == "Second innings" and current_runs >= target:
        st.error("The target has already been reached. Enter an active chase.")
    else:
        innings = 1 if innings_name == "First innings" else 2
        current_balls = completed_overs * 6
        current_run_rate = current_runs / completed_overs if completed_overs > 0 else 0.0
        runs_needed = target - current_runs if innings == 2 else 0
        venue = venue_aliases.get(venue, venue)

        state = pd.DataFrame([{
            "innings": innings,
            "over": completed_overs,
            "current_runs": current_runs,
            "current_balls": current_balls,
            "current_wickets": current_wickets,
            "current_run_rate": current_run_rate,
            "previous_over_runs": previous_over_runs,
            "target": target,
            "runs_needed": runs_needed,
            "batting_team": batting_team,
            "bowling_team": bowling_team,
            "venue": venue
        }])

        active_models = []
        if innings == 2:
            active_models.append(win_model)
        if predict_runs:
            active_models.append(runs_model)
        if predict_wicket:
            active_models.append(wicket_model)
        if predict_ten:
            active_models.append(ten_model)
        unseen_inputs = set()
        for model in active_models:
            encoder = model.named_steps["preprocessing"].named_transformers_["categorical"]
            for i, (label, value) in enumerate([
                ("batting team", batting_team), ("bowling team", bowling_team), ("venue", venue)
            ]):
                if value not in encoder.categories_[i]:
                    unseen_inputs.add(label)
        if unseen_inputs:
            st.warning("Not seen during training by one or more models: " + ", ".join(sorted(unseen_inputs)) + ". These predictions may be less reliable.")

        try:
            if innings == 2:
                st.subheader("Match-win probability")
                win_input = state[metadata["match_win_features"]]
                win_probability = win_model.predict_proba(win_input)[0, 1]
                st.success(f"Chasing team win probability: {win_probability * 100:.1f}%")
                st.write(f"Runs needed: {runs_needed} | Balls remaining: {120 - current_balls}")

            if predict_runs or predict_wicket or predict_ten:
                st.subheader("Next-over forecast")
                next_input = state[metadata["next_over_features"]]
                if predict_runs:
                    estimated_runs = runs_model.predict(next_input)[0]
                    st.write(f"Estimated runs: {estimated_runs:.1f}")
                if predict_wicket:
                    wicket_probability = wicket_model.predict_proba(next_input)[0, 1]
                    st.write(f"Probability of at least one team wicket: {wicket_probability * 100:.1f}%")
                if predict_ten:
                    ten_raw = ten_model.predict_proba(next_input)[0, 1]
                    ten_raw = np.clip(ten_raw, 0.000001, 0.999999)
                    ten_log_odds = np.log(ten_raw / (1 - ten_raw)).reshape(1, 1)
                    ten_probability = ten_calibrator.predict_proba(ten_log_odds)[0, 1]
                    st.write(f"Probability of 10 or more runs: {ten_probability * 100:.1f}%")
        except Exception as error:
            st.error("Could not generate the prediction. Check the inputs and model files.")
            st.write(str(error))
