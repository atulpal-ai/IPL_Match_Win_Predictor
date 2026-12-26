import streamlit as st
import pandas as pd
import pickle
from pathlib import Path

st.set_page_config(
    page_title="IPL Win Predictor",
    page_icon="🏏",
    layout="centered"
)

# Load trained model
model_path = Path(__file__).parent / "pipe.pkl"

with open(model_path, "rb") as file:
    pipe = pickle.load(file)

st.title("🏏 IPL Win Predictor")
st.caption(
    "Predict IPL match win probability using machine learning."
)

teams = [
    "Sunrisers Hyderabad",
    "Mumbai Indians",
    "Royal Challengers Bangalore",
    "Kolkata Knight Riders",
    "Punjab Kings",
    "Chennai Super Kings",
    "Rajasthan Royals",
    "Delhi Capitals",
    "Gujarat Titans",
    "Lucknow Super Giants"
]

cities = [
    "Bangalore", "Bengaluru", "Mumbai", "Delhi",
    "Kolkata", "Chennai", "Hyderabad", "Jaipur",
    "Ahmedabad", "Lucknow", "Pune", "Mohali",
    "Chandigarh", "Dharamsala", "Indore", "Nagpur",
    "Ranchi", "Raipur", "Cuttack", "Visakhapatnam",
    "Navi Mumbai", "Guwahati", "Dubai", "Abu Dhabi",
    "Sharjah", "Cape Town", "Port Elizabeth",
    "Durban", "Centurion", "East London",
    "Johannesburg", "Kimberley", "Bloemfontein"
]

# Team selection
col1, col2 = st.columns(2)

with col1:
    batting_team = st.selectbox(
        "Batting Team", teams, index=5
    )

with col2:
    bowling_team = st.selectbox(
        "Bowling Team", teams, index=1
    )

city = st.selectbox("City", cities, index=2)

# Match conditions
col3, col4 = st.columns(2)

with col3:
    total_runs = st.number_input(
        "Target",
        min_value=1,
        value=180,
        step=1
    )

    runs_left = st.number_input(
        "Runs Left",
        min_value=0,
        value=45,
        step=1
    )

with col4:
    balls_left = st.number_input(
        "Balls Left",
        min_value=0,
        max_value=120,
        value=30,
        step=1
    )

    wickets = st.number_input(
        "Wickets Left",
        min_value=0,
        max_value=10,
        value=6,
        step=1
    )

if st.button("Predict Probability", use_container_width=True):

    # Input validation
    if batting_team == bowling_team:
        st.error("Batting and bowling teams must be different.")

    elif runs_left > total_runs:
        st.error("Runs left cannot exceed the target.")

    elif runs_left == 0:
        st.info("The batting team has already reached the target.")

    elif balls_left == 0 or wickets == 0:
        st.info("The innings has ended. Prediction is unavailable.")

    else:
        # Feature engineering
        crr = (
            (total_runs - runs_left) / (120 - balls_left) * 6
            if balls_left != 120 else 0
        )

        rrr = (runs_left * 6) / balls_left

        input_df = pd.DataFrame({
            "batting_team": [batting_team],
            "bowling_team": [bowling_team],
            "city": [city],
            "runs_left": [runs_left],
            "balls_left": [balls_left],
            "wickets": [wickets],
            "total_runs_x": [total_runs],
            "crr": [crr],
            "rrr": [rrr]
        })

        try:
            result = pipe.predict_proba(input_df)

            win = float(result[0][1])
            loss = float(result[0][0])

            st.divider()
            st.subheader("Match Prediction")

            col5, col6 = st.columns(2)

            with col5:
                st.metric(batting_team, f"{win * 100:.2f}%")
                st.progress(win)

            with col6:
                st.metric(bowling_team, f"{loss * 100:.2f}%")
                st.progress(loss)

            st.divider()

            col7, col8 = st.columns(2)

            col7.metric("Current Run Rate", f"{crr:.2f}")
            col8.metric("Required Run Rate", f"{rrr:.2f}")

        except ValueError:
            st.error("The model could not process these inputs.")

st.divider()

st.caption(
    "Developed by Atul Pal | MCA AI/ML | "
    "Predictions are estimates, not guaranteed outcomes."
)
