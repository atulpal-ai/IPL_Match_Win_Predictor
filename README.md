# 🏏 IPL Match Win Predictor

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Scikit Learn](https://img.shields.io/badge/Scikit_Learn-F7931E?style=for-the-badge&logo=scikitlearn)
![Machine Learning](https://img.shields.io/badge/Machine_Learning-6C63FF?style=for-the-badge)

## Overview

An interactive machine learning application that predicts IPL match win probabilities during a run chase using match conditions and a trained Logistic Regression model.

## Live Demo

[![Launch Application](https://img.shields.io/badge/Launch-Live_Application-FF4B4B?style=for-the-badge&logo=streamlit)](https://ipl-cricket-win-predictor.streamlit.app)

## Application Preview

![Application Interface](app-interface.png)

### Prediction Results

![Prediction Results](prediction-result.png)

## Key Features

- Interactive Streamlit web application.
- Win probability prediction for both teams.
- Support for 10 IPL teams.
- Current and required run rate calculation.
- Match input validation.
- Visual probability progress bars.
- Cloud deployment using Streamlit Community Cloud.

## Technology Stack

| Category | Technology |
|---|---|
| Programming Language | Python |
| Machine Learning | scikit-learn |
| Algorithm | Logistic Regression |
| Data Processing | Pandas, NumPy |
| Web Application | Streamlit |
| Model Serialization | Pickle |
| Deployment | Streamlit Community Cloud |

## Model Features

The prediction model uses the following input features:

- Batting team
- Bowling team
- Match city
- Runs remaining
- Balls remaining
- Wickets remaining
- Target
- Current run rate (CRR)
- Required run rate (RRR)

## Example Prediction

| Match Condition | Value |
|---|---|
| Batting Team | Chennai Super Kings |
| Bowling Team | Mumbai Indians |
| City | Mumbai |
| Target | 180 |
| Runs Remaining | 45 |
| Balls Remaining | 30 |
| Wickets Remaining | 6 |

### Model Output

| Team | Predicted Win Probability |
|---|---:|
| Chennai Super Kings | 54.55% |
| Mumbai Indians | 45.45% |

These probabilities are example model outputs, not guaranteed match results.

## Project Structure

```text
IPL_Match_Win_Predictor/
├── app.py
├── pipe.pkl
├── ipl_win_predictor.ipynb
├── requirements.txt
├── app-interface.png
├── prediction-result.png
└── README.md
```

## Installation and Setup

### Clone the repository

```bash
git clone https://github.com/atulpal-ai/IPL_Match_Win_Predictor.git
cd IPL_Match_Win_Predictor
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the application

```bash
streamlit run app.py
```

## Model Workflow

1. Historical IPL data processing.
2. Feature engineering.
3. Logistic Regression model training.
4. Model pipeline serialization.
5. User input validation.
6. Win probability prediction.
7. Result visualization using Streamlit.

## Limitations

- Predictions depend on historical training data.
- Match conditions are entered manually.
- Player injuries, weather, and individual player form are not considered directly.
- Prediction probabilities are estimates, not guarantees.

## Future Improvements

- Automated live match data integration.
- Player-level feature engineering.
- Comparison of multiple ML algorithms.
- Probability calibration and enhanced model evaluation.
- Automated testing.

## Developer

**Atul Pal**

MCA (Artificial Intelligence & Machine Learning)

[LinkedIn](https://www.linkedin.com/in/atulpal-ai/) |
[GitHub](https://github.com/atulpal-ai)
