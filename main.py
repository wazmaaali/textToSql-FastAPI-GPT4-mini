import os
import re
import sqlite3
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
import openai
from sklearn.linear_model import LinearRegression

# Set your OpenAI API key
openai.api_key = os.getenv("OPENAI_API_KEY")

# Setup SQLite in-memory DB with sample agri data
conn = sqlite3.connect(':memory:', check_same_thread=False)
cursor = conn.cursor()
cursor.execute('CREATE TABLE agri_data(day INTEGER, rainfall REAL, crop_yield REAL)')
sample_data = [
    (1, 5, 20),
    (2, 10, 40),
    (3, 15, 50),
    (4, 10, 55),
    (5, 0, 45),
    (6, 20, 70),
    (7, 25, 75),
    (8, 30, 80),
]
cursor.executemany('INSERT INTO agri_data(day, rainfall, crop_yield) VALUES (?, ?, ?)', sample_data)
conn.commit()

# Train simple linear regression ML model for predictions
X = np.array([(row[0], row[1]) for row in sample_data])
y = np.array([row[2] for row in sample_data])
model = LinearRegression()
model.fit(X, y)

app = FastAPI()

class UserQuery(BaseModel):
    question: str

import re

def extract_day_rainfall(question):
    # Regex to capture variations like "day 9" or "Day: 9"
    day_match = re.search(r"day\s*(\d+)", question, re.IGNORECASE)
    # Regex to capture rainfall in mm, with or without space before unit
    rain_match = re.search(r"rainfall\s*(?:is\s*)?(\d+(?:\.\d+)?)\s*mm?", question, re.IGNORECASE)
    
    if day_match and rain_match:
        return int(day_match.group(1)), float(rain_match.group(1))
    return None, None

def call_openai(prompt: str, temperature=0):
    """Generic OpenAI call."""
    response = openai.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=200,
    )
    return response.choices[0].message.content.strip()


def handle_sql_and_summary(question: str):
    """One LLM call to produce SQL, execute, and summarize."""
    # Ask LLM for both SQL and natural language answer
    prompt = f"""
    You are an expert on an agriculture database with a table 'agri_data' (day, rainfall, crop_yield).
    The user will ask a question in natural language.
    1. Convert it to a SQL query.
    2. Execute it in your head using this data:
       {sample_data}
    3. Return ONLY a short, friendly answer for the user, not the SQL.

    User question: "{question}"
    """
    return call_openai(prompt)

@app.post("/chat")
async def chat_endpoint(user_query: UserQuery):
    question = user_query.question.lower()

    # Prediction request
    if any(word in question for word in ["predict", "prediction", "forecast"]):
        day, rainfall = extract_day_rainfall(question)
        if day is not None and rainfall is not None:
            pred = model.predict(np.array([[day, rainfall]]))[0]
            return {"response": f"Based on your inputs, the predicted crop yield is {pred:.2f} kg."}
        else:
            return {"response": "I couldn't extract prediction parameters (day and rainfall) from your question."}

    # SQL + summary in one LLM call
    response = handle_sql_and_summary(question)
    return {"response": response}
