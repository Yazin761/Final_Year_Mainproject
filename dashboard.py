import streamlit as st
import pymongo
import pandas as pd
from datetime import datetime

st.set_page_config(page_title="SmartCrowd Dashboard", layout="wide")

# MongoDB connection
client = pymongo.MongoClient("mongodb://localhost:27017/")
db = client['crowdguardian']
collection = db['events']

st.title("📊 SmartCrowd Guardian Dashboard")

# Fetch events
events = list(collection.find().sort([('_id', -1)]).limit(20))
if events:
    df = pd.DataFrame(events)
    df = df[["_id", "person_id", "event", "inside_estimate", "time"]]
    df.rename(columns={
        "_id": "EventID",
        "person_id": "PersonID",
        "event": "Event",
        "inside_estimate": "People Inside",
        "time": "Time"
    }, inplace=True)

    # Convert time to 12-hour format
    df["Time"] = pd.to_datetime(df["Time"]).dt.strftime("%I:%M:%S %p")

    st.dataframe(df)

    # Show metrics
    inside_now = df["People Inside"].iloc[0]
    total_entries = (df["Event"] == "entry").sum()
    total_exits = (df["Event"] == "exit").sum()

    col1, col2, col3 = st.columns(3)
    col1.metric("Current Inside", inside_now)
    col2.metric("Total Entries", total_entries)
    col3.metric("Total Exits", total_exits)
else:
    st.warning("⚠️ No events found in MongoDB. Run `main.py` first!")



