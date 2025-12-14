# generate_dataset.py
import random
import csv
from pathlib import Path

Path("data").mkdir(exist_ok=True)

NUM_ROWS = 1000

with open("data/crowd_risk_data.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "headcount", "child_count", "adult_count",
        "temperature", "humidity", "co2", "sound_level",
        "time_of_day", "weekday", "risk_level"
    ])

    for _ in range(NUM_ROWS):
        headcount = random.randint(0, 80)
        child_count = random.randint(0, headcount)
        adult_count = headcount - child_count
        temperature = random.uniform(26, 38)
        humidity = random.uniform(40, 85)
        co2 = random.uniform(400, 1600)
        sound_level = random.uniform(40, 100)
        time_of_day = random.randint(0, 3)
        weekday = random.randint(0, 1)

        if headcount > 40 and co2 > 1200:
            risk = 2
        elif headcount > 25 or co2 > 900:
            risk = 1
        else:
            risk = 0

        writer.writerow([
            headcount, child_count, adult_count,
            temperature, humidity, co2, sound_level,
            time_of_day, weekday, risk
        ])

print("Dataset generated: data/crowd_risk_data.csv")
