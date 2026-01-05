from flask import Flask, render_template, request
import xgboost as xgb
import pandas as pd
import os
from datetime import datetime, timedelta

app = Flask(__name__)

MODELS = {
    "amsterdam": "models/xgb_amsterdam.json",
    "athens": "models/xgb_athens.json",
    "barcelona": "models/xgb_barcelona.json",
    "berlin": "models/xgb_berlin.json",
    "budapest": "models/xgb_budapest.json",
    "lisbon": "models/xgb_lisbon.json",
    "london": "models/xgb_london.json",
    "paris": "models/xgb_paris.json",
    "rome": "models/xgb_rome.json",
    "vienna": "models/xgb_vienna.json"
}

DATASETS = {
    "amsterdam": "data/df_amsterdam.csv",
    "athens": "data/df_athens.csv",
    "barcelona": "data/df_barcelona.csv",
    "berlin": "data/df_berlin.csv",
    "budapest": "data/df_budapest.csv",
    "lisbon": "data/df_lisbon.csv",
    "london": "data/df_london.csv",
    "paris": "data/df_paris.csv",
    "rome": "data/df_rome.csv",
    "vienna": "data/df_vienna.csv"
}

ROOM_TYPES = ["Entire home", "Private room", "Shared room"]

def encode_room_type(room_type):
    if room_type == "Private room":
        return 1, 0
    elif room_type == "Shared room":
        return 0, 1
    else:
        return 0, 0

def load_model(city):
    path = MODELS.get(city)
    booster = xgb.Booster()
    booster.load_model(path)
    return booster


def generate_nights(start_date, end_date):
    days = []
    cur = start_date
    while cur < end_date:
        days.append(cur)
        cur += timedelta(days=1)
    return days

def find_closest_listings(city, predicted_price, k=3):
    path = DATASETS.get(city)
    if not path or not os.path.exists(path):
        return []

    df = pd.read_csv(path)

    df["price_diff"] = abs(df["realSum"] - predicted_price)

    closest = df.sort_values("price_diff").head(k)

    return closest[["realSum", "room_type", "person_capacity"]].to_dict(orient="records")

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST":

        city = request.form.get("city")
        model = load_model(city)

        room_type = request.form.get("room_type")
        rt_private, rt_shared = encode_room_type(room_type)


        rest_index_norm = float(request.form.get("rest_index"))
        attr_index_norm = float(request.form.get("attr_index"))
        person_capacity = float(request.form.get("person_capacity"))
        bedrooms = float(request.form.get("bedrooms"))
        dist = float(request.form.get("dist"))
        metro_dist = float(request.form.get("metro_dist"))

        start_date = datetime.strptime(request.form.get("start_date"), "%Y-%m-%d")
        end_date = datetime.strptime(request.form.get("end_date"), "%Y-%m-%d")

        nights = generate_nights(start_date, end_date)

        nightly_prices = []

        for night in nights:
            weekday = night.weekday()
            weekdays_flag = 1 if weekday < 5 else 0

            df = pd.DataFrame([{
                "room_shared": rt_shared,
                "room_private": rt_private,
                "person_capacity": person_capacity,
                "bedrooms": bedrooms,
                "dist": dist,
                "metro_dist": metro_dist,
                "weekdays": weekdays_flag,
                "rest_index_norm": rest_index_norm,
                "attr_index_norm": attr_index_norm,
                "room_type_Private room": rt_private,
                "room_type_Shared room": rt_shared
            }])

            dtest = xgb.DMatrix(df.values, feature_names=list(df.columns))
            night_price = float(model.predict(dtest)[0])
            nightly_prices.append(night_price)

        total_price = sum(nightly_prices)
        prediction = total_price

    closest_listings = find_closest_listings(city, total_price, k=3)

    return render_template("index.html",
                           prediction=prediction,
                           cities=MODELS.keys(),
                           room_types=ROOM_TYPES,
                           similar_listings=closest_listings)


if __name__ == "__main__":
    app.run(debug=True)