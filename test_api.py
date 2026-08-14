import requests

URL = "http://127.0.0.1:5000/predict"
sample_data = {
    "road_type": "rural",
    "num_lanes": 1,
    "curvature": 0.99,
    "speed_limit": 35,
    "lighting": "daylight",
    "weather": "clear",
    "road_signs_present": True,
    "public_road": False,
    "time_of_day": "evening",
    "holiday": True,
    "school_season": False,
    "num_reported_accidents": 3,
}

res = requests.post(URL, json=sample_data)
print(res.json())