# I-94 one-hour traffic forecast API

This FastAPI app serves the eight-feature model trained in the Colab notebook. `POST /predict` accepts hourly traffic history and returns the target hour and estimated vehicle count. `GET /health` confirms that the app loaded the model.

## Try the API in your Colab notebook

Upload `Traffic_Forecast_API.zip` to the session that contains your exported `traffic_forecast.joblib`. In a notebook cell, extract the starter, put the bundle beside `main.py`, and install the API dependencies.

```python
!python -m zipfile -e Traffic_Forecast_API.zip .
!cp traffic_forecast.joblib Traffic_Forecast_API/
%cd Traffic_Forecast_API
%pip install -r requirements.txt
```

Use the FastAPI test client to send a request without starting a separate server.

```python
import json
from pathlib import Path
from fastapi.testclient import TestClient
from main import app

payload = json.loads(Path("example_request.json").read_text())
with TestClient(app) as client:
    response = client.post("/predict", json=payload)
    response.raise_for_status()
    print(response.json())
```

With your evaluated Colab bundle, the historical example should return a forecast for `2018-02-04T11:00:00` of about **3,523.5 vehicles**.

## Run the server locally

Extract the archive and place your bundle beside `main.py`. Use a Python environment that matches the model's Colab versions of scikit-learn, NumPy, pandas, joblib, and SciPy. The saved bundle lists the first four versions. Use a bundle you created or obtained from a trusted source. [scikit-learn model persistence guidance](https://scikit-learn.org/stable/model_persistence.html)

From the folder containing `main.py`, run these commands after installing the matching model dependencies.

```text
python -m pip install -r requirements.txt
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Open [the interactive API docs](http://127.0.0.1:8000/docs) and submit the contents of `example_request.json` under `POST /predict`.

## Request fields

| Field | Meaning |
|---|---|
| `origin` | The most recent completed hour whose traffic count is available when issuing the forecast. |
| `history` | Observations with a `timestamp` and a nonnegative integer `vehicles` count. Supply at most one reading per hour. |

Use recorded local clock labels on the hour without a UTC offset, matching the training file. Each request needs the count at the origin. When available, the two preceding hours fill the three-hour mean. The readings at the target hour one day and one week earlier supply the corresponding historical inputs. Omit missing readings. The model can use missing values in those historical inputs.

The sample contains public observations from [John Hogue, Metro Interstate Traffic Volume](https://doi.org/10.24432/C5X60B), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The app serves the single westbound I-94 station represented in that dataset.

