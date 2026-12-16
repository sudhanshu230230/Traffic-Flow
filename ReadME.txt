# Traffic Flow Prediction

Forecast hourly vehicle counts one hour ahead for the westbound I-94 traffic counter between Minneapolis and St Paul. The project uses a chronological train, validation, and test split and serves the fitted model through a FastAPI endpoint.

## Results

The final model is a histogram gradient boosting regressor with **31 maximum leaves** and **200 boosting iterations**. It reached **151.62 MAE** on the shared validation sample in Colab. After selecting the settings, I refit the model on training and validation data and scored it on the held-out test period.

| Method | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|
| Latest observed hour | 593.80 | 820.24 | 0.83 |
| Same hour yesterday | 553.85 | 1,024.16 | 0.73 |
| Same hour last week | 311.49 | 609.60 | 0.90 |
| Gradient boosting | **136.10** | **211.79** | **0.99** |

MAE and RMSE are in vehicles per hour. The table uses the same **5,665 test hours** for every method. The test period contains 5,698 eligible forecasts. Gradient boosting reduced MAE by **56.3%** relative to the weekly baseline on the shared hours. Its test MAE was **201.46** during weekday rush hours and **118.57** during other weekday hours.

## Data and forecasting method

The [UCI Metro Interstate Traffic Volume dataset](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume) contains 48,204 rows covering 2012–2018. Each of the 40,575 distinct timestamps has one consistent traffic count. When several weather descriptions share the hour, separate category indicators preserve those labels for exploration.

An hourly grid keeps the 11,976 missing clock labels explicit. Each eligible forecast needs an observed traffic count at the origin and a target count exactly one hour later. The model uses five traffic-history features and three calendar features. Inputs are the latest count, the count one hour before the origin, the counts at the target hour one day and one week earlier, the trailing three-hour mean, and the target hour, weekday, and month. The trailing mean requires three observed counts.

| Split | First target timestamp | Eligible pairs |
|---|---|---:|
| Training | 2012-10-02 10:00 | 26,590 |
| Validation | 2017-06-10 14:00 | 5,698 |
| Test | 2018-02-04 11:00 | 5,698 |

The file uses recorded local hour labels without UTC offsets. The forecast assumes that the traffic count for the origin hour is available when the request is sent.

## Reproduce the API example

Put the Colab notebook in `notebooks/` and the API files in `Traffic_Forecast_API/`. Copy your Colab export, `traffic_forecast.joblib`, beside `main.py`. The evaluated bundle was trained with **scikit-learn 1.6.1**. It records the model dependency versions and feature order. Follow the [API setup instructions](Traffic_Forecast_API/README.md) for a Colab smoke test or a local server.

The [sample request](Traffic_Forecast_API/example_request.json) issues a forecast at `2018-02-04T10:00:00`. The evaluated Colab model returned `2018-02-04T11:00:00` as the target and **3,523.54 vehicles** as the estimate.

## Dataset credit

John Hogue (2019), [Metro Interstate Traffic Volume](https://doi.org/10.24432/C5X60B), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

