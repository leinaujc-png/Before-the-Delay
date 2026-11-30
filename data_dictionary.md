# Data dictionary

The collection notebook outputs `ORD_project/ORD_Flight_Delays_2024_2025.csv` (master table) and `ORD_project/ORD_model_data.csv` (modeling subset).

| Field | Meaning / unit | Role |
|---|---|---|
| FlightDate | Flight date | Split/audit |
| Year, Quarter, DayofMonth | Calendar fields | Audit |
| Month | Month 1–12 | Predictor (categorical) |
| DayOfWeek | Monday 1–Sunday 7 | Predictor (categorical) |
| Reporting_Airline | Reporting carrier code | Predictor |
| Flight_Number_Reporting_Airline | Flight number | Audit |
| Origin | Origin airport (ORD) | Filter |
| Dest | Destination airport | Predictor |
| DestCityName, DestState | Destination location | Audit |
| CRSDepTime, CRSArrTime | Scheduled local time (HHMM) | Audit / feature source |
| scheduled_departure_hour | Local scheduled hour 0–23 | Predictor |
| CRSElapsedTime | Scheduled duration, minutes | Predictor |
| Distance | Miles | Predictor |
| ArrDelay | Actual arrival delay, minutes | Label only |
| ArrDel15 | BTS delay indicator | Label cross-check |
| Cancelled, Diverted | Status indicators | Exclusion filters |
| forecast_hour_utc | Weather join hour in UTC | Audit |
| temperature_2m | Forecast °C | Predictor |
| precipitation | Forecast mm | Predictor |
| wind_speed_10m | Forecast km/h | Predictor |
| wind_gusts_10m | Forecast km/h | Predictor |
| weather_code | Forecast WMO code | Predictor (categorical) |
| relative_humidity_2m | Forecast % | Optional |
| rain | Forecast mm | Optional |
| snowfall | Forecast cm | Optional |
| cloud_cover | Forecast % | Optional |
| wind_direction_10m | Forecast degrees | Optional |
| pressure_msl | Forecast hPa | Optional |
| weather_match | Merge status | Audit |
| Delayed | 1 if actual arrival delay >= 15 minutes, otherwise 0 | Target |
| split | train, validation, test | Split only |

Weather values correspond to `_previous_day1` API variables. Optional weather fields are collected by the original notebook but not used in the primary models. Verify archive coverage and API units before reporting. Actual delays, taxi times and delay causes are never predictors.
