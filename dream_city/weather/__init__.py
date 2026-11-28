"""The town's weather: live, generated and forecast. No Pygame.

  live_weather.py              how the town's weather changes from moment to moment (and the what-if values)
  weather_generator.py         new, realistic years of Houston weather (analog days, and the LSTM's wrapper)
  weather_lstm.py              the LSTM weather generator: an hour-by-hour weather sampler
  weather_quality_checks.py    judging generated weather: what a year must share with a real one
  weather_forecast_service.py  the weather service: day-ahead forecasts (the AI only ever sees these)
  train_weather_lstm.py        builds, judges and saves the weather generators

  trained_model/               the saved LSTM, weather_lstm.pt + .json (git-ignored)
  figures/                     the weather generators' pictures and scores
"""
