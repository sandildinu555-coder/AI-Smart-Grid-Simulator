"""Pygame: draws the town. It only draws whatever state the city returns.

  city_view.py           draws the city in isometric view, lit for the time of day
  building_art.py        what each building type looks like (modelled on reference_city.png)
  painter.py             a small 3D drawing kit for the isometric city, lit by the sun and moon
  camera.py              the map's camera: pan and zoom
  sky_panel.py           the SKY panel in the top-left corner of the map, plus a compass
  isometric_math.py      isometric projection maths: tile grid <-> isometric pixels
  day_night_lighting.py  day and night: how bright each surface is, and the sky's colour
  weather_effects.py     moving weather on top of the city: cloud shadows, rain, snow, haze
  colours.py             the city view's shared colours

  reference_city.png     the picture the city's look is modelled on
"""
