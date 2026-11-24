"""The Virtual City Engine: makes Dream City behave like a real town.

It turns weather and time into what each part of the town uses and makes:
house tiles, rooftop solar, businesses. It is NOT the grid brain. The brain
(the future smart_grid.grid_brain) will be tested inside this city; the engine
never imports it.

Rules:
- Never imports Pygame (architecture rule 1 in CLAUDE.md).
- Dream City sits in Houston: site and time zone come from config/dream_city.yaml.
- Anything fitted from data is fitted on the training years (2022-2023) only.
"""
