# Learning log

What Sandil learned in each phase of the Virtual City Engine, in plain words.
Newest at the bottom. Design choices and their reasons are in `docs/decisions.md`.

---

## Phase 0 · Clean years and no peeking at the test year

**The idea in one line:** a test only means something if nothing from the test year was used to build or tune what you're testing.

**What I learned:**
- **Where a year starts depends on whose clock you use.**
  - Houston's 2024 runs from 06:00 UTC on 1 January 2024 to 06:00 UTC on 1 January 2025.
  - If you cut years at UTC midnight, "2024" starts with six hours of Houston's 31 December 2023.
- **Daylight saving doesn't change a year's length.**
  - The March day loses an hour (23 h) and the November day gains one (25 h).
  - Over a whole year they cancel, so three years are still 1,096 × 24 = 26,304 hours.
- **"Fitting" is wider than training a model.**
  - Any number computed from the data and then baked into the data is fitted: a scale constant, an average, a mix of shares, a correction factor.
  - If it is computed with test-year data inside, the test year has leaked into training, even if no ML model has seen 2024 yet.
- **Fit on train, apply everywhere.** The constant k = target ÷ (average of the shape over the train hours) is computed on 2022–23 and then multiplied into every hour, 2024 included.
  - That is how 2024 keeps its own real difference: it used 2.2 % less.
  - If k had been fitted on all three years, part of that difference would have been averaged away.
- **A loose test can hide a leak.**
  - The weather factor was 1.0166 with 2024 inside and 1.0069 without it.
  - The old 1 % check still passed, so a check's tolerance should fit what it checks: here the config is the same calculation, rounded.
- **A leap year has 8,784 hours.** "kWh per year" can mean average power × 8,760 (13,541 for 2024) or the year's real total (13,578). State which one you mean.

**Still to do:** answer the three Phase 0 questions, write `season_for`, and make the small change.
