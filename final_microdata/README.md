# Final microdata

Microdata behind the results of the paper: two neighbourhoods of Utrecht (Kanaleneiland and Oog in Al), 21,730 synthetic citizens, seven days, mode-choice thresholds taken from the survey averages, **without calibration**.

All citizens, households and cars are **synthetic**. No record corresponds to a real person. The buildings are those of OpenStreetMap.

> Provisional version. It may change until the paper is accepted.

## Check the paper yourself

```
pip install numpy pandas
python check_tables.py
```

The script uses only the files of this folder. It recomputes the result tables of the paper and compares them, number by number, with the printed values in `paper_tables/`. To check a single figure by hand, open `microdata/<district>/citizen_days.csv` in Excel: for example, the mean of `travel_time_min` for `archetype = child`, compared with 61.3 min in `inputs/survey_travel_time.csv`, gives the error of children in Table 4. For adults, first keep the rows with `in_survey_comparison = True` (more than 30 h of work per week, as in the survey).

## Where each result comes from

| Result | File |
|---|---|
| Table 1 | `inputs/mode_choice_thresholds.csv` (set `survey`) |
| Tables 4 and 5; Figures 10, 11, 12 and F.1 to F.3 | `microdata/<district>/citizen_days.csv` |
| Table 6 and Table I.1 | `calibration/repetitions_300.csv` |
| Tables 7 and 8 | `charging/ev_fleet.csv`, `ev_days.csv`, `optimised_delays.csv` |
| Figures 13 and 14 | `charging/cells_<district>.csv` (`uncontrolled_kwh_per_day` and `households` per 100 m cell) |
| Figure 15 | `charging/load_profiles_15min.csv` |
| Figure 16 | `charging/delay_grid.csv` |
| Table 9 (main results), Tables G.1 and G.2 | `sensitivity/thresholds_100_repetitions.csv` |
| Table H.1 | `sensitivity/charging_access.csv` |
| Table I.2 | `calibration/beta_child_profile.csv` |
| Appendix I, evaluation outside the calibration sample | `calibration/random_partitions.csv` |

Tables 4, 5, 7 and 8 are recomputed from the microdata. Tables 6, 9, G.1, G.2 and I.1 to I.2 are recomputed from the result of each repetition, and Table H.1 from the stored result of each scenario; repeating those runs requires the simulation code, which is not part of this folder.

The violin plots (Figures 10 to 12 and F.1 to F.3) use the values accumulated at 23:00, whereas `citizen_days.csv` covers the whole day. The means by group differ by less than 0.5 % in travel time, cost and emissions.

## Conventions

- `population_part` (`s01` to `s010`): the population of each district is simulated in ten parts. Identifiers such as `citizen_12` are repeated between parts, so an individual is identified by **`population_part` + identifier** within a district.
- Days: `Mo` to `Su`. Times are minutes from midnight (`arrival_min` = 510 is 08:30).
- Files ending in `.csv.zip` are ordinary CSV files, compressed because of their size. pandas and R read them directly.
- A few activities end after midnight (`arrival_min` or `departure_min` above 1440): they belong to the day on which they started. When a person arrives home after midnight, the `home_end` row keeps `departure_min` = 1440, earlier than the arrival; it has no effect on any result.
- `place` in `car_schedule` is where the car stands when its next trip starts, or where it is parked after the last one. It can therefore differ from the place where the driver is, and on days that combine mapped and `virtual_` places it can show the parking place of the following stop (about 0.3 % of the trips). Times, distances and energy are not affected.
- A car is parked at the home building, at the nearest car park or, if it is electric, at the nearest public charging station, so the place at the start of a day can differ from the place at the end of the previous one without any trip in between. The charging results use the 100 m cell of `ev_days.csv`, which is the cell of the home if the car is parked outside the grid of the district.
- `virtual_...` in a place means a destination without coordinates, generally outside the mapped area (the city of Utrecht). The errands that follow a virtual place on the same day are also virtual. Members of a shared household who study can have the same virtual place at different distances, because each keeps the distance drawn for it.
- `trip_distance_km` includes the walk to and from the car or the stop. Energy, cost and CO2 refer to the part made in the vehicle, `trip_in_vehicle_min` × `speed_km_min`.
- The public transport stops are incomplete at the southern edge of the city, so some trips include a long walk to the nearest one (more than 30 minutes on 3-4 % of the days). A few public transport trips have no ride, because the same stop is the nearest to both ends.
- Places are assigned by their OpenStreetMap category, without a limit of people per place.

## Columns

**`microdata/<district>/citizens.csv`**, one row per citizen: archetype, household, social class, home, place of work or study (`place_type` is `Home` for those who do not work or study outside, whose activity time and distance are then not used; `unknown` and `outside` mean a virtual place), `is_student`, `activity_hours_per_week`, `in_survey_comparison` (included in Table 4), `prob_staying_home` (1 if the citizen has no place of work or study outside the home), `can_drive`, `walk_speed_km_min`, `dist_work_or_study_m` and `dist_errands_m` (the distances drawn for each person, which the real distance to a mapped place only approximates).

**`households.csv`**: type, number of members, social class, home building and its `building_type`. Households are distributed evenly among the residential buildings, so the number per building does not reflect its real size. **`cars.csv`**: every private car, used or not, with its type (`petrol`, `electric`), average speed, energy use per kilometre, CO2 per kilometre and price of the energy per MJ.

**`citizen_days.csv`**, one row per citizen and day: `mode` (single mode of the day: `walk`, `public_transport`, `petrol_car` or `electric_car`; every citizen leaves home every day), `car_id`, `trips`, `distance_km`, `travel_time_min` (time between the end of an activity and the start of the next, the indicator of Tables 4 and 5), `walking_min`, `in_vehicle_min`, `cost_eur`, `co2_g`.

**`citizen_schedule.csv.zip`**, one row per activity: `activity` (`home_start`, `work_or_study`, `errand`, `home_end`), `place`, `arrival_min`, `departure_min`, and the trip made to reach it (`trip_...`).

**`car_schedule.csv.zip`**: the same for all private cars, with their driver. A car that is not used on a day has a single row without driver or activity. `cumulative_energy_kwh` accumulates during the day.

**`charging/ev_fleet.csv`**: battery capacity and initial state of charge of each electric car that is used during the week. **`ev_days.csv`**: departure from home, arrival at home, energy used and 100 m cell where it parks, per day. Charging power 3.7 kW, target 80 %. The week is simulated twice in succession and the results refer to the second one, from Monday to Sunday, so that a session delayed beyond Sunday midnight continues on Monday. **`optimised_delays.csv`**: mean and standard deviation of the delay (minutes) for each limit of skipped sessions.

**`cells_<district>.csv`**: one row per 100 m cell, with its households, the electric cars that park in it on some day (`n_ev`; a car can count in two cells) and its demand. **`inputs/saturday_work.csv`**: probability of working on Saturdays by social class.

**`calibration/`** and **`sensitivity/`**: one row per repetition and district. `time_<archetype>` is the mean daily travel time in minutes. In `thresholds_100_repetitions.csv`, `peak_reduction_pct_...` refers to the highest peak of the window and `weekday_peak_reduction_pct_...` to the highest weekday peak.

## Sources

Places and buildings: © OpenStreetMap contributors, ODbL. Survey and neighbourhood statistics: Statistics Netherlands (CBS), tables 84713ENG, 84755NED, 85618NED, 86089NED and 86254NED, data for 2023.
