# How CogniCity works

This document explains what the model does, how, and why. It describes the code as it is, including its simplifications. For installation and first steps, see the [README](../README.md).

1. [The idea in one page](#1-the-idea-in-one-page)
2. [Architecture](#2-architecture)
3. [Input tables](#3-input-tables)
4. [Step 1: study area and buildings](#4-step-1-study-area-and-buildings)
5. [Step 2: synthetic population](#5-step-2-synthetic-population)
6. [Step 3: daily to-do list](#6-step-3-daily-to-do-list)
7. [Step 4: transport choice and schedules](#7-step-4-transport-choice-and-schedules)
8. [Step 5: hourly results and statistics](#8-step-5-hourly-results-and-statistics)
9. [Optional: switching to V2G](#9-optional-switching-to-v2g)
10. [Analysis scripts](#10-analysis-scripts)
11. [Randomness and repeatability](#11-randomness-and-repeatability)
12. [Speed, interruptions and errors](#12-speed-interruptions-and-errors)
13. [Files and columns](#13-files-and-columns)
14. [Assumptions and known behaviour](#14-assumptions-and-known-behaviour)
15. [Changing the model](#15-changing-the-model)

---

## 1. The idea in one page

CogniCity is an **agent-based model**: it does not estimate traffic directly. It creates people, gives each one a home, a family, a workplace and some errands, lets them travel, and adds up what they do.

```mermaid
flowchart TD
    A["Name of the district"] --> B["Step 1. Map<br/>boundary and buildings"]
    T["Input tables<br/>ages, families, cars, habits"] --> C
    B --> C["Step 2. Population<br/>citizens, families, cars"]
    C --> D["Step 3. To-do list<br/>what, where, when"]
    D --> E["Step 4. Transport<br/>mode, times, cost, energy"]
    E --> F["Step 5. Results<br/>per hour, and statistics"]
    E --> G["Analysis scripts<br/>figures, EV charging"]
    F --> G
    D -. "each day" .-> D
```

- Steps 1 and 2 are done **once per district** and saved. Later runs reuse them.
- Steps 3 and 4 are repeated **for each day** of the week.
- Step 5 is done once, at the end.

**Why agents and not averages.** Electric car charging depends on *when* and *where* each car stops. An average cannot tell that; a schedule for each person and each car can.

**Why archetypes.** The model is meant for districts without detailed local data. Each person belongs to one of five types, and each type has a mean and a standard deviation for every characteristic. These can be taken from public statistics and a small survey.

---

## 2. Architecture

### Layers

| Layer | Files | Responsibility |
|---|---|---|
| Program | `codes/CogniCity.py` | Options, questions to the user, order of the steps |
| Model | `study_area.py`, `osm_buildings.py`, `Documents_initialisation.py`, `Daily_schedule_definition.py`, `todo_list.py`, `vehicle_choice_model.py`, `wp3_model.py` | Steps 1 to 4 |
| Results | `results_clean.py`, `results_scenario.py` | Step 5 |
| Tools | `osm_server.py`, `tools_spatial.py`, `tools_stats.py`, `tools_parallel.py`, `tools_excel.py` | Shared by the rest. They know nothing about mobility, only about downloads, distances, random draws, processes and Excel |
| Analysis | `codes/subcodes/Tests/` | Figures and studies made from the results. The model never uses them |
| Checks | `tests/test_model.py` | Automatic tests, offline, with an imaginary town |

All the files of the model are in `codes/subcodes/`.

### Who calls whom

```mermaid
flowchart LR
    M["CogniCity()"] --> I["Documents_initialisation()"]
    I --> SA["study_area<br/>find_study_area"]
    I --> OB["osm_buildings<br/>download_buildings"]
    SA --> OS["osm_server<br/>ask"]
    OB --> OS
    M --> DS["Daily_schedule_definition()"]
    DS --> TL["todo_list<br/>todolist_family_creation"]
    DS --> VC["vehicle_choice_model()"]
    VC -. "only with --v2g" .-> W["wp3_model<br/>WP3Model"]
    TL --> PF["tools_parallel<br/>run_by_family"]
    VC --> PF
    M --> RC["results_clean"]
    M --> RS["results_scenario"]
```

### Design decisions

| Decision | Reason |
|---|---|
| **The family is the unit of work.** Each family is simulated on its own | The only thing that people compete for is the family car, so families do not affect each other. This makes it possible to use several processes |
| **Plain dictionaries inside the loops**, tables only at the end | Adding rows to a table copies it whole every time. With thousands of trips this is thousands of times slower |
| **Search structures built once** (`BuildingIndex`, `ArchetypeSampler`) | A large city has over 100,000 buildings. Going through them for every question would dominate the running time |
| **Input in Excel**, internal data in Parquet | The tables are edited by people. The population is read by the program, and Parquet is faster and keeps the types |
| **Everything is saved as soon as it is ready**: downloads, population, each day | A stopped run continues where it was |
| **The model never asks or opens windows** | It can run on a server. Only `CogniCity.py` asks questions, and all of them before the work starts |
| **No district is written in the code of the program** | Any district works the same way. The exception is explained in [section 14](#14-assumptions-and-known-behaviour) |

---

## 3. Input tables

They are in `data/<area>/archetypes/`. If the district has none, the program offers to copy those of the **base case**, Kanaleneiland (Utrecht), from `system/base_case/`. It never does so without permission, and every run lists which tables are still those of the base case.

### How the columns work

Most characteristics have up to four columns: `_mu` (mean), `_sigma` (standard deviation), `_min` and `_max`. A value is drawn from a normal distribution and limited to the minimum and maximum. If the limits are missing, they are 0 and infinity.

When the population and the opening hours are created, a characteristic **without** standard deviation follows another rule: a mean between 0 and 1 is a probability (the result is yes or no), and any other number is used as it is. For example, `homestay_mu = 0.34` means that 34 % of the people stay at home, not that everyone stays 0.34.

After the draw, names ending in `_type`, `_amount` and `_fixed` are rounded to whole numbers, and those ending in `_time` to multiples of 30 minutes.

Rows with `inactive` in the column `state` are ignored.

### The tables

| Table | One row per | Used for |
|---|---|---|
| `pop_archetypes_citizen` | type of person | How many there are (`presence`), habits, walking speed, distances |
| `pop_archetypes_family` | type of family | How many there are, and members of each type |
| `stats_synpop` | family type and person type | Details of the members marked with `*` in the previous table |
| `stats_class` | type of family | Weights of the three social classes |
| `stats_trans` | family type and car type | Number of cars and share of electric ones |
| `pop_archetypes_transport` | type of vehicle | Speed, price, energy, emissions, and where it parks |
| `pop_archetypes_building` | type of building | Opening hours |
| `v2g_behaviour` | coefficient | Only for the V2G module |

`presence` is only a proportion: the numbers do not have to add up to the population of the simulation.

**Characteristics of the people**

| Column | Meaning | Unit |
|---|---|---|
| `independent_type` | 1 = can use the family car; 0 = only walks or takes public transport | yes/no |
| `WoS_fixed` | 1 = studies; 0 = works | yes/no |
| `WoS_time` | Duration of the working or school day | min |
| `homestay` | Probability of not going out to work or study | 0 to 1 |
| `Dutties_amount`, `Dutties_time` | Errands per day, and duration of each | number, min |
| `walk_speed` | Walking speed | km/min |
| `dist_wos`, `dist_poi` | Distance to work or study, and to errands, **along the streets** | m |

**Characteristics of the vehicles**

| Column | Meaning | Unit |
|---|---|---|
| `v` | Speed | km/min |
| `price` | Price of the energy, or of the ticket in public transport | €/MJ, or € per trip |
| `mjkm` | Energy per kilometre | MJ/km |
| `CO2km` | Emissions per kilometre | g/km |
| `P1`, `P2` | 1 = it is taken, or left, at a car park or stop | yes/no |
| `P1s`, `P2s` | Type of building where it is taken, or left | |

`map`, `fuelkm`, `Emin` and `SoC` are read but do not influence the simulation.

### Other files

- `Class matrix for ESeC 2008 rev.xlsx`: which OpenStreetMap tags belong to each type of building. A district can have its own copy in `data/<area>/`; otherwise that of the base case is used.
- `system/system_management.xlsx`: which half days are worked (`Fr_afternoon`, `Sa_morning`...). It applies to all districts.

---

## 4. Step 1: study area and buildings

Files: `study_area.py`, `osm_buildings.py`, `osm_server.py`, and the functions `load_or_find_area`, `load_or_download_buildings` and `Geodata_initialization` of `Documents_initialisation.py`.

### 4.1 The boundary

1. The name is searched in Nominatim, the search service of OpenStreetMap.
2. Results that are not places or administrative areas are discarded: a railway station can have the same name as the district.
3. The first result with a polygon is the district. If other municipalities have a place with that name, the program says so.
4. If there is no polygon, the user can give a file (`--boundary`) or a circle (`--radius`).
5. Areas over 1,000 km² are rejected, because they are not districts.

### 4.2 The surroundings

People work and shop outside their district, so more than the district is needed. The program downloads the **municipality** that contains it, up to **15 km** from the district. If its boundary is not in OpenStreetMap, everything up to 10 km is used.

### 4.3 The buildings

1. The class matrix is turned into a list of OpenStreetMap tags, and they are requested one key at a time (`building`, `shop`, `amenity`...).
2. Elements whose centre is more than 0.5 km outside the area are dropped. A bay that touches the city, for example, has its centre at sea.
3. Each element gets one row **per use**. A bakery is a place of work and also a place for errands.
4. In many cities most homes are only marked as `building=yes`. If, inside the district, there are more of these than buildings marked as homes, those of at least 40 m² with no other use are treated as homes.
5. Each building gets its opening hours, drawn from its type and rounded to 30 minutes.
6. Optionally, each building gets its nearest node of the electrical grid, if `maps/electric_system.xlsx` exists. No result depends on it.

| Type | Meaning |
|---|---|
| `Home` | Homes |
| `study` | Schools and universities |
| `Salariat`, `Intermediate`, `Working` | Workplaces of each social class |
| `work` | All workplaces and schools. It gives their opening hours |
| `Dutties` | Errands: shops, services |
| `public_transportation`, `private_transportation`, `charging_station` | Stops, car parks and chargers |
| `Entertainment` | Classified, but not used by the simulation |

The charging stations are also saved in `maps/new_POIs/charging_station.xlsx`. **That file can be edited**, and the program reads it in every run: electric cars park at the nearest one, so this is how to test new chargers. `share_mob_hubs.xlsx`, next to it, does the same for the carsharing points of the V2G module.

### 4.4 Asking the servers

The public Overpass servers are free and often overloaded. `osm_server.ask` tries two of them, waits and tries again for about an hour. Every answer is saved on arrival, so a second attempt only asks for what is missing. Answers that a server cut short are rejected: otherwise a city could silently lose half its buildings. The temporary files are deleted when the map is complete.

---

## 5. Step 2: synthetic population

File: `Documents_initialisation.py`. It is skipped if the population already exists.

### 5.1 How many people of each type

The population is divided in proportion to `presence` and rounded. Because of the rounding, the total can differ by one or two people.

### 5.2 Families (`FamilyBuilder`)

In each round:

1. Family types that need people who have run out are removed.
2. The type that is furthest below its target share is chosen.
3. One family of that type is created, and its members are taken from the people left.

A number in the table is an exact number of members. A `*` takes the mean of `stats_synpop`, or its minimum if there are not enough people. In one-person households (`f_arch_0`), the `*` marks who can live alone.

**Why this way.** It keeps the shares close to the targets at every moment, and it uses exactly the people that exist. The price is that when children run out, the adults that remain can only live alone or in couples. See [section 14](#14-assumptions-and-known-behaviour).

### 5.3 Social class, home and cars

- **Class:** drawn for each family with the weights of `stats_class`. It decides where its members can work.
- **Home:** the homes strictly inside the district are shuffled and handed out in order. When they run out, the list starts again, so the families are spread evenly over the buildings. The size of the building is not considered.
- **Cars:** the number is drawn from a normal distribution limited to `[min, max]` with the values of `PC_petrol`, **and rounded**. Then each car is electric with the probability given by the mean of `PC_electric`.

### 5.4 Work or study

Each person gets their characteristics and one permanent place of work or study (`WoS`):

- With the probability `homestay`, it is their own home: they do not go out to work.
- Students (`WoS_fixed = 1`) go to a building of type `study`. **The students of a family share it.**
- The others go to a workplace of their social class.
- If no building fits the distance, the place is **virtual**: it is outside the map. There is no limit of people per building.

### 5.5 Choosing a place at the right distance (`pick_in_ring`)

This method is used for workplaces and for errands. It answers: *which building is at about the distance that this person usually travels?*

1. The person has their own distance, drawn once. It is divided by 1.293 to get a straight line.
2. The distances of their type are described with a lognormal distribution. The distance of the person falls in one of its standard deviation bands, and that band is a **ring** around the starting point.
3. A random point is drawn inside the ring.
4. The nearest building to that point that is also inside the ring is chosen.
5. If the ring has no building, the place is virtual.

**Why a ring and a random point.** Choosing the nearest building would send everyone next door, and choosing any building would ignore the distances of the survey. The ring keeps the distances, and the random point spreads people in all directions. Areas with more buildings receive more people. Lognormal, because distances cannot be negative and long ones are less common.

**Virtual places** have no coordinates, but their trips are still counted, with the usual distance of the person (`dist_wos` or `dist_poi`). Therefore people who leave the map still use time, energy and money.

---

## 6. Step 3: daily to-do list

File: `todo_list.py`. The result is what each person wants to do in the day, before thinking about transport.

### 6.1 Does this person work today?

| Day | Rule |
|---|---|
| Monday to Thursday | Everyone, except those whose `WoS` is their home |
| Friday | The same, for half the time |
| Saturday | Half the time. Nobody of the class `Salariat`, and nobody whose workplace is an office |
| Sunday | Nobody |

The half days come from `system_management.xlsx`. The rules are the same for work and for study, so in this version some children also go to school on Saturday morning.

### 6.2 Errands

The number and duration are drawn each day. Each errand is searched with `pick_in_ring` **from the previous place**, not from home: people do their errands on the way. The current place cannot be chosen again.

After a virtual place, the following errands are virtual too, because there are no coordinates to search from.

### 6.3 Order of the day

```
Home_out  ->  WoS (if they work today)  ->  errands  ->  Home_in
trip 0        trip 1                        trip 2       trip 3
```

At this point the model does not check whether the plan is possible: closing times and transport are not considered.

---

## 7. Step 4: transport choice and schedules

File: `vehicle_choice_model.py`. `process_family` does the following for each family and day:

```mermaid
flowchart TD
    A["Members in random order"] --> B["Vehicles available:<br/>walk, public transport,<br/>free family cars"]
    B --> C["Every trip is evaluated<br/>with every vehicle"]
    C --> D["Average distance -><br/>probability of each mode"]
    D --> E["One mode for the whole day"]
    E --> F["Schedule of the person"]
    F --> G["Schedule of the vehicle"]
    G --> H["If it was a car, it is no longer<br/>available for the next member"]
    H --> B
```

The order is random so that the car does not always go to the same person. A car taken by one member is away all day. Cars that nobody takes appear in the results parked at home.

### 7.1 Evaluating a trip (`TripCalculator`)

A trip with a vehicle has three legs: walk to the car park or stop, travel, and walk to the destination. The nearest one to each end is used. Trips to or from a virtual place have a single leg.

| Result | Formula |
|---|---|
| Distance of a leg | straight line × **1.293** |
| Walking time | km / `walk_speed` |
| Travel time | km / `v` |
| Energy (`mjkm`) | `mjkm` of the vehicle × km |
| Emissions | `CO2km` × km |
| Cost of a car | `price` × energy |
| Cost of public transport | fixed price of the ticket |

**Why 1.293.** Calculating real routes needs the street network and is much slower. This factor is the average relation between street distance and straight line. There is no traffic, and waiting for public transport is not modelled: `wait_time` is always 0, and so is `benefits`.

### 7.2 Choosing the mode

The choice depends on the average distance of the trips of the day, *d*, and on three thresholds:

| Distance | Walk | Public transport | Car |
|---|---|---|---|
| up to D1 | 100 % | 0 | 0 |
| D1 to D2 | from 100 % down to 0 | from 0 up to 100 % | 0 |
| D2 to D3 | 0 | from 100 % down to 0 | from 0 up to 100 % |
| over D3 | 0 | 0 | 100 % |

Thresholds in km:

| Type of person | D1 | D2 | D3 |
|---|---|---|---|
| Adult man (`c_arch_0`) | 1.893 | 6.323 | 21.313 |
| Adult woman (`c_arch_1`) | 1.750 | 4.688 | 13.938 |
| Child (`c_arch_2`) | 1.255 | 5.995 | none |
| Elderly (`c_arch_3`) | 1.965 | 2.730 | 15.480 |
| Youth (`c_arch_4`) | 1.345 | 9.410 | 18.865 |
| Any other type | 1.650 | 8.480 | 17.460 |

Whoever should drive but cannot, because there is no free car or they are not independent, takes public transport. That is always the case of children.

**Why one mode for the whole day.** Someone who drives to work has to bring the car back. **Why distance.** It is the variable that small surveys always include, and three numbers per type of person can be adjusted with few data. Price and time are results, not reasons for the choice. The exception is the V2G module.

### 7.3 Schedule of the person

- They leave home just in time to arrive when the first place opens.
- They stay in each place the time they need, and then go to the next one.
- They come back home after the last activity and stay until midnight.

Each row has the trip that **led to** that place: its time, cost, energy and emissions.

### 7.4 Schedule of the vehicle

It is that of its driver, with two differences: consecutive stays in the same place are merged, and the location is where the vehicle is **parked**, not where the person is. `TEA [kWh]` is the energy used so far that day. The charging studies start from it.

---

## 8. Step 5: hourly results and statistics

- **`results_clean.py`** converts the schedules into 24 rows per day: where is each person or car at 00:00, 01:00...? Time, cost, energy and emissions are accumulated during the day. **The daily total is therefore the last row, not the sum.** While someone is travelling at the exact hour there is no row.
- **`results_scenario.py`** takes that last row and calculates the mean, standard deviation, percentiles and sum of the daily totals: for everybody, and by type of person, type of family and social class. Cars that were not used are not included.

Activities that end after midnight are not included in the hourly tables. With the base case this does not happen.

---

## 9. Optional: switching to V2G

File: `wp3_model.py`. It is activated with `--v2g`. V2G (vehicle-to-grid) means that the car can return energy to the grid while it is parked.

For each independent person, after choosing how to travel, the model asks **two questions**:

1. **Would they switch?** The options are to keep the current transport, a shared electric car with V2G, or a private electric car with V2G. The last one is only offered if the family has an electric car available other than the current one.
2. **Would they plug it in?** Only for those who switch.

Both use discrete choice models (logit). Each option gets a score that adds up cost, travel time, walking time, age, income, children and current transport, each multiplied by its coefficient. A higher score means a higher probability, and the answer is drawn. The coefficients are in `v2g_behaviour.xlsx`.

Details:

- The shared car costs its energy plus €2.41 for each full hour, or part of it, of the first trip.
- The first trip of the day represents the whole day.
- Three values of the second question are the same for everyone: guaranteed battery 50, charge 70 % and one discharge cycle.
- The specific constants exist for people who currently use public transport, a petrol car or an electric car. Nobody rides a bicycle in the model, and there is no constant for those who walk.
- Without `--v2g`, the column `plugged` has no meaning.

---

## 10. Analysis scripts

They are in `codes/subcodes/Tests/`, work with any district and save figures and tables in `results/figures/`. `common.py` has what they share: options, colours, reading of results and maps. If a population was simulated in parts, in subfolders, the parts are added up.

| Script | Method |
|---|---|
| `mode_share.py` | Mode of the first trip of each person and day |
| `activity_by_hour.py` | Share of each hour spent in each activity |
| `travel_violins.py` | Distribution of the daily totals |
| `study_area_map.py` | Buildings, and where the inhabitants work or study |
| `hourly_map.py` | Interactive map. It shows up to 3,000 people |
| `energy_map.py` | Energy of the electric cars, in the 100 m cell where they are parked at the end of the day |
| `compare_results.py` | Change in the means between two simulations |
| `replications.py` | Repeats the simulation with other seeds and the same population |
| `electrical_grid_map.py` | Area closest to each node of the grid |

### The two charging studies

`charging_optimization.py` and `charging_home_vs_work.py` need the whole week. They follow the battery of each electric car **minute by minute**. The model gives the energy used, the arrival and the departure. The scripts assume the rest:

| Assumption | Value |
|---|---|
| Charging power | 3.7 kW, constant (`--power` changes it, only in `charging_optimization.py`) |
| Battery | Normal(60, 10) kWh, between 30 and 100 |
| Charge at the beginning of the week | Between 50 % and 80 % |
| Target | 80 % |
| Warm-up | Monday and Tuesday are simulated but not measured |

- **`charging_optimization.py`**: what happens if the cars do not all start charging when they arrive? Each one waits a random time, normal(μ, σ), except those below 50 %, which start at once. An evolutionary algorithm (differential evolution) looks for the μ and σ that give the lowest peak: without limits, and with at most 3 % or 1 % of the charges missed. The result is checked with 20 other seeds.
- **`charging_home_vs_work.py`**: how much should be charged at work? It compares charging only at home, as much as possible at work, and the best mix by time of arrival at work. Only workplaces inside the district count. Half of the energy of the day is assumed to be used before arriving at work.

Both calculate **demand**, not the state of the grid: there are no voltages, cables or transformers.

**Why 100 m cells.** They give the detail needed to plan chargers without pointing to a building. In Europe they match the official statistical grid (EPSG:3035), so they can be crossed with other data.

---

## 11. Randomness and repeatability

With `--seed`, the same command gives the same result.

- Every family starts each day with its own seed, made from the general seed, the day and the name of the family. So the result **does not depend on the number of processes** or on which one finishes first.
- The population and the opening hours use the general seed and the name of the district.
- An existing population is **not** created again: changing the seed only changes the days. This is useful to separate both effects, and it is what `replications.py` does.
- Adding or removing a random draw in the code changes all later results, even if the logic is the same.
- To repeat a result exactly, the map must be the same too. OpenStreetMap changes every day: keep the folder `data/<area>/`.

---

## 12. Speed, interruptions and errors

- **Processes.** With fewer than 5,000 families, one process is used: starting more costs more than it saves. Above that, all the processors except one. `--jobs` decides otherwise.
- **Interruptions.** Each finished day is saved in a `.pkl` file, which is deleted at the end. The next run only calculates the missing days. If you change tables, days or seed after an interruption, delete those files first.
- **Existing results are not calculated again.** Delete them or choose another `--results-folder`.
- **Long tables.** Excel admits 1,048,576 rows per sheet. Longer tables continue in the sheets `..._part2`, `..._part3`. `tools_excel.read_table` joins them again.
- **Errors.** `StudyAreaError` is for problems that the user can solve, and its message says how. In step 3 a family that fails is reported and skipped. In step 4 it stops the program.

**What to delete after a change**

| You changed | Delete in `data/<area>/population/` |
|---|---|
| Ages, families, cars, distances, habits | `pop_*.parquet`, except `pop_building` |
| Opening hours or the class matrix | All of them. The map is downloaded again |
| Charging stations or carsharing points | Nothing: they are read in every run |

In all cases, delete the old results too, or use another `--results-folder`.

---

## 13. Files and columns

```
data/<area>/
├── archetypes/               input tables (edit these)
├── maps/
│   ├── area.geojson          district and surroundings
│   └── new_POIs/             charging stations and carsharing points (editable)
└── population/
    ├── pop_building.parquet  one row per building and use
    ├── pop_citizen.parquet   one row per person
    ├── pop_family.parquet    one row per family
    ├── pop_transport.parquet one row per vehicle
    └── pop_distribution.parquet   people left without a family

results/<area>/
├── <area>_todolist.xlsx
├── <area>_schedule_citizen.xlsx
├── <area>_schedule_vehicle.xlsx
├── <area>_schedule_citizen_quantified_24.xlsx
├── <area>_schedule_vehicle_quantified_24.xlsx
└── <area>_daily_total_stats_inferred_24.xlsx
```

With `--scenario NAME`, the folders are `data/NAME/<area>/` and `results/NAME/`.

**Columns of the schedules**

| Column | Meaning |
|---|---|
| `agent` | Person, or vehicle in the vehicle schedule |
| `user` | Person who uses the vehicle. Empty if it was not used |
| `day` | `Mo` to `Su` |
| `todo` | `Home_out`, `WoS`, `Dutties` or `Home_in` |
| `osm_id` | Building: the letter is the type of OpenStreetMap element, the number its identifier. `virtual_...` is outside the map |
| `in`, `out` | Arrival and departure, in minutes from midnight |
| `opening`, `closing` | Opening hours of the place, in minutes |
| `time2spend` | Planned duration, in minutes |
| `dist` | Straight-line distance planned in step 3, in metres |
| `dist_real` | Distance travelled to get there, in **kilometres** |
| `walk_time`, `travel_time` | Minutes walking and in the vehicle |
| `cost`, `emissions` | €, and grams of CO2 |
| `mjkm` | Energy of the trip, in MJ (despite its name, not per km) |
| `TEA [MJ]`, `TEA [kWh]` | Energy used by the vehicle so far that day |
| `node` | Nearest node of the electrical grid, or `unknown` |
| `wait_time`, `benefits` | Reserved: always 0 |

Some names have spelling mistakes (`Dutties`, `ubication`). They are kept because saved data and scripts depend on them.

---

## 14. Assumptions and known behaviour

Know these before interpreting results.

**People**

- **More one-person households than in the table.** In Kanaleneiland, 71 % instead of 54 %. The tables of ages and of families cannot both be met: young people never live with their parents and there are no families with one child. See *Future work* in the README.
- **The number of cars is rounded.** Families have 0 or 1 cars in the base case, because the maximum is 1. As the number is drawn and then rounded, the mean of the table is **not** the share of families with a car:

  | Mean in the table | Families with a car |
  |---|---|
  | 0.44 | 28 % |
  | 0.49 | 46 % |
  | 0.55 | 69 % |
  | 0.61 | 86 % |
  | 0.70 or more | 97 % or more |

  With the family shares of the table, the errors almost cancel out (0.51 cars per family instead of 0.52). With the families that are actually created, there are more people living alone and the average falls to 0.42.
- **Errands hardly vary.** The standard deviations of the base case are so small that, after rounding, practically everyone of the same type does the same number each day: three for adult women, two for the rest.
- **Nobody accompanies anybody.** Children travel alone, on foot or by public transport.

**Trips**

- Distances are straight lines with a factor. There is no traffic, no waiting, and no bicycles.
- The mode depends only on the type of person, the distance and whether there is a free car.
- Closing times do not stop anyone: they are saved, but the schedule does not check them.
- Nobody does errands before work.
- Schools use the opening hours of `work`, not those of `study`.

**Map**

- Only the municipality is downloaded. In small ones, most destinations are virtual. Virtual trips have distance, energy and cost, but no location.
- The quality of the result depends on that of OpenStreetMap in the area.

**Code**

- `vehicle_choice_model.py` keeps specific thresholds for two districts studied in the past, `Aradas` and `Annelinn`. If your district has exactly one of those names, they are used instead of those of [section 7.2](#72-choosing-the-mode).

**Transfer to other places.** Habits, cars, distances and thresholds of the base case are Dutch. A map of another country with those tables shows how the model works, not how that country moves.

---

## 15. Changing the model

| To change | Go to |
|---|---|
| Ages, families, cars, prices, habits | The input tables. No code is needed |
| Chargers | `maps/new_POIs/charging_station.xlsx` |
| Working days | `system/system_management.xlsx`, and `DayRules` in `todo_list.py` |
| Which tags are homes, shops... | The class matrix |
| How far the map reaches | `MAX_DISTANCE_KM` and `find_surroundings` in `study_area.py` |
| Thresholds of the transport choice | `ARCHETYPE_THRESHOLDS` in `vehicle_choice_model.py` |
| The rule of the choice itself | `mode_probabilities` and `choose_vehicle` |
| How distances are measured | `TripCalculator.km` and `ROUTE_FACTOR` |
| How places are chosen | `pick_in_ring` in `tools_spatial.py` |
| Charging assumptions | The constants at the beginning of each charging script |

To add a **type of person**, add a row to `pop_archetypes_citizen`, a column to `pop_archetypes_family`, its details in `stats_synpop`, and its thresholds. To add a **type of vehicle** that families can own, `generate_private_vehicles` has to be changed too: it only knows petrol and electric cars.

Before and after any change:

```bash
python -m unittest discover tests
```

The tests take less than a minute, do not need the internet and use an imaginary town. They check, among other things, that the same seed gives the same result with any number of processes, that distances are right, and that the servers are handled well when they fail. If a change should not alter the results, compare two runs with the same seed.
