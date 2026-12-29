# Input data: what to fill in and how

This guide explains every file that the model reads, so that it can be applied to another district. The values used in the paper are in `data/s01` to `data/s010`: the population of each district is simulated in ten parts, whose input workbooks are identical.

This file and the templates in `data/base_scenario/archetypes/` are written by `codes/input_guide.py`. Each template has two sheets: the values of Kanaleneiland as an example, and `Guide`, with the explanations below.

## How the values are written

| Ending | Meaning |
|---|---|
| `_mu` | Mean value. If the column has no `_sigma` and is a probability (0 to 1), it is the share of people for whom it is true. |
| `_sigma` | Standard deviation: how much the value varies from one person, vehicle or building to another. |
| `_min`, `_max` | Lowest and highest value allowed. |

- Decimals are ordinary numbers in Excel cells. Do not write units, `%` signs or text in numeric cells.
- Probabilities go from 0 to 1. Only `stats_class.xlsx` uses percentages.
- Do not rename columns, sheets or files. The model reads the first sheet of each workbook.
- `WoS` means *work or study*. `Dutties` means *duties*: errands and any activity other than work or study. The spelling is kept because the code uses it.
- "Source" is the one used for Utrecht. Any equivalent statistic of the new area can be used.

## Where the files go

```
data/<scenario>/<district>/
    archetypes/     the seven workbooks explained below
    Class matrix for ESeC 2008 rev.xlsx
    archetypes/v2g_behaviour.xlsx   only for the optional vehicle-to-grid module, not used in the paper
    maps/           created by the model (street maps, charging stations)
    population/     created by the model (people, households, vehicles, buildings)
system/             values common to all districts
```

`<scenario>` is any name. If `population/` already contains a population, the model uses it: **changing a workbook does not change an existing population.** To generate a new one, use a new scenario or empty that folder. The exceptions are the errands (`Dutties_...`), the opening hours of places outside the map and the columns `P1` to `P2s` of the vehicles, which are read in each run.

## pop_archetypes_citizen.xlsx: citizens

Who lives in the district and how each type of person behaves. Five types are used: adult man, adult woman, child, elderly person and youth.

One row per type of person.

| Column | Unit or type | Meaning | Source used in Utrecht |
|---|---|---|---|
| `name` | code | Code of the row. Other files refer to it, so it must be written in the same way everywhere. |  |
| `description` | text | Readable name of the type. |  |
| `presence` | number of people | Residents of the district of this type. Only the proportions matter: the size of the simulated population is set when the model is run. | Population by age and sex, AllCharts (CBS data) |
| `state` | `active` or `inactive` | Rows marked `inactive` are ignored. |  |
| `independent_type_mu` | probability, 0 to 1 | Share of these people who can drive. Drawn once per person. People who cannot drive walk or use public transport. | Driving licences by age and sex, CBS |
| `WoS_fixed_mu` | probability, 0 to 1 | Share of these people who study. They go to a place of type `study`, from Monday to Friday, and never on Saturdays. Drawn once per person. | 1 for children, 0 for adults and the elderly, 0.71 for youth |
| `WoS_time_mu`, `WoS_time_sigma`, `WoS_time_min`, `WoS_time_max` | minutes per day | Time spent at work or in education. `_mu` is the mean and `_sigma` the standard deviation of a normal distribution; values outside `_min` and `_max` are moved to the nearest limit. The result is rounded to half an hour. When the mean is equal to the maximum, as here, the simulated mean is lower than `_mu`. Drawn once per person. | Harmonised European Time Use Survey (Belgium), Eurostat |
| `homestay_mu` | probability, 0 to 1 | Share of these people without a place of work outside the home, that is, 1 minus the share in employment. Drawn once per person, for the whole week. It is not teleworking. It does not apply to those who study. | Labour participation by neighbourhood, sex and age, CBS 86089NED (`system/employment.csv`) |
| `Dutties_amount_mu` | errands per day | Mean number of errands per person and day (shopping, visits, leisure...). It can have decimals. Each day, every person makes the whole part and has a probability equal to the decimals of making one more: with 2.58, 3 errands on 58 % of the days and 2 on the rest. | Trips by purpose, ODiN, CBS 84713ENG |
| `Dutties_time_mu`, `Dutties_time_sigma`, `Dutties_time_min`, `Dutties_time_max` | minutes per errand | Duration of each errand. `_mu` is the mean and `_sigma` the standard deviation of a normal distribution; values outside `_min` and `_max` are moved to the nearest limit. Drawn once per person and day. | Harmonised European Time Use Survey (Belgium), Eurostat |
| `walk_speed_mu`, `walk_speed_sigma`, `walk_speed_min`, `walk_speed_max` | km per minute | Walking speed (0.075 km/min = 4.5 km/h). `_mu` is the mean and `_sigma` the standard deviation of a normal distribution; values outside `_min` and `_max` are moved to the nearest limit. Drawn once per person. | Published walking speeds by age |
| `dist_wos_mu`, `dist_wos_sigma` | metres, by road | Distance from home to the place of work or study, one way. `_sigma` is the spread used to choose the place. The value of each person is drawn once from a normal distribution. | ODiN, CBS 84713ENG; for everybody except children, half of the mean distance per commuting trip (Appendix C of the paper) |
| `dist_poi_mu`, `dist_poi_sigma` | metres, by road | Distance to each errand, measured from the previous place. Same rules as `dist_wos`. | ODiN, CBS 84713ENG |

## pop_archetypes_family.xlsx: households

Which types of household exist and who can form them. The number of people of each type (previous file) is respected; the number of households of each type is a target and is only approximate. **The columns must keep this order: the citizen types start in the fifth column.** `f_arch_0` must be the single-person household.

One row per type of household.

| Column | Unit or type | Meaning | Source used in Utrecht |
|---|---|---|---|
| `name` | code | Code of the row. Other files refer to it, so it must be written in the same way everywhere. |  |
| `description` | text | Readable name of the type. |  |
| `presence` | number of households | Target number of households of this type. Only the proportions matter. | Local household statistics and OECD Family Database; an estimate |
| `state` | `active` or `inactive` | Rows marked `inactive` are ignored. |  |
| `c_arch_0 ... c_arch_4` | number, `*` or empty | Members of each citizen type. A number: exactly that many. Empty: this type cannot be a member. `*`: the number is given in `stats_synpop.xlsx`. In the single-person household, `*` marks who can live alone. | Definitions of the UN Statistics Division |

## pop_archetypes_transport.xlsx: vehicles

Characteristics of the means of transport. The current model uses `walk`, `PC_petrol`, `PC_electric` and `UB_diesel` (bus). `CS_electric` (shared electric car) is used only by the optional vehicle-to-grid module.

One row per type of vehicle.

| Column | Unit or type | Meaning | Source used in Utrecht |
|---|---|---|---|
| `name` | code | Code of the row. Other files refer to it, so it must be written in the same way everywhere. |  |
| `state` | `active` or `inactive` | Rows marked `inactive` are ignored. |  |
| `map` | `walk` or `drive` | Street network that is downloaded for this vehicle. |  |
| `P1`, `P2` | 0 or 1 | 1 if the person has to walk to the vehicle at the origin (P1) and from it at the destination (P2); 0 if not. |  |
| `P1s`, `P2s` | type of place | Where the vehicle is taken (P1s) and left (P2s): `private_transportation` (parking), `public_transportation` (stop) or `charging_station`. Empty if P1 or P2 is 0. |  |
| `v_mu`, `v_sigma` | km per minute | Speed (0.667 km/min = 40 km/h). For walking, the speed of each person is used instead. | Assumption |
| `price_mu`, `price_sigma` | euro per MJ (cars), euro per trip (bus) | Cars: price of the energy consumed (1 kWh = 3.6 MJ, so 0.066 euro/MJ = 0.24 euro/kWh). Bus: fixed price per trip. | Energy prices and monthly ticket |
| `mjkm_mu`, `mjkm_sigma`, `mjkm_min`, `mjkm_max` | MJ per km | Energy used per kilometre. For the electric car it determines the charging demand (0.827 MJ/km = 0.23 kWh/km). `_mu` is the mean and `_sigma` the standard deviation of a normal distribution; values outside `_min` and `_max` are moved to the nearest limit. | Handbook of Emission Factors for Road Transport (HBEFA) |
| `CO2km_mu`, `CO2km_sigma` | g CO2 per km | Emissions per kilometre; per passenger in the bus. | HBEFA |

## pop_archetypes_building.xlsx: places

Opening hours of each type of place. The hours of every mapped building are drawn once, rounded to half an hour; those of places outside the map are drawn for each person and day. `Salariat`, `Intermediate` and `Working` are the workplaces of each social class; The hours that the simulation uses for every workplace and every school, mapped or not, are those of `work`; the rows of `study` and of the social classes only define which places exist. A person's day starts so as to arrive at the opening of the first place; the following activities are done one after another. Closing times are written in the results, but the model does not cut an activity that ends later.

One row per type of place.

| Column | Unit or type | Meaning | Source used in Utrecht |
|---|---|---|---|
| `name` | code | Code of the row. Other files refer to it, so it must be written in the same way everywhere. |  |
| `state` | `active` or `inactive` | Rows marked `inactive` are ignored. |  |
| `WoS_opening_mu`, `WoS_opening_sigma`, `WoS_opening_min`, `WoS_opening_max` | minutes from midnight | Opening time for those who work or study there (480 = 08:00). `_mu` is the mean and `_sigma` the standard deviation of a normal distribution; values outside `_min` and `_max` are moved to the nearest limit. | Harmonised European Time Use Survey (Belgium), Eurostat |
| `WoS_closing_mu`, `WoS_closing_sigma`, `WoS_closing_min`, `WoS_closing_max` | minutes from midnight | Closing time for those who work or study there (1260 = 21:00). | Same source |
| `Service_opening_mu`, `Service_opening_sigma`, `Service_opening_min`, `Service_opening_max` | minutes | Added to the opening time for visitors: 60 means that the place opens to them one hour later. The simulation applies it only to errands at places outside the map; mapped places use the opening time of their workers. | Same source |
| `Service_closing_mu`, `Service_closing_sigma`, `Service_closing_min`, `Service_closing_max` | minutes, negative | Added to the closing time for visitors: -60 means one hour earlier. `_min` must be the lower number (-120) and `_max` the higher (0). In the files of Utrecht they are the other way round, so visitors have the same closing time as workers; this does not change any result. | Same source |

## stats_synpop.xlsx: members of variable households

Complements the asterisks of `pop_archetypes_family.xlsx`. If the file does not exist, the model creates it with the rows to fill in and stops.

One row per combination marked with `*`.

| Column | Unit or type | Meaning | Source used in Utrecht |
|---|---|---|---|
| `item_1` | code | Type of household. |  |
| `item_2` | code | Type of citizen. |  |
| `mu` | number of people | Number of members, rounded to a whole number. In the single-person household it is the relative weight of each type of person among those who live alone. | OECD Family Database |
| `min` | number of people | Number used when there are not enough people left to reach `mu`. | Same source |

## stats_trans.xlsx: cars of each household

Two rows for each type of household. If the file does not exist, the model creates it and stops. It may then contain rows for other vehicles: put 0 in them, because they are not used but the model does not accept empty cells.

One row per type of household and vehicle.

| Column | Unit or type | Meaning | Source used in Utrecht |
|---|---|---|---|
| `item_1` | code | Type of household. |  |
| `item_2` | `PC_petrol` or `PC_electric` | Meaning of the value in this row (see `mu`). |  |
| `mu` | see text | Row `PC_petrol`: **mean number of cars per household, of any kind** (0.85 = 85 % of the households own a car; 1.2 = one car each and 20 % a second one). Row `PC_electric`: **share of those cars that is electric**, 0 to 1. The name of the first row is historical: it is not only petrol cars. | Average car ownership of each district; indicative values by type of household |

## stats_class.xlsx: social class

Social class decides where the members can work and how likely they are to work on Saturdays.

One row per type of household.

| Column | Unit or type | Meaning | Source used in Utrecht |
|---|---|---|---|
| `name` | code | Type of household. |  |
| `Salariat`, `Intermediate`, `Working` | percentage | Share of the households of each class. The three should add up to 100 (they are rescaled if they do not). | Level of education by neighbourhood, CBS 85618NED (high, medium, low) |

## Class matrix for ESeC 2008 rev.xlsx

One row per OpenStreetMap tag (`name` = key, `surname` = value, such as `amenity` and `cafe`) and one column per type of place. An `x` means that places with this tag belong to that type; a tag can have several. It decides which buildings are homes, schools, shops, stops, parking places and workplaces of each social class. It can normally be reused without changes.

## Files in `system/`

| File | Content |
|---|---|
| `mode_choice_thresholds.csv` | Distances that decide the means of transport, in km, for each citizen type: `D1`, `D2` and `D3` are the mean trip lengths on foot, by public transport and by car (alpha, beta and gamma in the paper; CBS 84755NED). `D3` is 0 for children, who do not drive. `set` is `survey` (values used in the paper) or `calibrated`. |
| `saturday_work.csv` | `share`: probability (0 to 1) that a worker of each social class works on Saturdays (CBS 86254NED). |
| `employment.csv` | Employed residents and population behind `homestay_mu` (CBS 86089NED). `codes/update_employment.py` copies the result to the workbooks. |
| `system_management.xlsx` | `archetypes`: list of the population files; do not change it. `Fr_afternoon`, `Sa_morning`, `Sa_afternoon`, `Su_morning`, `Su_afternoon` (first row): 1 if there is work in that half day, 0 if not. A 0 in both halves of a day of the weekend means that nobody works; a 0 only in the afternoon, half a day of work. The other columns are not used by the simulation. |

## Applying the model to a new district

1. Add the outline of the district (list of latitude and longitude points) to `SPECIAL_AREAS_COORDS` and its city to `CITY_DISTRICT`, in `codes/subcodes/study_areas.py`. The names must be the ones used in OpenStreetMap.
2. Create `data/<scenario>/<district>/` with an empty folder `population/`, and copy into it the folder `archetypes/` and the class matrix of `data/base_scenario/`.
3. Fill in the seven workbooks. `presence`, `homestay_mu`, `stats_trans.xlsx` and `stats_class.xlsx` describe the district and should always be replaced. The rest can be kept if the travel habits are similar.
4. Provide the electricity grid nodes in `maps/electric_system.xlsx`, one row per node, with the name of the node in the first column and its position in the columns `long` and `lat`. Each building is linked to the closest node.
5. Update the distances of `system/mode_choice_thresholds.csv` with the travel survey of the area.
6. Run `CogniCity(population, "<district>", False, "<scenario>", seed=1)` from `codes/CogniCity.py`, where `population` is the number of residents to simulate. The first run downloads the places and streets from OpenStreetMap, so it needs an internet connection.

**Check before using the results:** compare the population created (`population/pop_citizen.parquet`) with the workbooks. For each citizen type, the shares of `independent_type` and `WoS_fixed`, must be close to the values entered; so must the share of people who do not study and whose `WoS_subgroup` is `Home` (`homestay_mu`). Small groups can differ by a few percentage points, because each person is drawn at random.
