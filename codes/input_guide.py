"""Input workbooks: what each column means. Writes docs/INPUT_DATA.md and the templates of data/base_scenario/archetypes.

    python codes/input_guide.py
Each template has a sheet with the values of Kanaleneiland as an example and a sheet 'Guide' with the meaning of every column.
"""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "codes"))
from subcodes.tools_excel import read_excel, write_sheets

RANGE = "`_mu` is the mean and `_sigma` the standard deviation of a normal distribution; values outside `_min` and `_max` are moved to the nearest limit."
NAME = ("name", "code", "Code of the row. Other files refer to it, so it must be written in the same way everywhere.", "")
STATE = ("state", "`active` or `inactive`", "Rows marked `inactive` are ignored.", "")

# file: (title, one row per, introduction, [(column, unit or type, meaning, source used in Utrecht)])
BOOKS = {
 "pop_archetypes_citizen": ("Citizens", "type of person", "Who lives in the district and how each type of person behaves. Five types are used: adult man, adult woman, child, elderly person and youth.", [
  NAME, ("description", "text", "Readable name of the type.", ""),
  ("presence", "number of people", "Residents of the district of this type. Only the proportions matter: the size of the simulated population is set when the model is run.", "Population by age and sex, AllCharts (CBS data)"),
  STATE,
  ("independent_type_mu", "probability, 0 to 1", "Share of these people who can drive. Drawn once per person. People who cannot drive walk or use public transport.", "Driving licences by age and sex, CBS"),
  ("WoS_fixed_mu", "probability, 0 to 1", "Share of these people who study. They go to a place of type `study`, from Monday to Friday, and never on Saturdays. Drawn once per person.", "1 for children, 0 for adults and the elderly, 0.71 for youth"),
  ("WoS_time_mu, _sigma, _min, _max", "minutes per day", "Time spent at work or in education. " + RANGE + " The result is rounded to half an hour. When the mean is equal to the maximum, as here, the simulated mean is lower than `_mu`. Drawn once per person.", "Harmonised European Time Use Survey (Belgium), Eurostat"),
  ("homestay_mu", "probability, 0 to 1", "Share of these people without a place of work outside the home, that is, 1 minus the share in employment. Drawn once per person, for the whole week. It is not teleworking. It does not apply to those who study.", "Labour participation by neighbourhood, sex and age, CBS 86089NED (`system/employment.csv`)"),
  ("Dutties_amount_mu", "errands per day", "Mean number of errands per person and day (shopping, visits, leisure...). It can have decimals. Each day, every person makes the whole part and has a probability equal to the decimals of making one more: with 2.58, 3 errands on 58 % of the days and 2 on the rest.", "Trips by purpose, ODiN, CBS 84713ENG"),
  ("Dutties_time_mu, _sigma, _min, _max", "minutes per errand", "Duration of each errand. " + RANGE + " Drawn once per person and day.", "Harmonised European Time Use Survey (Belgium), Eurostat"),
  ("walk_speed_mu, _sigma, _min, _max", "km per minute", "Walking speed (0.075 km/min = 4.5 km/h). " + RANGE + " Drawn once per person.", "Published walking speeds by age"),
  ("dist_wos_mu, _sigma", "metres, by road", "Distance from home to the place of work or study, one way. `_sigma` is the spread used to choose the place. The value of each person is drawn once from a normal distribution.", "ODiN, CBS 84713ENG; for everybody except children, half of the mean distance per commuting trip (Appendix C of the paper)"),
  ("dist_poi_mu, _sigma", "metres, by road", "Distance to each errand, measured from the previous place. Same rules as `dist_wos`.", "ODiN, CBS 84713ENG")]),
 "pop_archetypes_family": ("Households", "type of household", "Which types of household exist and who can form them. The number of people of each type (previous file) is respected; the number of households of each type is a target and is only approximate. **The columns must keep this order: the citizen types start in the fifth column.** `f_arch_0` must be the single-person household.", [
  NAME, ("description", "text", "Readable name of the type.", ""),
  ("presence", "number of households", "Target number of households of this type. Only the proportions matter.", "Local household statistics and OECD Family Database; an estimate"),
  STATE,
  ("c_arch_0 ... c_arch_4", "number, `*` or empty", "Members of each citizen type. A number: exactly that many. Empty: this type cannot be a member. `*`: the number is given in `stats_synpop.xlsx`. In the single-person household, `*` marks who can live alone.", "Definitions of the UN Statistics Division")]),
 "pop_archetypes_transport": ("Vehicles", "type of vehicle", "Characteristics of the means of transport. The current model uses `walk`, `PC_petrol`, `PC_electric` and `UB_diesel` (bus). `CS_electric` (shared electric car) is used only by the optional vehicle-to-grid module.", [
  NAME, STATE,
  ("map", "`walk` or `drive`", "Street network that is downloaded for this vehicle.", ""),
  ("P1, P2", "0 or 1", "1 if the person has to walk to the vehicle at the origin (P1) and from it at the destination (P2); 0 if not.", ""),
  ("P1s, P2s", "type of place", "Where the vehicle is taken (P1s) and left (P2s): `private_transportation` (parking), `public_transportation` (stop) or `charging_station`. Empty if P1 or P2 is 0.", ""),
  ("v_mu, _sigma", "km per minute", "Speed (0.667 km/min = 40 km/h). For walking, the speed of each person is used instead.", "Assumption"),
  ("price_mu, _sigma", "euro per MJ (cars), euro per trip (bus)", "Cars: price of the energy consumed (1 kWh = 3.6 MJ, so 0.066 euro/MJ = 0.24 euro/kWh). Bus: fixed price per trip.", "Energy prices and monthly ticket"),
  ("mjkm_mu, _sigma, _min, _max", "MJ per km", "Energy used per kilometre. For the electric car it determines the charging demand (0.827 MJ/km = 0.23 kWh/km). " + RANGE, "Handbook of Emission Factors for Road Transport (HBEFA)"),
  ("CO2km_mu, _sigma", "g CO2 per km", "Emissions per kilometre; per passenger in the bus.", "HBEFA")]),
 "pop_archetypes_building": ("Places", "type of place", "Opening hours of each type of place. The hours of every mapped building are drawn once, rounded to half an hour; those of places outside the map are drawn for each person and day. `Salariat`, `Intermediate` and `Working` are the workplaces of each social class; The hours that the simulation uses for every workplace and every school, mapped or not, are those of `work`; the rows of `study` and of the social classes only define which places exist. A person's day starts so as to arrive at the opening of the first place; the following activities are done one after another. Closing times are written in the results, but the model does not cut an activity that ends later.", [
  NAME, STATE,
  ("WoS_opening_mu, _sigma, _min, _max", "minutes from midnight", "Opening time for those who work or study there (480 = 08:00). " + RANGE, "Harmonised European Time Use Survey (Belgium), Eurostat"),
  ("WoS_closing_mu, _sigma, _min, _max", "minutes from midnight", "Closing time for those who work or study there (1260 = 21:00).", "Same source"),
  ("Service_opening_mu, _sigma, _min, _max", "minutes", "Added to the opening time for visitors: 60 means that the place opens to them one hour later. The simulation applies it only to errands at places outside the map; mapped places use the opening time of their workers.", "Same source"),
  ("Service_closing_mu, _sigma, _min, _max", "minutes, negative", "Added to the closing time for visitors: -60 means one hour earlier. `_min` must be the lower number (-120) and `_max` the higher (0). In the files of Utrecht they are the other way round, so visitors have the same closing time as workers; this does not change any result.", "Same source")]),
 "stats_synpop": ("Members of variable households", "combination marked with `*`", "Complements the asterisks of `pop_archetypes_family.xlsx`. If the file does not exist, the model creates it with the rows to fill in and stops.", [
  ("item_1", "code", "Type of household.", ""), ("item_2", "code", "Type of citizen.", ""),
  ("mu", "number of people", "Number of members, rounded to a whole number. In the single-person household it is the relative weight of each type of person among those who live alone.", "OECD Family Database"),
  ("min", "number of people", "Number used when there are not enough people left to reach `mu`.", "Same source")]),
 "stats_trans": ("Cars of each household", "type of household and vehicle", "Two rows for each type of household. If the file does not exist, the model creates it and stops. It may then contain rows for other vehicles: put 0 in them, because they are not used but the model does not accept empty cells.", [
  ("item_1", "code", "Type of household.", ""), ("item_2", "`PC_petrol` or `PC_electric`", "Meaning of the value in this row (see `mu`).", ""),
  ("mu", "see text", "Row `PC_petrol`: **mean number of cars per household, of any kind** (0.85 = 85 % of the households own a car; 1.2 = one car each and 20 % a second one). Row `PC_electric`: **share of those cars that is electric**, 0 to 1. The name of the first row is historical: it is not only petrol cars.", "Average car ownership of each district; indicative values by type of household")]),
 "stats_class": ("Social class", "type of household", "Social class decides where the members can work and how likely they are to work on Saturdays.", [
  ("name", "code", "Type of household.", ""),
  ("Salariat, Intermediate, Working", "percentage", "Share of the households of each class. The three should add up to 100 (they are rescaled if they do not).", "Level of education by neighbourhood, CBS 85618NED (high, medium, low)")]),
}


def table(head, rows):
    esc = lambda x: str(x).replace("|", "\\|")
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(esc, r)) + " |" for r in rows])


def code(c):
    p = c.split(", "); base = p[0].rsplit("_", 1)[0] if len(p) > 1 and p[1].startswith("_") else ""
    return ", ".join(f"`{base + x if x.startswith('_') else x}`" for x in p)


TOP = """# Input data: what to fill in and how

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

"""

END = """## Class matrix for ESeC 2008 rev.xlsx

One row per OpenStreetMap tag (`name` = key, `surname` = value, such as `amenity` and `cafe`) and one column per type of place. An `x` means that places with this tag belong to that type; a tag can have several. It decides which buildings are homes, schools, shops, stops, parking places and workplaces of each social class. It can normally be reused without changes.

## Files in `system/`

""" + table(["File", "Content"], [
    ("`mode_choice_thresholds.csv`", "Distances that decide the means of transport, in km, for each citizen type: `D1`, `D2` and `D3` are the mean trip lengths on foot, by public transport and by car (alpha, beta and gamma in the paper; CBS 84755NED). `D3` is 0 for children, who do not drive. `set` is `survey` (values used in the paper) or `calibrated`."),
    ("`saturday_work.csv`", "`share`: probability (0 to 1) that a worker of each social class works on Saturdays (CBS 86254NED)."),
    ("`employment.csv`", "Employed residents and population behind `homestay_mu` (CBS 86089NED). `codes/update_employment.py` copies the result to the workbooks."),
    ("`system_management.xlsx`", "`archetypes`: list of the population files; do not change it. `Fr_afternoon`, `Sa_morning`, `Sa_afternoon`, `Su_morning`, `Su_afternoon` (first row): 1 if there is work in that half day, 0 if not. A 0 in both halves of a day of the weekend means that nobody works; a 0 only in the afternoon, half a day of work. The other columns are not used by the simulation."),
]) + """

## Applying the model to a new district

1. Add the outline of the district (list of latitude and longitude points) to `SPECIAL_AREAS_COORDS` and its city to `CITY_DISTRICT`, in `codes/subcodes/study_areas.py`. The names must be the ones used in OpenStreetMap.
2. Create `data/<scenario>/<district>/` with an empty folder `population/`, and copy into it the folder `archetypes/` and the class matrix of `data/base_scenario/`.
3. Fill in the seven workbooks. `presence`, `homestay_mu`, `stats_trans.xlsx` and `stats_class.xlsx` describe the district and should always be replaced. The rest can be kept if the travel habits are similar.
4. Provide the electricity grid nodes in `maps/electric_system.xlsx`, one row per node, with the name of the node in the first column and its position in the columns `long` and `lat`. Each building is linked to the closest node.
5. Update the distances of `system/mode_choice_thresholds.csv` with the travel survey of the area.
6. Run `CogniCity(population, "<district>", False, "<scenario>", seed=1)` from `codes/CogniCity.py`, where `population` is the number of residents to simulate. The first run downloads the places and streets from OpenStreetMap, so it needs an internet connection.

**Check before using the results:** compare the population created (`population/pop_citizen.parquet`) with the workbooks. For each citizen type, the shares of `independent_type` and `WoS_fixed`, must be close to the values entered; so must the share of people who do not study and whose `WoS_subgroup` is `Home` (`homestay_mu`). Small groups can differ by a few percentage points, because each person is drawn at random.
"""

if __name__ == "__main__":
    src, dst = ROOT / "data/s01/Kanaleneiland/archetypes", ROOT / "data/base_scenario/archetypes"; md = TOP
    for f, (title, per, intro, cols) in BOOKS.items():
        t = read_excel(src / f"{f}.xlsx"); known = set()
        for c, *_ in cols:
            p = c.split(", "); base = p[0].rsplit("_", 1)[0]
            known |= {f"c_arch_{i}" for i in range(5)} if "..." in c else {base + x if x.startswith("_") else x for x in p}
        assert known == set(t.columns), (f, known ^ set(t.columns))
        plain = lambda x: x.replace("`", "").replace("**", "")
        g = pd.DataFrame([[plain(code(c)), plain(u), plain(m), s] for c, u, m, s in cols], columns=["Column", "Unit or type", "Meaning", "Source used in Utrecht"])
        write_sheets(dst / f"{f}.xlsx", {"Data": t, "Guide": pd.concat([pd.DataFrame([["(sheet)", f"one row per {plain(per)}", plain(intro), ""]], columns=g.columns), g])})
        md += f"## {f}.xlsx: {title.lower()}\n\n{intro}\n\nOne row per {per}.\n\n" + table(["Column", "Unit or type", "Meaning", "Source used in Utrecht"], [(code(c), u, m, s) for c, u, m, s in cols]) + "\n\n"
    (ROOT / "docs/INPUT_DATA.md").write_text(md + END, encoding="utf-8")
