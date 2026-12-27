# Informe de optimización de CogniCity

Rama revisada: `paper` (commit `e725cd1`). Cambios en: `claude-assistance`.
Este documento es también la memoria del trabajo: qué se ha hecho, qué falta y qué decisiones son tuyas.

## 1. Resumen

- El modelo hace lo mismo en una fracción del tiempo. Una semana completa tarda **17 s en Oog in Al** (408 personas) y **63 s en Kanaleneiland** (1.765 personas), Excel incluidos.
- La optimización por sí sola no cambia nada: con las mismas semillas, resultados **idénticos** a los del código original (sección 6).
- La población real de Kanaleneiland (17.649 personas) ya se puede simular: 10 s para crearla y 24 s por día, sin contar los Excel.
- Después he **corregido los fallos de lógica** del modelo y de los scripts de gráficas (secciones 2 y 5). Esto **sí cambia los resultados**: los de `results/100` son anteriores a los arreglos.
- Con los arreglos, el modelo se acerca más a OdiN: el error medio del tiempo de viaje baja del 21,1 % al 13,6 % en Kanaleneiland y del 18,0 % al 15,6 % en Oog in Al.

| Paso | Antes | Ahora |
|---|---|---|
| Transporte, 1 día, Oog in Al | 855 s | 0,12 s |
| Lista de tareas, 1 día, Oog in Al | 19 s | 0,7 s |
| Crear población, 1.765 personas | 55 s | 1,5 s |
| Horarios por hora y estadísticos, Kanaleneiland | 165 s | 32 s |

Medido en una máquina de 2 núcleos que a la vez ejecutaba otras pruebas. "Antes" es el código original en un solo proceso. Los tiempos en tu ordenador serán otros; la proporción debería parecerse.

## 2. Fallos de lógica del modelo

### Efecto de todos los arreglos juntos
Las 10 partes de la población (s01 a s010), semana completa, mismas semillas antes y después:

| | Oog in Al | Kanaleneiland |
|---|---|---|
| Energía total, sin WP3 | 1.071 → 1.153 GJ (+7,7 %) | 3.767 → 3.740 GJ (−0,7 %) |
| CO2, sin WP3 | 67,2 → 72,5 t (+7,9 %) | 240,7 → 238,8 t (−0,8 %) |
| Energía de los eléctricos, sin WP3 | 12,96 → 13,74 MWh | 19,91 → 19,43 MWh |
| A pie | 2,8 % → 1,7 % | 1,5 % → 1,4 % |
| Minutos de viaje por persona y día | 78,4 → 76,1 | 82,1 → 80,1 |
| Recados dentro del mapa | 33 % → 25 % | 34 % → 29 % |
| V2G: usuarios que enchufan (WP3) | 58 % → 79 % | 71 % → 78 % |

Los arreglos se compensan en parte: B1 acorta los trayectos y B4 aleja los recados.

### Corregidos

| Código | Qué pasaba | Ahora |
|---|---|---|
| **B1** | Latitud y longitud intercambiadas: los trayectos este-oeste salían hasta un 60 % más largos | Distancia correcta (`TripCalculator.km`) |
| **B2** | WP3: por un paréntesis, tener eléctrico o hijos solo contaba para la clase `Working`, y la fórmula de enchufar solo se usaba entera para esa clase | Fórmulas completas para todas las clases |
| **B4** | Los recados se buscaban con la distancia al trabajo (`dist_wos`) | Con la suya (`dist_poi`) |
| **B5** | Al descargar datos se pedía siempre Utrecht y Kanaleneiland | Se pide la zona elegida |
| **B6** | La columna `dist` de las filas de trabajo medía otra cosa o ponía "Error" | Distancia en línea recta de casa al trabajo |
| **B7** | Volver de un recado fuera del mapa usaba la distancia al trabajo | La misma distancia que a la ida |
| **B10** | Con sigma 0, una hora de cierre (1440) se trataba como probabilidad y salía 0 o 1 | Sale la hora |
| **B12** | En Linux, los procesos paralelos compartían la misma secuencia de azar | Cada uno la suya |

Cada uno (salvo B12) tiene su prueba en `tests/test_modelo.py`. Comprobado: fallan con el código anterior y pasan con el nuevo.

### Se dejan como estaban

| Código | Qué es | Por qué |
|---|---|---|
| B3 | Máximo de 14 personas por lugar de trabajo | No se usa, según has confirmado. Quitado del código |
| B8 | Tercer umbral de los niños a 0 | No tiene efecto: no conducen, así que acaban en transporte público |
| B9 | `Service_closing` con máximo y mínimo al revés en el Excel | No tiene efecto: ese horario no se consulta para esos edificios |
| B11 | WP3: el tiempo del transporte actual incluye andar y el de las alternativas no | Decisión de modelado: cámbialo si no era lo que querías |

## 3. Por qué iba lento: la visión de conjunto

El flujo es: datos → población → por cada día (tareas → transporte) → Excel → horarios por hora → estadísticos. Había cuatro causas:

1. **Repetir preguntas caras.** Para saber dónde está un edificio se recorrían los 112.471 edificios. Y en cada trayecto de cada persona se volvía a construir un diccionario con todos.
2. **Copiar todo a cada familia.** Cada tarea paralela enviaba unos 15 MB más los mapas, aunque solo necesitaba una familia. Paralelizar costaba más que calcular.
3. **Excel como paso intermedio.** Cada día se escribía en Excel, se leía, se juntaba y se volvía a escribir.
4. **Usar pandas fila a fila.** Pandas es rápido con columnas enteras y muy lento con filas sueltas o tablas a las que se añade una fila cada vez.

### ¿Hacen falta clases?
Una clase no acelera nada por sí sola. Sirve para **juntar unos datos ya preparados con las funciones que los usan**. Eso permite preparar algo una vez y reutilizarlo miles de veces, y ahí está la ganancia. Ejemplo:

```python
buildings = BuildingIndex(pop_building)              # se prepara una vez (medio segundo)
buildings.coords['N3042083913']                      # respuesta inmediata
buildings.nearest('N3042083913', 'charging_station') # la calcula una vez y la recuerda
```

He creado clases solo donde había algo que recordar:

| Clase | Qué recuerda |
|---|---|
| `BuildingIndex`, `PoiSet` | Coordenadas, horarios y el edificio más cercano de cada tipo |
| `ArchetypeSampler` | Medias y límites de cada arquetipo |
| `TripCalculator` | Distancias ya calculadas |
| `FamilyBuilder` | Cuántos ciudadanos quedan y qué familias hay |
| `WP3Model` | Coeficientes del Excel de V2G |
| `DayRules`, `TodoContext`, `ChoiceContext` | Lo común a todas las familias en un día |

Lo demás siguen siendo funciones normales.

## 4. Código por código (modelo)

### `CogniCity.py`
| Problema | Cambio |
|---|---|
| Importaba todas las librerías para ver si estaban instaladas; en Windows, cada proceso paralelo lo repetía | Solo comprueba que existen |
| Cargaba folium, sklearn, etc. sin usarlas | Eliminadas |
| `days` era un conjunto `{}`: el orden de los días cambiaba en cada ejecución | Orden fijo |
| Imposible repetir una simulación | Nueva opción `seed` (por defecto, al azar como antes) |

### `Documents_initialisation.py` (2.741 → unas 1.280 líneas)
| Función | Problema | Cambio |
|---|---|---|
| `Citizen_distribution_in_families` | Tablas que crecían fila a fila | `FamilyBuilder`, con listas (17 s → 0,1 s) |
| `generate_private_vehicles` | Rehacía la tabla de vehículos en cada familia | Se crea una vez al final |
| `assign_utilities` | Buscaba en las tablas completas por persona | `assign_workplaces` con índices |
| `assign_buildings_to_nodes` | Medía distancias edificio a edificio | Todas a la vez, por bloques |
| `building_schedule_adding` | Fila a fila sobre 112.000 edificios | Arquetipos preparados una vez |
| `load_or_download_networks` | Cargaba mapas que nadie usa | Solo si se piden |
| `special_areas_coords` | 280 líneas de coordenadas en medio del código | Archivo `study_areas.py` |
| 8 funciones sin usar | Ruido | Eliminadas (siguen en el historial de git) |

### `todo_list.py` (993 → 206 líneas)
| Problema | Cambio |
|---|---|
| `create_family_level_1_schedule`: 200 líneas con todo mezclado | Funciones cortas: `work_row`, `duty_rows`, `virtual_hours` |
| El anillo pasaba por varias conversiones de coordenadas con geopandas | `pick_in_ring`: cálculo directo en metros |
| `ring_from_poi` y `choose_closest...` duplicadas en dos archivos | Una sola versión en `tools_spatial.py` |
| 7 funciones sin usar | Eliminadas |

### `vehicle_choice_model.py` (1.693 → 359 líneas) y `wp3_model.py` (nuevo)
| Función | Problema | Cambio |
|---|---|---|
| `distime_calculation` | **El mayor cuello de botella**: diccionario de 112.000 edificios en cada trayecto | `TripCalculator` con el índice ya hecho |
| `find_p2` | Recorría todos los edificios para hallar el aparcamiento más cercano | `BuildingIndex.nearest`, que lo recuerda |
| `vehicle_choice_model` | 15 MB por familia; pedía cada resultado dos veces | Datos comunes una vez por proceso |
| `WP3_parameters_simplified` | Leía el Excel de coeficientes hasta dos veces por ciudadano, y decenas de líneas casi iguales | Se lee una vez |
| `vehicle_chosing` | La rama `simplified=False` habría fallado: usa funciones de tabla sobre una lista | Eliminada |
| Prints comentados y rutas por calles sin usar | Ruido | Eliminados |

### `Daily_schedule_definition.py`
Los días se pasan en memoria. Cada día terminado se guarda en un `.pkl` temporal, así que si se corta la simulación se retoma por donde iba.

### `results_clean.py` y `results_scenario.py`
| Problema | Cambio |
|---|---|
| Recorría cada agente × día × 24 franjas | Procesa cada franja para todos a la vez |
| `results_scenario` importaba unas 25 cosas sin usar | Eliminadas |
| Lectura y escritura lentas de Excel | Motores rápidos (`tools_excel.py`) |

### Repetido en varios archivos
`get_vehicle_stats` tenía cuatro copias con dos comportamientos distintos (ver B10). Ahora es una clase con la opción `bernoulli`.

## 5. Scripts de `Tests/` (gráficas y análisis)

### Fallos que cambian figuras o tablas

| Script | Qué pasaba | Efecto |
|---|---|---|
| `paper imagen mapa consumos grid` | En Oog in Al, la energía se repartía entre los 106.000 edificios sin nodo eléctrico de toda la ciudad | **El mapa publicado marca un máximo de 8,5 kWh por celda y semana; el correcto, 800 (114 al día)**. Desde el 27-12 el mapa no usa la red en ningún barrio y da medias diarias |
| `no rules charging optimization_v3` y `charging_mix` | Todas las cargas de un coche iban a la celda del primer día | Cada una, a la celda donde aparca ese día. El total del barrio no cambia |
| `no rules charging optimization_v3` (y v2) | Tomaba como hora de salida la llegada al primer destino, y contaba los días sin usar el coche como salidas a medianoche | Con un máximo del 3 % de sesiones omitidas, el pico de Kanaleneiland baja de 701 a 281 kW (antes, de 702 a 359) |
| `charging_mix_home_vs_work` | Comparaba "WOS" con "WoS" y nunca encontraba a nadie trabajando. Además, dividía entre 10 y perdía `s010` | El pico pasa de 45,5 a 488 kW. Ver nota |
| `no rules charging optimization` (v1, v2) | Buscaban `s10` (es `s010`) y promediaban las partes en vez de sumarlas | Perdían una décima parte de la población |
| `citizens` / `families behaviour graphs` | Buscaban `s10` | Faltaba una de las 10 partes |
| `Choice modeling` (4) y `vehicle choice model stasts` | Usaban un solo día por persona | Cambia poco (décimas) |
| `Mapa de calor` (4) | Buscaban los datos en una carpeta que ya no existe; dos seguían con movilidad 0 | Ahora los encuentran, y avisan si faltan |
| `franjas horarias` | Sumaba 7 días como si fueran uno | Porcentajes 7 veces mayores |
| `reuso vehiculos` | Mezclaba días distintos, y la ocupación salía siempre 0 | Corregido |
| `Validation with seeds` | Restaba 7 días de 1440 minutos y solo contaba el último trayecto en coste y CO2 | Totales por persona y día |
| `WoS_assignation_evaluation` | Metros multiplicados por 1000 | Unidades correctas |

**Nota sobre `charging_mix`:** corregido, los tres casos siguen siendo iguales en Oog in Al, pero ahora por un motivo real: ninguna de las 719 sesiones de trabajo en coche eléctrico cae dentro del barrio. La comparación casa/trabajo no dice nada en ese barrio.

### Fallos que impedían ejecutar

- `Node assignation to POIs - Kanaleneiland`: faltaba el límite del barrio y leía los datos de Aradas.
- `Mapa de calor - Solo domestico`, `imagenes de tesis_v2` y `comparison of citizens behaviour graphs`: variables o zonas sin definir.
- `reiterated_WoS_assignation` (2): buscaban `CognitiCity.py`. Ahora usan una semilla por réplica, guardan cada una en su carpeta y no borran nada.
- 50 scripts con rutas fijas de tu ordenador.

### Cambios comunes

- `comun.py`: rutas, lista de partes (`PARTS`), búsqueda de resultados y lector rápido de Excel para todos los scripts. Busca primero en `results/sXX` y, si no hay nada, en `results/100/sXX`.
- `delete populations.py` pide escribir BORRAR antes de borrar.
- Las funciones de red (`haversine_km`, `dijkstra_tree`...) siguen copiadas en varios scripts.

## 6. Cómo se ha comprobado

Se ejecutaron el código original y el nuevo con las mismas semillas y se compararon todas las filas y columnas (tolerancia de una parte en mil millones).

**Optimización** (antes de corregir los fallos, commit `f36a06f`):

| Parte | Casos | Resultado |
|---|---|---|
| Lista de tareas | Oog in Al completo: Lu, Sá. Kanaleneiland, 90 familias: Ma, Vi, Do | Idéntico |
| Transporte sin WP3 | Los mismos | Idéntico |
| Transporte con WP3 | Las primeras 60 familias de esos casos | Idéntico |
| Creación de población | 4 tamaños y semillas, 2 barrios | Idéntico |
| Horarios de edificios y nodos | 4.000 edificios | Idéntico |
| Excel por hora y estadísticos | s01 Oog in Al, s02 Kanaleneiland | Idéntico |

Para poder comparar, en la copia del original solo se cambió la semilla y el orden de los miembros de cada familia, que antes dependía del azar interno de Python.

**Scripts de `Tests/`:** ejecutados todos menos `delete populations.py`, y todos terminan sin error. Para lo que no está en la rama (Annelinn, Aradas, escenarios s0 a s4, demanda eléctrica, mapa del JRC y respuestas de OpenStreetMap) se usaron datos simulados: eso prueba que funcionan, no que sus cifras sean correctas.

Las cifras de la sección 5 se han calculado con tus resultados de `results/100`. Para las de carga, la malla de 100 m se ha reconstruido (los scripts solo usan la posición de las celdas).

Pruebas rápidas para el futuro: `python -m unittest discover tests` (unos segundos, 16 pruebas).

**Sin comprobar:** la descarga desde OpenStreetMap (sin acceso desde aquí), Aradas y Annelinn (no hay datos en la rama) y la ejecución en Windows.

## 7. Diferencias que notarás

- Las filas de los Excel salen siempre en el mismo orden (día, familia). Antes dependía de qué proceso acabara primero.
- Se instalan dos librerías nuevas: `xlsxwriter` y `python-calamine`. `folium` ya no la instala el modelo; si un script de `Tests/` la pide, instálala con pip.
- Los archivos internos ya no se ejecutan sueltos: todo se lanza desde `CogniCity.py`. Han cambiado los argumentos de algunas funciones internas.
- Los Excel de días sueltos de una simulación interrumpida con el código antiguo no se reutilizan.
- Un arquetipo desconocido da un error claro, en vez de quedarse esperando una tecla.

## 8. Pendiente

**Necesita algo tuyo**
- [x] Red eléctrica: no se usa en ningún barrio (solo hay datos de Kanaleneiland). El análisis va por celdas de 100 m y la figura 03 está desactivada.
- [ ] **Unir con `paper-v2`**, que se calibró sin estos arreglos. Detalle en `FALLOS_CORREGIDOS.md`.
- [ ] **Volver a lanzar los escenarios** y regenerar figuras y tablas del paper. No he tocado `results/`.
- [ ] B11: tiempos de WP3.

**Mejoras posibles**
- [ ] Guardar en Parquet además de Excel. Una hoja admite 1.048.576 filas: con las 17.649 personas, el archivo por horas tendría unos 2,8 millones.
- [ ] Aligerar el repositorio: `results/` ocupa 600 MB y el historial 1,5 GB.
- [ ] Unir los scripts casi iguales y sacar la red eléctrica a un módulo común.
