# Informe de optimización de CogniCity

Rama revisada: `paper` (commit `e725cd1`). Cambios en: `claude-assistance`.
Este documento es también la memoria del trabajo: qué se ha hecho, qué falta y qué decisiones son tuyas.

## 1. Resumen

- El modelo hace lo mismo en una fracción del tiempo. Una semana completa tarda **17 s en Oog in Al** (408 personas) y **63 s en Kanaleneiland** (1.765 personas), Excel incluidos.
- Con las mismas semillas, los resultados son **idénticos** a los del código original (sección 6).
- La población real de Kanaleneiland (17.649 personas) ya se puede simular: 10 s para crearla y 24 s por día, sin contar los Excel.
- He encontrado **fallos de lógica que no he corregido**, porque cambiarían tus resultados. El más importante (B1) mueve la energía total entre un 6 % y un 10 %. **Míralos antes de cerrar el paper** (sección 2).

| Paso | Antes | Ahora |
|---|---|---|
| Transporte, 1 día, Oog in Al | 855 s | 0,12 s |
| Lista de tareas, 1 día, Oog in Al | 19 s | 0,7 s |
| Crear población, 1.765 personas | 55 s | 1,5 s |
| Horarios por hora y estadísticos, Kanaleneiland | 165 s | 32 s |

Medido en una máquina de 2 núcleos que a la vez ejecutaba otras pruebas. "Antes" es el código original en un solo proceso. Los tiempos en tu ordenador serán otros; la proporción debería parecerse.

## 2. Fallos de lógica: decisiones tuyas

El código nuevo **reproduce** estos fallos a propósito. Los cuatro primeros afectan a resultados.

### B1. Latitud y longitud intercambiadas al calcular distancias (importante)
- **Dónde:** original `distime_calculation`, llamada a `haversine_vectorized(lon, lat, lon, lat)`; la función espera `(lat, lon, lat, lon)`. Ahora está en `TripCalculator.km`.
- **Qué pasa:** en Utrecht las distancias este-oeste salen hasta un 60 % más largas de lo real. Las norte-sur salen bien.
- **Efecto** (escenario s01, sin WP3, media de 3 semillas y 3 días):

| | Oog in Al: actual → corregido | Kanaleneiland: actual → corregido |
|---|---|---|
| Usuarios que van a pie | 2,6 % → 9,0 % | 1,6 % → 5,6 % |
| Usuarios en transporte público | 66,4 % → 61,4 % | 79,4 % → 76,9 % |
| Energía (MJ) | −5,6 % | −9,6 % |
| CO2 | −6,1 % | −9,5 % |

- **Arreglo:** una línea en `TripCalculator.km`: `haversine_m(lat0, lon0, lat1, lon1)`.

### B2. Faltan paréntesis en las fórmulas de WP3 (importante si usas WP3)
- **Dónde:** `V3 += (A + B + C * 1 if INCOME == "Working" else 0)` y la fórmula de `V_plugin`.
- **Qué pasa:** Python entiende "si es Working, todo; si no, 0". Tener eléctrico o hijos solo cuenta para la clase `Working`. En la decisión de enchufar, `Intermediate` sale siempre al 50 %, y `Salariat` depende solo de un coeficiente.
- **Arreglo:** poner entre paréntesis cada `(C if ... else 0)`. Está señalado en `wp3_model.py`.

### B3. El máximo de 14 personas por lugar de trabajo no se aplica
- **Qué pasa:** el recuento se guardaba en una copia de la tabla que nadie consultaba. En s01 Kanaleneiland hay un sitio con 18 personas.
- He quitado el recuento, porque no tenía efecto. Si quieres el límite, hay que programarlo en `assign_workplaces`.

### B4. Los recados se buscan con la distancia al trabajo
- **Dónde:** `ring_from_poi` usa siempre `dist_wos`, también para recados, mientras que la distribución que recibe es la de `dist_poi`.
- **Efecto de usar `dist_poi`:** energía +4,6 % en Oog in Al y +3,9 % en Kanaleneiland. Los recados dentro del mapa bajan del 34 % al 24 % y del 32 % al 28 %.

### B5. Zonas fijas al descargar datos
`download_pois` descarga siempre "Utrecht", y la red se descarga siempre de "Kanaleneiland", sea cual sea la zona. Para Aradas o Annelinn bajaría datos equivocados.

### B6. La columna `dist` de las filas de trabajo no es fiable
Mide la distancia al último sitio de *otro* miembro de la familia, o pone "Error". En los resultados de s01 hay 1.105 filas con "Error". El modelo no usa esa columna, pero **no la uses en análisis**; usa `dist_real`.

### Menores
| Código | Qué pasa |
|---|---|
| B7 | Al volver a casa desde un recado "virtual" se usa la distancia al trabajo, no la del recado. |
| B8 | Los niños (`c_arch_2`) tienen el tercer umbral de distancia a 0, así que la zona intermedia público/privado no existe para ellos. ¿Es a propósito? |
| B9 | En `pop_archetypes_building.xlsx`, `Service_closing` tiene `max = -120` y `min = 0` (al revés). El ajuste del cierre sale siempre 0. |
| B10 | Una sigma de 0 se interpreta como probabilidad sí/no. Con horarios (p. ej. cierre 2880) da 0 o 1 en vez de la hora. Hoy solo afecta a tipos cuyo horario no se consulta. |
| B11 | En WP3, el tiempo del transporte actual incluye andar, y el de las alternativas no. Además, `IS_Bike` nunca se activa. |
| B12 | En Linux, los procesos paralelos del original compartían la misma secuencia de azar. En Windows no ocurría. Ya no pasa. |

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

## 5. Scripts de `Tests/` (revisados por encima, sin modificar)

Son 61 scripts de análisis y figuras. No afectan a la velocidad del modelo. He revisado su estructura, no cada línea.

**No funcionan ahora mismo**
- `Node assignation to POIs - Kanaleneiland.py`: error de sintaxis en la línea 20 (`boundary_latlon =` está vacío).
- `reiterated_WoS_assignation.py` y `_v2.py`: buscan `CognitiCity.py`; el archivo se llama `CogniCity.py`.

**Problemas comunes**
- 50 scripts llevan rutas fijas de tu ordenador (`C:\Users\asier...`). Solución: calcular la ruta desde `__file__`.
- Mucho código copiado: `haversine_km` está 10 veces (4 versiones), `to_node_label` 9 (4 versiones) y el árbol de red (`dijkstra_tree`, `build_weighted_graph`...) 6. Si corriges una copia, las otras siguen mal.

| Grupo | Scripts | Recomendación |
|---|---|---|
| Reparto modal | `Choice modeling changing`, `... graph`, `... graph_v2` (4 variantes), `vehicle choice model stasts`, `fuzzy test` | Un script con opciones: día, escenario y arquetipos |
| Mapas de calor | `Mapa de calor` (5 variantes), `imagenes de tesis` (2), `muesreo de red sobre mapa`, `curva de carga` | Pasar la red eléctrica a un módulo común |
| Carga de vehículos | `no rules charging optimization` (v1, v2, v3), `charging_mix_home_vs_work`, `Estudio consumos actuales`, `plot_grid_figures` | Quedarse con v3. El optimizador simula toda la flota en cada prueba y crea 10.080 valores por agente: es el mejor candidato para acelerar con Numba |
| Gráficos de comportamiento | `citizens`/`families behaviour graphs` (y `_micro`), `comparison of citizens...`, `franjas horarias` (2) | Las parejas ciudadanos/familias difieren en unas 20 líneas: unirlas |
| POIs y nodos | `Node assignation...` (3), `all POIs showing...` (3), `plot home-wos` (2), `visualization of...` (2), `tests_2` | Uno de cada, con la zona como opción |
| Mapas generales | `Map splitting`, `mapa de kanal y ogg`, `muestreo del mapa de utrecht...`, `paper imagen mapa consumos grid`, `Schedule visualization` | Sin urgencia |
| Validación | `Validation with seeds`, `validation_v2`, `WoS_assignation_evaluation`, `reiterated_WoS_assignation` (2) | Con la opción `seed`, las repeticiones no necesitan lanzar el programa entero 100 veces |
| Utilidades | `Multiply population`, `Multipli pop - Only vehicles`, `delete populations`, `amount vehicles`, `emission total`, `datos reduccion emisiones`, `reuse of vehicles`, `reuso vehiculos`, `see data from TUGRAZ` | `delete populations` borra archivos: conviene que pida confirmación |
| Obsoleto | `WP3 integration test` | Copia antigua del bloque WP3; ahora está en `wp3_model.py` |

`paper-v2` añade un script más, `sensitivity_cycling_access.py`, que no está en esta rama ni he revisado.

## 6. Cómo se ha comprobado

Se ejecutaron el código original y el nuevo con las mismas semillas y se compararon todas las filas y columnas (tolerancia de una parte en mil millones).

| Parte | Casos | Resultado |
|---|---|---|
| Lista de tareas | Oog in Al completo: Lu, Sá. Kanaleneiland, 90 familias: Ma, Vi, Do | Idéntico |
| Transporte sin WP3 | Los mismos | Idéntico |
| Transporte con WP3 | Las primeras 60 familias de esos casos | Idéntico |
| Creación de población | 4 tamaños y semillas, 2 barrios | Idéntico |
| Horarios de edificios y nodos | 4.000 edificios | Idéntico |
| Excel por hora y estadísticos | s01 Oog in Al, s02 Kanaleneiland | Idéntico |

Para poder comparar, en la copia del original solo se cambió la semilla y el orden de los miembros de cada familia, que antes dependía del azar interno de Python.

Pruebas rápidas para el futuro: `python -m unittest discover tests` (unos segundos).

**Sin comprobar:** la descarga desde OpenStreetMap (sin acceso desde aquí), Aradas y Annelinn (no hay datos en la rama) y la ejecución en Windows.

## 7. Diferencias que notarás

- Las filas de los Excel salen siempre en el mismo orden (día, familia). Antes dependía de qué proceso acabara primero.
- Se instalan dos librerías nuevas: `xlsxwriter` y `python-calamine`. `folium` ya no la instala el modelo; si un script de `Tests/` la pide, instálala con pip.
- Los archivos internos ya no se ejecutan sueltos: todo se lanza desde `CogniCity.py`. Han cambiado los argumentos de algunas funciones internas.
- Los Excel de días sueltos de una simulación interrumpida con el código antiguo no se reutilizan.
- Un arquetipo desconocido da un error claro, en vez de quedarse esperando una tecla.

## 8. Pendiente

**Decisiones tuyas**
- [ ] B1: corregir latitud/longitud y volver a lanzar los escenarios
- [ ] B2: paréntesis de WP3
- [ ] B3 y B4: límite de ocupación y distancia de los recados
- [ ] B5 a B11: revisar

**Mejoras posibles**
- [ ] Guardar en Parquet además de Excel. Casi todo el tiempo que queda se va en Excel, y una hoja admite 1.048.576 filas: con las 17.649 personas, el archivo por horas tendría unos 2,8 millones.
- [ ] Aligerar el repositorio: `results/` ocupa 600 MB y el historial 1,5 GB. Mejor guardar los resultados fuera de git.
- [ ] Módulo común para la red eléctrica y las rutas de `Tests/`.
- [ ] Acelerar la optimización de carga (v3) con Numba.
