# CogniCity: fallos detectados y corregidos en el código

Para el chat del paper. Fecha: 27-12-2026.
Código corregido: rama `claude-assistance`. Punto de partida: `paper` (`e725cd1`).
Aquí solo hay código y sus efectos. Qué datos usar y cómo contarlos se decide en el otro chat.

## 1. Lo urgente: `paper-v2` no tiene estos arreglos

`paper-v2` (`dcec468`) sale de `paper`. Su calibración y sus resultados (`results/paper_v2`) se hicieron con las distancias erróneas (fallos 1, 2 y 3 de la tabla siguiente).

He probado los umbrales calibrados en el modelo corregido, con las 10 partes y la semana completa. Error medio (MAPE) del tiempo de viaje frente a OdiN:

| Modelo | Umbrales | Kanaleneiland | Oog in Al |
|---|---|---|---|
| Con fallos | Antiguos (`results/100`)* | 21,1 % | 18,0 % |
| Con fallos | Calibrados (`paper-v2`) | 14,8 % | 9,6 % |
| Corregido | Antiguos | 13,6 % | 15,6 % |
| Corregido | Calibrados en `paper-v2` | 9,7 % | 12,2 % |

*Repetido con las mismas semillas que las filas del modelo corregido. Es una sola simulación por fila.

- En Oog in Al, parte de la mejora de la calibración compensaba el fallo de distancias: con el modelo corregido, el error sube de 9,6 % a 12,2 %.
- Error por arquetipo, modelo corregido y umbrales calibrados (c_arch_0 a c_arch_4): Kanaleneiland −9,3 / +0,4 / +19,6 / −6,8 / −12,2 %; Oog in Al −7,9 / −9,9 / +13,8 / −18,8 / −10,6 %.
- **Orden que tiene sentido:** pasar los arreglos a la rama del paper, recalibrar, volver a simular y regenerar figuras y tablas.

**Al unir las ramas:**
- `calibrate.py` y `run_paper.py` llaman a funciones internas que en `claude-assistance` han cambiado o ya no existen. Hay que adaptarlos.
- `paper_outputs.py` sustituye rutas fijas de Windows que ya no están en los scripts, así que se parará.
- `claude-assistance` conserva los umbrales antiguos: no he copiado los calibrados.

## 2. Fallos del modelo

| | Qué pasaba | Consecuencia | Ahora |
|---|---|---|---|
| 1 | Latitud y longitud intercambiadas al medir distancias | Trayectos este-oeste hasta un 60 % más largos. Afecta a tiempo, energía, coste, CO2 y modo elegido | Distancia correcta |
| 2 | Los recados se buscaban con la distancia al trabajo | Recados a distancias que no les corresponden | Usan su propia distancia (`dist_poi`) |
| 3 | La vuelta de un recado fuera del mapa usaba la distancia al trabajo | Ida y vuelta medían distinto | La misma en los dos sentidos |
| 4 | WP3: un paréntesis mal puesto | Tener eléctrico o hijos solo contaba para la clase `Working` | Cuenta para todas |
| 5 | La columna `dist` del trabajo medía otra cosa o ponía "Error" | Columna no fiable | Distancia en línea recta de casa al trabajo |
| 6 | Con sigma 0, una hora fija de cierre se trataba como probabilidad | Salía 0 o 1 en vez de la hora | Sale la hora |
| 7 | La descarga de mapas pedía siempre Utrecht y Kanaleneiland | Zona equivocada en otros barrios | Se pide la zona elegida |
| 8 | En Linux, los procesos paralelos repetían los mismos números al azar | Familias con el mismo azar | Cada una el suyo |

Efecto de todos juntos, con los umbrales antiguos y las mismas semillas:

| Semana completa, sin WP3 | Oog in Al | Kanaleneiland |
|---|---|---|
| Energía total | 1.071 → 1.153 GJ (+7,7 %) | 3.767 → 3.740 GJ (−0,7 %) |
| CO2 | 67,2 → 72,5 t | 240,7 → 238,8 t |
| Recados dentro del mapa | 33 → 25 % | 34 → 29 % |

Con WP3, los usuarios que enchufan pasan del 58 al 79 % en Oog in Al y del 71 al 78 % en Kanaleneiland.

## 3. Análisis por cuadrículas: qué hace el código

**No calcula tensiones ni saturación.** Suma, en celdas de 100 × 100 m, la carga de los coches eléctricos:

| Script | Qué da por celda |
|---|---|
| `paper imagen mapa consumos grid.py` | Energía: kWh al día (media de los 7 días) |
| `no rules charging optimization_v3.py` | Potencia: kW minuto a minuto. El resumen da el pico de la celda más cargada y el percentil 90 de los picos |

- Sirve para comparar celdas o casos entre sí, no para decir si un punto se satura: no hay límites con los que comparar.
- La optimización reduce el pico **del barrio entero**, no el de cada celda.
- Solo cuenta la carga de los coches eléctricos, no el consumo de las casas.
- El único script con tensiones es `Estudio consumos actuales.py`. No va por celdas, necesita la red, usa resistencias supuestas y no incluye Oog in Al. Sus resultados no entran en estos análisis.

**Corregido en esta parte:**

| Qué pasaba | Ahora |
|---|---|
| Mapa de Oog in Al: la energía se repartía entre los edificios sin nodo de toda la ciudad | Va al edificio donde aparca el coche |
| Mapa de Kanaleneiland: se repartía entre todos los edificios de cada nodo de la red, lo que suavizaba el mapa | Igual que en Oog in Al, sin usar la red. La celda máxima pasa de 90 a 240 kWh al día |
| El mapa sumaba la semana entera sin decirlo | Media diaria, como en `paper-v2` |
| Las "viviendas" por celda contaban filas de la tabla de edificios, incluidos oficinas y aparcamientos | Hogares simulados, como en `paper-v2` |
| Carga: todas las sesiones de un coche iban a la celda del primer día | Cada una va a la celda donde aparca ese día (65 de 328 coches en Kanaleneiland usan más de una) |
| Perfil de red de Oog in Al hecho con la red de Kanaleneiland | Figura 03 desactivada |

El reparto por celdas no cambia los totales del barrio. En `results/100`, el pico de la celda más cargada sin control pasa de 51,8 a 48,1 kW en Kanaleneiland y sigue en 40,7 kW en Oog in Al.

**Nuevo:** `cells_charging_<barrio>.csv`, con energía diaria, potencia media y potencia máxima de cada celda, sin control y con cada optimización. El mapa guarda `cells_energy_<barrio>.csv`.

## 4. Fallos en los demás scripts de resultados

| Script | Qué pasaba | Efecto |
|---|---|---|
| `no rules charging optimization_v3` y `v2` | Tomaban como salida de casa la llegada al primer destino, y un día sin usar el coche contaba como salida a medianoche | Ver tabla siguiente. `paper-v2` ya evita lo segundo, pero no lo primero |
| `charging_mix_home_vs_work` | No encontraba a nadie trabajando ("WOS" frente a "WoS"), dividía entre 10 y perdía `s010` | Pico de Oog in Al: 45,5 → 488 kW |
| `no rules charging optimization` (v1 y v2) | Buscaban `s10` en vez de `s010` y promediaban las partes en vez de sumarlas | Faltaba población y el total salía mal |
| `citizens` y `families behaviour graphs` | Buscaban `s10` | Faltaba una de las 10 partes |
| `franjas horarias` | Sumaba 7 días como si fueran uno | Porcentajes 7 veces mayores |
| `reuso vehiculos` | Mezclaba días; ocupación siempre 0 | Corregido |
| `Validation with seeds` | Mezclaba los 7 días y solo contaba el último trayecto en coste y CO2 | Totales por persona y día |
| `WoS_assignation_evaluation` | Metros multiplicados por 1.000 | Unidades correctas |
| `Choice modeling` (4) | Usaban un solo día por persona | Cambia décimas |

Pico de carga con los datos de `results/100`, con un máximo del 3 % de cargas omitidas:

| | Sin control | Optimizado, antes | Optimizado, ahora | Media de 20 semillas, ahora |
|---|---|---|---|---|
| Kanaleneiland | 701 kW | 359 kW | 281 kW | 309 kW |
| Oog in Al | 488 kW | 240 kW | 196 kW | 222 kW |

El pico optimizado es el de la semilla con la que se optimiza, y por eso sale más bajo que con otras.

En `charging_mix`, cargar en casa o en el trabajo da lo mismo en Oog in Al: ninguna de las 719 sesiones de trabajo en coche eléctrico cae dentro del barrio.

## 5. Qué no cambia

- El máximo de 14 personas por lugar de trabajo no se usaba y se ha quitado.
- En WP3, el tiempo del transporte actual incluye andar y el de las alternativas no. No lo he tocado: es una decisión del modelo.
- La optimización de velocidad, por sí sola, da resultados idénticos a los del código original en todos los casos comparados.

## 6. Comprobaciones y límites

- 16 pruebas automáticas superadas (`python -m unittest discover tests`).
- La suma de las celdas coincide con el total del barrio en la simulación de carga.
- La malla de 100 m está reconstruida, porque el mapa del JRC no está en el repositorio.
- Las cifras de las secciones 3 y 4 usan `results/100`, simulado con el modelo antiguo. Sirven para ver el efecto de cada arreglo, **no como resultados finales**.
- Sin probar: Windows y las descargas de OpenStreetMap. Annelinn y Aradas solo se han probado con datos simulados.
