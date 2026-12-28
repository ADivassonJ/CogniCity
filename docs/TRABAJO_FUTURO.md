# Trabajo futuro

Ideas anotadas para más adelante. **Ninguna está aplicada** en el modelo ni en los resultados actuales.

## 1. Reparto de los ciudadanos en hogares

La población (número de personas por edad y sexo) es el dato fiable y se respeta exactamente. La distribución de familias es orientativa: el reparto sigue los porcentajes de los arquetipos mientras quedan ciudadanos para formarlos y, cuando se acaban los niños, el resto pasa a hogares de una persona o sin hijos. Por eso el reparto final no sigue del todo los porcentajes de partida, que solo son una guía.

Para acercarlo habría que relajar la composición de los arquetipos (por ejemplo, permitir hijos jóvenes o adultos en casa). Eso cambia su definición, así que hay que decidirlo antes de tocar el código. Hay una prueba hecha en el commit `49e2a41`, deshecha después.

## 2. Límite de personas por lugar de trabajo

Una versión antigua limitaba a 14 las personas por lugar de trabajo. Ahora no hay límite. Si se retoma, conviene contar juntas las diez partes de la población y buscar capacidades por tipo de edificio.
