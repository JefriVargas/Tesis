# Tesis I · Adaptación de ejercicios de rehabilitación de mano

Material de reproducción de la investigación de Jefri Vargas Fernández y Herbert Chumbe Ñahui, Universidad de Ingeniería y Tecnología. Los datos se generaron por simulación cinemática de cuatro ejercicios en OpenSim. La comparación principal mide con qué frecuencia cada política elige el mayor nivel que permite sostener tres ejecuciones satisfactorias. La evaluación con participantes corresponde a Tesis II.

## Datos

| Archivo | Contenido |
| --- | --- |
| `ampliacion_maximo_viable/resultados/decisiones.csv.gz` | 23.040 decisiones. Contiene 11.520 decisiones en sesiones completas y 11.520 recomendaciones en el banco común. |
| `ampliacion_maximo_viable/resultados/metricas_articulares.csv.gz` | 331.776 filas de 13.824 ejecuciones, con 24 coordenadas por ejecución. |
| `ampliacion_maximo_viable/resultados/resumen.csv` | Aciertos, evaluables, incertidumbre, ausencia de opción viable y éxito individual, por política y agrupación. |
| `ampliacion_maximo_viable/resultados/contrastes.csv` | Diferencias emparejadas por perfil e intervalos ajustados. |
| `ampliacion_maximo_viable/sensibilidad_final/` | 69.120 decisiones, resúmenes y contrastes de seis variantes del protocolo. |
| `nominal/` | Ciclos originales, exportaciones cinemáticas y auditoría de los cuatro movimientos nominales. |

En `decisiones.csv`, `nivel_recomendado` es la acción que se puntúa y `nivel_ejecutado` es el nivel que genera la transición del entorno. Pueden diferir en el banco común. `acierto_condicional` se calcula entre las decisiones con máximo viable resuelto. `tasa_exito_ejecucion` corresponde a las transiciones que cumplieron el umbral de calidad individual. Los campos de estado interno y referencia contrafactual se exportan para auditoría. El código de las políticas recibe el contexto observable y la retroalimentación de la interacción.

## Verificar los resultados archivados

Desde la raíz, con Python 3.11 o posterior, ejecute estos comandos.

~~~sh
python -B preparar_datos.py
python -B ampliacion_maximo_viable/auditar.py ampliacion_maximo_viable/resultados
python -B generar_tablas.py --out tablas
~~~

La auditoría principal revisa conteos, hashes, emparejamientos y clasificaciones de viabilidad. El manifiesto conserva los hashes originales y registra por separado los hashes de los metadatos JSON cuyas rutas locales se hicieron relativas. Los valores de los objetivos y los CSV se conservan. Para auditar los cuatro ciclos nominales se puede ejecutar `python -B nominal/auditar_datos.py` con NumPy, pandas, SciPy y Matplotlib. Ese script regenera las tablas y figuras de la auditoría nominal en esa carpeta.

## Repetir las corridas

Las corridas archivadas usaron Windows, Python 3.13.1, NumPy 2.5.5 y OpenSim 4.6 (`85aaf64`). El archivo `ampliacion_parametrizacion/requirements-opensim46.txt` fija versiones y hashes de las ruedas usadas. El modelo `.osim`, la geometría y los 12 objetivos se incluyen. El piloto permite comprobar el entorno antes de iniciar el ensayo completo.

~~~sh
python -m pip install -r ampliacion_parametrizacion/requirements-opensim46.txt
python -B ampliacion_maximo_viable/evaluar.py --project . --out ampliacion_maximo_viable/reproduccion_piloto --pilot --workers 2
python -B ampliacion_maximo_viable/evaluar.py --project . --out ampliacion_maximo_viable/reproduccion --workers 6
python -B ampliacion_maximo_viable/auditar.py ampliacion_maximo_viable/reproduccion
python -B ampliacion_maximo_viable/sensibilidad.py --project . --out ampliacion_maximo_viable/sensibilidad_repetida --workers 6
~~~

Cada corrida requiere una carpeta de salida nueva. La sensibilidad usa los resultados principales archivados tras ejecutar `preparar_datos.py`. Sus variantes de calidad y penalización simulan nuevas sesiones. Sus variantes de viabilidad reclasifican los bloques contrafactuales ya muestreados. Las versiones, los umbrales y las semillas se documentan en los manifiestos y `protocolo.json`.

Para citar el paquete, use los autores de `CITATION.cff` y el enlace permanente al commit consultado.
