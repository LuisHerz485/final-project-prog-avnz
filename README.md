# Análisis de sentimientos y valoración en reseñas de productos

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Lint](https://img.shields.io/badge/lint-Ruff-informational)
![Tipado](https://img.shields.io/badge/tipado-mypy%20strict-informational)

**Tema 2 · Grupo 4**

¿Se puede saber si una opinión es positiva leyendo solo el texto de la reseña? Este
proyecto analiza 48.076 reseñas únicas de productos de Amazon para medir la relación
entre lo que escriben los clientes y la calificación que otorgan, y entrena dos modelos
que separan las opiniones **positivas** (4–5 estrellas) de las **negativas/neutras**
(1–3 estrellas).

**Resultados principales**

- El texto predice bien la polaridad: la regresión logística alcanza un **ROC-AUC de
  0,909** y Naive Bayes Multinomial, de 0,900.
- La longitud de la reseña y la polaridad **están asociadas** (p < 0,001): las reseñas
  largas son negativas con mayor frecuencia, aunque el efecto global es pequeño.
- Detectar opiniones negativas sigue siendo difícil: el mejor modelo identifica el 58 %.

## Contenido

1. [Entregables](#entregables)
2. [Cómo ejecutar el proyecto](#cómo-ejecutar-el-proyecto)
3. [Datos](#datos)
4. [Diccionario de datos](#diccionario-de-datos)
5. [Metodología](#metodología)
6. [Decisiones analíticas](#decisiones-analíticas)
7. [Resultados](#resultados)
8. [Conclusiones](#conclusiones)
9. [Limitaciones](#limitaciones)
10. [Estructura y calidad del código](#estructura-y-calidad-del-código)
11. [Autoría y licencia de los datos](#autoría-y-licencia-de-los-datos)

## Entregables

| Entregable | Ubicación |
|---|---|
| Cuaderno ejecutable para Google Colab | [`notebooks/analisis_sentimientos.ipynb`](notebooks/analisis_sentimientos.ipynb) |
| Diccionario de datos | [En este documento](#diccionario-de-datos) |
| Panel interactivo en HTML | [`reports/figures/index.html`](reports/figures/index.html) |
| Metodología, decisiones y conclusiones | Este documento |
| Artículo científico (IMRyD, APA 7) | [`docs/articulo_cientifico.docx`](docs/articulo_cientifico.docx) |
| Presentación (23 diapositivas) | [PowerPoint](docs/presentacion.pptx) y [PDF](docs/presentacion.pdf) |
| Guía de exposición | [`docs/guia_exposicion.docx`](docs/guia_exposicion.docx) |

GitHub muestra los HTML como código. Para usar el panel, descarga el repositorio y abre
`reports/figures/index.html` en un navegador. Funciona sin conexión si se conserva
`plotly.min.js` en la misma carpeta.

## Cómo ejecutar el proyecto

### Opción A: Google Colab

1. Abre [Google Colab](https://colab.research.google.com) y elige **Archivo → Subir
   notebook**.
2. Selecciona `notebooks/analisis_sentimientos.ipynb`.
3. Pulsa **Entorno de ejecución → Ejecutar todo**.

El cuaderno es autocontenido: incluye todas las funciones y descarga los datos
automáticamente, sin cuenta de Kaggle.

### Opción B: entorno local

Requiere Python 3.12. Desde la raíz del repositorio, en macOS o Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python scripts/build_notebook.py
```

El último comando ensambla el cuaderno, lo ejecuta completo y regenera los gráficos
HTML. La primera vez descarga unos 17 MB, que ocupan cerca de 400 MB al descomprimirse.

### Reproducibilidad

La semilla es fija (`42`) y `requirements.txt` contiene las versiones exactas con las
que se obtuvieron las cifras de este documento. Con otras versiones, como las que
incluya Colab, la partición de los datos puede cambiar y las métricas variar
ligeramente. Por ejemplo, con scikit-learn 1.6.1 la regresión logística obtuvo un
ROC-AUC de 0,916.

## Datos

**Fuente:** [Consumer Reviews of Amazon Products](https://www.kaggle.com/datasets/datafiniti/consumer-reviews-of-amazon-products),
publicado por Datafiniti en Kaggle. Se utilizan sus tres archivos:

| Archivo | Filas |
|---|---:|
| `1429_1.csv` | 34.660 |
| `Datafiniti_Amazon_Consumer_Reviews_of_Amazon_Products.csv` | 5.000 |
| `Datafiniti_Amazon_Consumer_Reviews_of_Amazon_Products_May19.csv` | 28.332 |
| **Total** | **67.992** |
| Sin texto o sin calificación | −34 |
| Repetidas | −19.882 |
| **Reseñas únicas analizadas** | **48.076** |

Las reseñas están en inglés, abarcan de febrero de 2009 a marzo de 2019 y corresponden
a 86 identificadores de producto. Aunque los productos son de Amazon, la mayoría de las
opiniones se publicaron en otra tienda:

| Tienda | Reseñas | Negativas/neutras | Mediana de palabras |
|---|---:|---:|---:|
| BestBuy | 37.256 | 6,4 % | 21 |
| Amazon | 10.637 | 14,3 % | 10 |
| Otra | 183 | 8,2 % | 30 |

Los CSV no se incluyen en el repositorio por su tamaño; el código los descarga en
`data/raw/`.

## Diccionario de datos

### Variables originales

| Variable | Columna en Kaggle | Tipo | Descripción |
|---|---|---|---|
| `product_id` | `id` | texto | Identificador del producto |
| `product_name` | `name` | texto | Nombre del producto; «Desconocido» si no pudo recuperarse |
| `review_date` | `reviews.date` | fecha (UTC) | Fecha de la reseña |
| `recommended` | `reviews.doRecommend` | categórica | Si el cliente recomienda el producto: `true`, `false` o `desconocido` |
| `helpful_votes` | `reviews.numHelpful` | numérica | Votos de utilidad recibidos |
| `rating` | `reviews.rating` | numérica (1–5) | Calificación en estrellas; origen de la variable objetivo |
| `source_urls` | `reviews.sourceURLs` | texto | Direcciones donde se publicó la reseña |
| `review_text` | `reviews.text` | texto | Cuerpo de la reseña; única fuente de los predictores |
| `review_title` | `reviews.title` | texto | Título; solo se usa para detectar duplicados |
| `username` | `reviews.username` | texto | Usuario; solo se usa para detectar duplicados |

### Variables derivadas

| Variable | Tipo | Descripción |
|---|---|---|
| `source_file` | texto | Archivo CSV de procedencia |
| `source` | categórica | Tienda: `BestBuy`, `Amazon` u `Otra` |
| `is_positive` | binaria | **Variable objetivo:** 1 si `rating` es 4 o 5; 0 si es 1, 2 o 3 |
| `polarity` | categórica | Etiqueta legible de `is_positive`: `Positiva` o `Negativa/Neutra` |
| `word_count` | entera | Número de palabras de la reseña |
| `word_count_wins` | numérica | `word_count` limitado al percentil 99 (154 palabras) |
| `log_words` | numérica | log₂(`word_count` + 1); escala usada en la inferencia |
| `helpful_votes_wins` | numérica | `helpful_votes` limitado al percentil 99 (4 votos) |
| `length_group` | ordinal | Cuartil de longitud: Q1 (1–12 palabras), Q2 (13–19), Q3 (20–33) y Q4 (34 o más) |
| `model_text` | texto | Tokens que recibe TF-IDF, ya normalizados y filtrados |

## Metodología

```mermaid
flowchart LR
    A[Carga de 3 CSV] --> B[Limpieza]
    B --> C[Análisis exploratorio]
    C --> D[Procesamiento de texto]
    D --> E[Inferencia estadística]
    E --> F[Modelado]
    F --> G[Evaluación]
```

### 1. Limpieza

- **Duplicados:** se eliminan las filas con el mismo texto, título y usuario, sin
  distinguir mayúsculas ni espacios.
- **Imputación:** depende del significado de cada ausencia.

| Variable | Ausentes antes | Tratamiento |
|---|---:|---|
| `rating`, `review_text` | 34 filas | Se elimina la fila: son el objetivo y el predictor |
| `recommended` | 18,9 % | Categoría `desconocido` |
| `helpful_votes` | 18,7 % | Mediana |
| `product_name` | 9,9 % | Nombre de otra fila con el mismo `product_id`; si no existe, «Desconocido» |
| `review_title` | 0,03 % | Texto vacío |
| `review_date`, `username` | < 0,1 % | Sin imputar: no intervienen en la inferencia ni en los modelos |

- **Outliers:** con el criterio de Tukey (Q3 + 1,5 · IQR), el 7,6 % de las reseñas tiene
  una longitud atípica. Son opiniones reales, así que no se borran: se usan la
  winsorización al percentil 99 en los gráficos descriptivos y el logaritmo en la
  inferencia.

### 2. Análisis exploratorio

Gráficos interactivos con Plotly Express y estáticos con Seaborn sobre calificaciones,
longitud, tienda y evolución mensual.

### 3. Procesamiento de texto

1. **Normalización:** minúsculas, entidades HTML, URL y contracciones (`don't` → `do not`).
2. **Tokenización:** palabras alfabéticas de dos letras o más.
3. **Filtrado:** se quitan las palabras vacías y se conservan las que cambian el
   sentido, como `not`, `never` y `but`.
4. **Vectorización TF-IDF:** unigramas y bigramas presentes en al menos tres reseñas. Se
   ajusta dentro de cada *pipeline*, solo con datos de entrenamiento.

### 4. Inferencia estadística

- **H₀:** la longitud de la reseña y la polaridad de la calificación son independientes.
- **H₁:** existe asociación entre ambas.

Con α = 0,05 se aplican tres enfoques complementarios:

| Técnica | Qué aporta |
|---|---|
| Chi-cuadrado, con corrección de Holm y V de Cramér | Asociación entre cuartiles de longitud y polaridad, global y por tienda |
| Permutación (5.000 repeticiones), simple y estratificada por tienda | Contraste sin suponer normalidad |
| Regresión logística explicativa con errores robustos | Magnitud del efecto, con y sin ajuste por tienda |

### 5. Modelado y evaluación

- **Partición 80/20** estratificada: 38.433 reseñas de entrenamiento y 9.609 de prueba.
  Se excluyen 34 reseñas que quedan sin ninguna palabra útil tras el procesamiento.
- **Modelos:** Naive Bayes Multinomial y regresión logística con regularización L2 y
  clases ponderadas.
- **Hiperparámetros:** validación cruzada de 5 pliegues, optimizando ROC-AUC. Ambos
  modelos eligieron unigramas y bigramas, con α = 0,1 en Naive Bayes y una intensidad de
  regularización de 1 en la regresión logística.
- **Umbral de decisión:** el que maximiza el F1 macro con predicciones fuera de muestra
  del entrenamiento.
- **Evaluación final:** matriz de confusión, curva ROC-AUC e intervalos de confianza por
  *bootstrap* (1.000 repeticiones).

## Decisiones analíticas

| Decisión | Motivo |
|---|---|
| Unir los tres archivos | Aporta más opiniones negativas, que son la clase escasa |
| Mantener textos iguales de usuarios distintos | Muchas personas escriben solo «good»: son opiniones legítimas |
| No separar textos idénticos entre entrenamiento y prueba | El modelo podría memorizar la respuesta e inflar las métricas |
| No usar el título como predictor | 4.385 títulos mencionan las estrellas («Five Stars») y revelan la etiqueta |
| Borrar del texto menciones como «5 stars» | Mismo motivo: evitar la fuga de información |
| Conservar las negaciones | «not good» y «good» significan lo contrario |
| Controlar por tienda en la inferencia | Las tiendas difieren en longitud y en negatividad: es una variable de confusión |
| No usar la exactitud como métrica principal | Responder siempre «positiva» ya acierta el 92 % |
| Agrupar las 3 estrellas con las negativas | Lo establece el enunciado: positivas frente a negativas/neutras |

## Resultados

### Distribución de calificaciones

![Distribución de calificaciones](reports/figures/01_calificaciones.png)

El 91,8 % de las reseñas son positivas y el 8,2 %, negativas o neutras. Este desbalance
condiciona la elección de métricas y del umbral.

### Longitud y polaridad

![Opiniones negativas por cuartil de longitud y tienda](reports/figures/04_negativas_por_longitud.png)

**Prueba Chi-cuadrado** (3 grados de libertad)

| Muestra | n | χ² | p ajustado (Holm) | V de Cramér |
|---|---:|---:|---:|---:|
| Global | 48.076 | 474,7 | < 0,001 | 0,099 |
| BestBuy | 37.256 | 298,7 | < 0,001 | 0,090 |
| Amazon | 10.637 | 476,4 | < 0,001 | 0,212 |

**Prueba de permutación** (diferencia de medias de `log_words`, negativas menos positivas)

| Versión | Diferencia | p |
|---|---:|---:|
| Simple | 0,42 | 0,0002 |
| Estratificada por tienda | 0,61 | 0,0002 |

**Regresión logística explicativa** (efecto aproximado de duplicar la longitud)

| Modelo | *Odds ratio* de opinión negativa/neutra | IC 95 % |
|---|---:|---:|
| Sin ajustar | 1,36 | 1,32–1,40 |
| Ajustado por tienda | 1,50 | 1,46–1,54 |

Las tres técnicas coinciden y se **rechaza H₀**. Al controlar por tienda la relación se
refuerza: las reseñas de Amazon son a la vez más cortas y más negativas, lo que ocultaba
parte del efecto.

### Modelos predictivos

| Métrica (conjunto de prueba) | Referencia: siempre «positiva» | Naive Bayes | Regresión logística |
|---|---:|---:|---:|
| **ROC-AUC** | 0,500 | 0,900 | **0,909** |
| IC 95 % del ROC-AUC | – | 0,887–0,911 | 0,897–0,921 |
| F1 macro | 0,479 | 0,764 | **0,776** |
| Exactitud | 0,918 | 0,929 | **0,934** |
| Exactitud balanceada | 0,500 | 0,764 | **0,772** |
| Precisión, negativa/neutra | 0,000 | 0,565 | **0,598** |
| Sensibilidad, negativa/neutra | 0,000 | 0,568 | **0,579** |
| Precisión media (AP), negativa/neutra | 0,082 | 0,592 | **0,621** |

La ventaja de la regresión logística en ROC-AUC es pequeña, pero su intervalo no incluye
el cero: 0,009 (IC 95 %: 0,003–0,016).

![Curva ROC](reports/figures/06_curva_roc.png)

![Matrices de confusión](reports/figures/08_matrices_confusion.png)

### Palabras con más peso

![Términos con mayor peso en la regresión logística](reports/figures/07_terminos.png)

Los coeficientes son interpretables. «not», «slow» y «returned» inclinan la predicción
hacia lo negativo; «great», «love» y «awesome», hacia lo positivo. El bigrama «not
disappointed» aparece como positivo, lo que muestra la utilidad de conservar las
negaciones.

### Gráficos interactivos

| Archivo | Contenido |
|---|---|
| [`index.html`](reports/figures/index.html) | Panel con todos los gráficos |
| [`01_calificaciones.html`](reports/figures/01_calificaciones.html) | Distribución de calificaciones |
| [`02_longitud_polaridad.html`](reports/figures/02_longitud_polaridad.html) | Longitud por polaridad |
| [`03_evolucion_mensual.html`](reports/figures/03_evolucion_mensual.html) | Opiniones negativas por mes |
| [`04_negativas_por_longitud.html`](reports/figures/04_negativas_por_longitud.html) | Opiniones negativas por longitud y tienda |
| [`05_permutacion.html`](reports/figures/05_permutacion.html) | Distribución nula de la prueba de permutación |
| [`06_curva_roc.html`](reports/figures/06_curva_roc.html) | Curvas ROC |
| [`07_terminos.html`](reports/figures/07_terminos.html) | Términos con más peso |
| [`08_matrices_confusion.html`](reports/figures/08_matrices_confusion.html) | Matrices de confusión |

## Conclusiones

1. **El contenido textual refleja la calificación.** Con solo el cuerpo de la reseña,
   ambos modelos rondan un ROC-AUC de 0,90.
2. **La regresión logística es el mejor modelo,** aunque por poco. Naive Bayes es una
   alternativa competitiva.
3. **Las reseñas largas tienden a ser más críticas.** La asociación es significativa y se
   mantiene en BestBuy y en Amazon, pero la longitud por sí sola no basta para clasificar.
4. **La procedencia de los datos importa.** Ignorar la tienda habría llevado a subestimar
   la relación entre longitud y polaridad.

## Limitaciones

- El mejor modelo deja sin detectar el 42 % de las opiniones negativas/neutras, y cerca
  del 40 % de sus alertas son falsas.
- Los datos son observacionales: muestran asociación, no causalidad.
- Los productos son casi todos de marcas de Amazon y los textos están en inglés, por lo
  que los resultados no se generalizan a otros catálogos o idiomas.
- La tienda se confunde en parte con el tipo de producto: el 94 % de las reseñas de
  Amazon son de pilas, mientras que en BestBuy predominan las tabletas.
- Las reseñas de 3 estrellas son ambiguas y dificultan la separación de clases.
- El nombre del producto no pudo recuperarse en el 10,8 % de las reseñas. No afecta a los
  resultados, porque no se usa en la inferencia ni en los modelos.

## Estructura y calidad del código

```text
├── docs/                             # Artículo, presentación y guía de exposición
├── notebooks/
│   ├── analisis_sentimientos.ipynb   # Cuaderno final, ya ejecutado
│   └── template.py                   # Plantilla: narrativa y orden del análisis
├── reports/figures/                  # Gráficos HTML y vistas previas PNG
├── scripts/build_notebook.py         # Ensambla y ejecuta el cuaderno
├── src/review_sentiment/
│   ├── config.py                     # Parámetros, rutas y colores
│   ├── data.py                       # Descarga y carga
│   ├── cleaning.py                   # Duplicados, imputación y outliers
│   ├── text.py                       # Normalización y tokenización
│   ├── inference.py                  # Pruebas estadísticas
│   ├── modeling.py                   # Entrenamiento y evaluación
│   ├── plots.py                      # Visualizaciones
│   └── report.py                     # Panel y páginas HTML
├── tests/                            # Pruebas automáticas
├── pyproject.toml                    # Dependencias y configuración de herramientas
└── requirements.txt                  # Versiones exactas
```

El código vive en `src/` y el cuaderno se genera a partir de él. Para cambiar algo, edita
`src/` o `notebooks/template.py` y ejecuta `python scripts/build_notebook.py`; los cambios
hechos directamente en el `.ipynb` se pierden al regenerarlo. Las vistas previas PNG no se
actualizan con ese comando.

Todas las funciones están tipadas y documentadas. Para comprobar la calidad:

```bash
ruff check .                               # Lint
ruff format --check .                      # Formato
mypy                                       # Tipado estricto
pytest                                     # Pruebas
python scripts/build_notebook.py --check   # Cuaderno sincronizado con src/
```

## Autoría y licencia de los datos

**Universidad Nacional del Callao**\
Curso: Programación, Estadística y Analítica de Datos

**Integrantes del Grupo 4**

- Hernandez Albia, Luis Alberto Junior
- Moya Rodriguez, Adrian Enrique
- Olivera Goicochea, Juan Carlos
- Tamay Muñoz, Anali
- Pazos Quispe, Carlos Eduardo
- Guillen Zegarra, Wilfredo
- Collantes Garcia, Walter Antonio

El dataset pertenece a Datafiniti y se distribuye en Kaggle con licencia
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), que exige
atribución y no permite el uso comercial.
