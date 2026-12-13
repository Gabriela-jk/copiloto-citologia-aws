# Copiloto de apoyo para citología

**Reto 1 – Copilotos inteligentes** · Hackathon AWS desde Cero (Código Facilito)

Una predicción numérica es difícil de interpretar. Este proyecto convierte la salida de un modelo en una **recomendación clara** con tres zonas: *riesgo alto*, *resultado no concluyente* y *riesgo bajo*, e indica qué variables influyeron.

> ⚠️ **Herramienta educativa.** Usa datos públicos y **no es un diagnóstico médico**. Ante cualquier duda, consulta a un profesional de la salud.

## Demo
- **App en línea:** https://be5xecfxv2h6zak2o3vvoc5s4a0dufjy.lambda-url.us-east-2.on.aws/
- **Video (≤ 5 min):** _pendiente: agregar enlace_

## Cómo funciona
![Arquitectura](docs/arquitectura.svg)

| Servicio de AWS | Uso |
|---|---|
| **Amazon SageMaker (Studio)** | Entrenamiento del modelo y generación de artefactos |
| **Amazon S3** | Almacena el modelo y su configuración |
| **AWS Lambda (URL de función)** | Sirve la página web y la API de predicción, sin servidores |
| **Amazon Bedrock (Amazon Ergo 1.0)** | Redacta una explicación en lenguaje claro a partir de la zona y las variables que más influyeron |

El modelo es una regresión logística de **6 variables** (radio, textura, puntos cóncavos, área y suavidad medios, y perímetro del valor más extremo). En Lambda la predicción se calcula con los coeficientes exportados (sin cargar scikit-learn), lo que mantiene la función ligera.

## Diseño de la recomendación
- **Riesgo alto** (probabilidad > 0.90): derivar pronto a un especialista.
- **No concluyente** (0.05 – 0.90): ampliar estudios.
- **Riesgo bajo** (< 0.05): seguimiento habitual; *no descarta la enfermedad*.

**Bedrock no decide nada:** la zona sale del modelo entrenado en SageMaker; Bedrock solo redacta la explicación (máx. 60 palabras, sin diagnóstico). Se le envían únicamente la zona y los nombres de las variables, nunca los valores ingresados. Si Bedrock no está disponible, la app muestra textos fijos y sigue funcionando; las explicaciones repetidas se reutilizan con una caché en memoria para limitar costos.

La zona "no concluyente" es deliberada: el modelo reconoce cuándo no está seguro. Los umbrales se eligieron con validación cruzada sobre los 569 casos: con 0.05, de 272 casos en riesgo bajo 2 eran malignos (~0.7 %), y ningún benigno quedó en riesgo alto. La app también muestra qué variables pesaron más.

## Datos
[Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast-cancer-wisconsin-diagnostic), UCI. Datos públicos y anonimizados; no se usa información personal.

## Estructura
- `notebook/` – entrenamiento y evaluación (SageMaker Studio)
- `lambda/` – función Lambda: `lambda_function.py`, `index.html`, `model_params.json`, `config.json`
- `docs/` – diagrama de arquitectura

## Despliegue
1. Entrenar en SageMaker Studio y guardar los artefactos en S3.
2. Crear una función Lambda (Python 3.12) y subir el contenido de `lambda/` como .zip.
3. Habilitar la URL de función (autenticación NONE).
4. Configurar la variable de entorno `BEDROCK_MODEL_ID` con el perfil de inferencia de Amazon Ergo 1.0 (`us.amazon.ergo-1.0`) y un tiempo de espera de 20 s.

## Limitaciones
Modelo simple entrenado con un dataset pequeño (569 muestras); sin validación clínica. La explicación generada con IA puede contener errores. Mejora futura: acotar el rol de Lambda solo a `bedrock:InvokeModel`. Uso exclusivamente educativo.
