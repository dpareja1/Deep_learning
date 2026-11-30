# Evento 3 · Parte A — Respuestas

**1. Partir una serie de tiempo**
- (a) Con la partición barajada, en prueba el MLP mejora a la línea base solo **0.05 °C** (2.57 frente a 2.62), no 0.14. Con la partición en el tiempo, la validación habría dicho que el MLP es **peor** (2.50 frente a 2.44, +0.06), y eso es lo que pasa en prueba (2.67 frente a 2.62).
- (b) Las ventanas vecinas se solapan (comparten 119 de 120 horas) y la serie está autocorrelacionada. Al barajar, en validación caen ventanas casi idénticas a las de entrenamiento, del mismo periodo, así que la validación mide memoria del periodo, no generalización al futuro.
- (c) Con la de entrenamiento, **8.82 °C**. Usar la media de toda la serie mete información del periodo de validación y prueba (del futuro), y eso es una fuga.

**2. El gradiente a lo largo de la ventana**
- (a) **B es la RNN simple.** Su gradiente cae exponencialmente: ≈10⁻³ en la última hora, ≈10⁻¹² hacia 45 h y <10⁻²⁴ antes de 100 h. Sale del producto repetido de jacobianos (W_hhᵀ·diag(tanh′)), con norma menor que 1 en cada paso.
- (b) La **celda de memoria con actualización aditiva**, c_t = f⊙c_{t−1} + i⊙g. Con la compuerta de olvido cerca de 1, el gradiente pasa casi sin atenuarse (A y C se mantienen ≈10⁻⁶–10⁻⁵ en toda la ventana).
- (c) La RNN en la práctica solo usa las últimas ~24 h: el gradiente de horas más lejanas es ≈0, por eso 120 h y 24 h dan lo mismo (2.33). La LSTM casi no le gana (2.32) porque en esta tarea la información útil está en las horas recientes (y el ciclo diario): no hace falta memoria larga.

**3. Barajar las palabras**
- (a) **Y**: 0.854 con y sin barajar. El promedio de embeddings es una suma, que no depende del orden, así que da *exactamente* la misma salida para cualquier permutación.
- (b) Para el sentimiento en IMDB el orden aporta poco. La bolsa, que lo ignora, es la mejor (0.854). Los modelos que usan el orden pierden al barajar (X −0.045, Z −0.019), pero aun con orden no superan a la bolsa: lo que decide es casi siempre *qué* palabras aparecen.
- (c) GloVe se entrenó con co-ocurrencias en texto general: "good" y "bad" aparecen en contextos parecidos y quedan cerca. Al ajustarlos a IMDB, los vectores se mueven para separar la polaridad, que es lo que importa en esta tarea (0.753 → 0.859).

**4. El cuello de botella del seq2seq**
- (a) Recibe solo el **último estado oculto** del encoder: un vector de tamaño d con toda la frase comprimida. Con d=24 no cabe toda la información (exacta 0.004); con d=96 sí (1.000).
- (b) La entrada empieza por el día, sigue el mes y termina con el año. El estado final recuerda mejor lo último leído (el año) y olvida el inicio. Además, el día es lo último que se escribe en la salida y lo primero de la entrada: la mayor distancia.
- (c) Con atención, en cada paso el decoder lee **todos** los estados del encoder con pesos propios (un contexto distinto por paso). Al escribir el día puede mirar directamente la palabra del día: desaparece el cuello de botella.

**5. Máscaras y posiciones**
- (a) **P = causal + relleno**: es triangular inferior ("me" atiende solo a sí mismo con 1.00) y las columnas [PAD] están en 0. **Q = ninguna**: las columnas [PAD] tienen peso (banco→[PAD] 0.31). **R = solo relleno**: las columnas [PAD] están en 0.00, pero se mira al futuro (me→el 0.29).
- (b) Las palabras reales reparten atención entre los [PAD]. La salida de una frase depende de cuánto relleno le tocó en el lote, así que la misma frase da resultados distintos según con qué otras frases se agrupe.
- (c) Sin posiciones, la autoatención es **equivariante a permutaciones**: opera sobre un conjunto, y reordenar la entrada solo reordena la salida (9·10⁻⁸ es error numérico). Con posiciones, cada embedding depende de su lugar (0.23). Sin ellas, «el perro mordió al hombre» y «el hombre mordió al perro» tienen las mismas representaciones (permutadas) y el modelo no puede saber quién mordió a quién.

**6. El Transformer de las fechas y su costo**
- (a) Sin posición, la entrada es una "bolsa" de tokens. El mes es una palabra única («mayo»), que identifica el valor sin importar dónde esté. Los dígitos del año son tokens sueltos que se repiten («2 0 2 6» tiene dos "2"): sin posición no se sabe cuál va en cada lugar. Las primeras cifras casi siempre son «2 0» (0.99), pero las dos últimas quedan ambiguas (0.72 y 0.67).
- (b) La matriz de atención es T×T: al duplicar T, la memoria crece **×4**. Con T = 4 096 ocuparía **256 MB**.
- (c) 4·(64·64 + 64) = **16 640** parámetros. **No** cambia con T: los pesos se comparten en todas las posiciones.

**7. La pérdida del ajuste supervisado**
- (a) Solo las **naranjas** (respuesta y fin). En el uso real, la plantilla y la pregunta siempre vienen dadas: el modelo solo tiene que aprender a escribir la respuesta y a detenerse. SFT optimiza **2.82**.
- (b) Perplejidad ≈ **7.8 → 6.7**. En promedio, el modelo está tan indeciso como si eligiera al azar entre ~7.8 tokens (antes) y ~6.7 (después) en cada posición de la respuesta.
- (c) Aprendió el **formato**: responder dentro de la plantilla y terminar con el token de fin (se detiene en 9 de 12 frente a 2). No aprendió **conocimiento**: 250 pasos enseñan comportamiento, no hechos, y sigue alucinando («Ballena: aves»).
- (d) **No.** J está en nats *por token*, y otro tokenizador parte el texto en otras unidades (más o menos tokens, más fáciles o difíciles de predecir). Habría que normalizar por carácter o byte (bits por byte) o comparar con métricas de la tarea.

**8. Elegir cómo usar un modelo preentrenado**
- (a) La compra el **preentrenamiento**: el conocimiento del lenguaje que DistilBERT aprendió de un corpus enorme. La LSTM tiene que aprender el idioma desde cero con 2 000 reseñas.
- (b) El [CLS] de un DistilBERT congelado no se entrenó para el sentimiento: sus características no son linealmente separables para esta tarea, y la sonda (769 parámetros) solo puede trazar un hiperplano. Ajustar (completo o con LoRA) adapta las representaciones internas a la tarea.
- (c) Elegiría **LoRA sobre un encoder preentrenado en español (o multilingüe/clínico)**: un mismo modelo base congelado con un adaptador + cabeza por cada una de las 3 tareas (pocos MB cada uno, cabe de sobra en 16 GB). Cambiaría el modelo inglés por uno en español, haría la partición **por paciente** para evitar fugas y usaría validación cruzada (800 notas son pocas), reportando el F1 macro. Línea base: el mismo modelo **congelado + sonda logística** (y TF-IDF + regresión logística).
