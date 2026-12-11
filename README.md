# HPC-2026

Clasificación de personas en dos equipos según el color de su camisa:

- **HPC**: lila.
- **Big Data**: teal / verde azulado.

El proyecto tiene dos partes independientes:

1. **Preparación de datos** (`features.py`): extracción de parches de pecho
   (`crops`), división por foto (`split`) y aumento de datos de entrenamiento
   (`augment`).
2. **Entrenamiento** (`train.py`): clasificación de los recortes por color en
   `hpc`, `bigdata` o `ninguno`, con una ANN de PyTorch y una SVM de
   scikit-learn, incluyendo barridos de hiperparámetros con W&B.

## Requisitos

- Python 3.10 o superior.
- Dependencias declaradas en `requirements.txt`:
  `ultralytics`, `opencv-python`, `numpy`, `PyYAML`, `pytest`, `torch`,
  `scikit-learn`, `wandb` y `joblib`.

## Instalación

Desde la raíz del repositorio:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Si tu entorno ya tiene el comando `python`, podés usar directamente
`python` en lugar de `python3`.

## Uso de la app web

Interfaz web (React + Vite) y API (FastAPI) que detectan personas en una foto
o en la cámara y clasifican su equipo con tres modelos: ANN, SVM y HSV.

### Qué hay que tener instalado

| Herramienta | Versión | Para qué |
|---|---|---|
| Python | 3.10 o superior | API y modelos |
| Node.js + npm | Node 20.19+ o 22.12+ | Frontend (Vite 8) |
| Navegador moderno | Chrome, Edge, Firefox o Safari | Usar la app |
| Cámara web | opcional | Modo "En vivo" |
| Internet | solo la primera vez | Descarga `yolov8s-pose.pt` (~23 MB) si no está en la raíz del proyecto |

Los modelos entrenados ya vienen en `models/` (`ann.pt`, `svm.joblib`,
`normalizer.json`); no hace falta entrenar para probar la app.

### Instalación

Desde la raíz del repositorio:

```bash
# Backend (instala torch y ultralytics: tarda y pesa algo de GB)
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Frontend
cd frontend
npm install
```

### Ejecutar

Hacen falta **dos terminales abiertas a la vez**:

```bash
# Terminal 1: API en http://localhost:8000 (desde la raíz del repo)
.venv/bin/python -m uvicorn api:app --port 8000 --reload

# Terminal 2: frontend en http://localhost:5173
cd frontend
npm run dev
```

Espera el mensaje `Application startup complete` de uvicorn (carga y calienta
los tres modelos) y abre `http://localhost:5173`. El frontend reenvía las
llamadas a la API por medio del proxy de `frontend/vite.config.js`.

### Cómo se usa

1. En la intro pulsa **Empezar**. El menú superior tiene Inicio, Imagen, En vivo y Entrenamiento.
2. **Imagen**: pulsa "+ Agregar imágenes" y elige una o varias fotos. Cada una se analiza y aparece en la galería; haz clic en una para ver su clasificación. Con la **×** de la esquina se elimina una imagen.
3. **En vivo**: acepta el permiso de la cámara. El reconocimiento corre continuamente y dibuja una caja con la etiqueta sobre cada persona. "Pausar reconocimiento" lo detiene y "Capturar a la galería" guarda el frame actual.
4. **Entrenamiento**: fotos del dataset usado para entrenar y validar.

Para cada persona detectada, la tabla muestra la etiqueta y la confianza de ANN,
SVM y HSV, y debajo el tiempo de inferencia y la latencia de cada modelo. Si la
confianza de la ANN o el SVM queda por debajo de `inference.min_confidence`
(0.7 en `config.yaml`), reportan **revisar** en vez de `hpc` o `bigdata`. El
HSV usa su propio umbral de color (`color.min_frac`).

### Problemas comunes

- **Error 502 o "Error en la clasificación"**: la API no está corriendo. Revisa la Terminal 1.
- **Las tablas salen vacías**: la API es una versión anterior; reiníciala (con `--reload` se recarga sola).
- **"No se pudo acceder a la cámara"**: da permiso a la cámara. El navegador solo la permite en `localhost` o HTTPS, así que abrir la app desde otra máquina por IP no activa la cámara; el modo Imagen sí funciona.
- **Puerto ocupado**: cambia `--port` en uvicorn y el destino en `frontend/vite.config.js`.
- **`ModuleNotFoundError`**: usa el Python del `.venv`, no el del sistema.

## Datos de entrada

Colocá las fotos grupales en `data/`. Se aceptan archivos `.jpg`, `.jpeg` y
`.png`, sin distinguir mayúsculas. La ruta se puede cambiar desde
`config.yaml`:

```yaml
paths:
  input_dir: data
  output_dir: dataset
  crops_dir: dataset/crops
  models_dir: models
```

La primera vez, Ultralytics descargará automáticamente el modelo
`yolov8s-pose.pt` indicado en `config.yaml`.

## Ejecución del pipeline

La CLI tiene cuatro modos:

```bash
python features.py crops
python features.py split
python features.py augment
python features.py all
```

### 1. Extracción de recortes: `crops`

```bash
python features.py crops
```

Esta etapa:

1. Detecta personas y keypoints de hombros con el modelo de pose.
2. Recorta la zona del pecho de cada persona.
3. Etiqueta el recorte como `hpc`, `bigdata` o `revisar` según el color HSV.
4. Guarda los parches normalizados a `96x96` píxeles.
5. Genera imágenes de depuración con los parches dibujados.

Salidas:

```text
dataset/
├── crops/
│   ├── hpc/
│   ├── bigdata/
│   └── revisar/
└── debug/
```

En las imágenes de depuración:

- Los parches `hpc` se dibujan en magenta.
- Los parches `bigdata` se dibujan en teal.
- Los parches `revisar` se dibujan en rojo.

**Paso manual recomendado:** revisar `dataset/crops/revisar/` y mover o borrar
los recortes mal etiquetados antes de continuar con `split`.

### 2. División por foto: `split`

```bash
python features.py split
```

Esta etapa:

1. Toma las clases de `config.classes` cuyas carpetas existan en
   `dataset/crops/`.
2. Ignora la carpeta `revisar`.
3. Agrupa los recortes por foto de origen, usando `group_of()`.
4. Divide **por foto**, nunca por recorte individual, para evitar filtración
   de datos entre train, val y test.
5. Copia los recortes a `dataset/splits/<partición>/<clase>/`.
6. Escribe `dataset/splits/splits.json` con la asignación de cada foto y la
   semilla utilizada.

Salida:

```text
dataset/splits/
├── train/
├── val/
├── test/
└── splits.json
```

Si hay menos de tres fotos de origen, la etapa termina con un mensaje claro
explicando que no se puede particionar por foto.

### 3. Aumento de datos: `augment`

```bash
python features.py augment
```

Esta etapa:

1. Lee únicamente `dataset/splits/train/`.
2. Genera `copies_per_crop` copias aumentadas por recorte.
3. Guarda las copias en `dataset/splits/train_aug/<clase>/`.

**Nunca modifica ni genera copias para `val` o `test`.**

Salida:

```text
dataset/splits/train_aug/
├── hpc/
└── bigdata/
```

### Ejecutar todo junto: `all`

```bash
python features.py all
```

Ejecuta `crops → split → augment` de forma consecutiva, sin pausa para la
revisión manual. Para aprovechar la revisión de `dataset/crops/revisar/`, es
recomendable ejecutar las etapas por separado.

## Entrenamiento de modelos

`train.py` entrena dos clasificadores para las clases configuradas en
`config.yaml` (`hpc = 0`, `bigdata = 1`, `ninguno = 2`):

- **ANN**: red neuronal de PyTorch con softmax en inferencia.
- **SVM**: `SVC(probability=True)` de scikit-learn.

### Flujo de datos de `train.py`

`train.py` es independiente de las etapas `split` y `augment` de `features.py`:

- Lee los recortes directamente desde `paths.crops_dir`
  (`dataset/crops/<clase>/`).
- Crea su propia partición **por recorte**, estratificada por clase, y la
  guarda en `models/splits.json`.
- Reutiliza esa partición en las siguientes ejecuciones. Si el archivo no
  existe, lo crea con la semilla y proporciones de `config.yaml`.
- Calcula la normalización HSV solo con train y la guarda en
  `models/normalizer.json`.
- Aplica aumento solo a train, en memoria. Validación usa únicamente el
  recorte original.
- **Nunca carga ni evalúa las imágenes de test**; solo cuenta cuántas hay para
  mostrar el resumen de la partición.

Por lo tanto, para entrenar con `train.py` basta con tener los recortes en:

```text
dataset/crops/
├── hpc/
├── bigdata/
└── ninguno/
```

No es necesario ejecutar `python features.py split` ni
`python features.py augment` antes de `train.py`.

### CLI de entrenamiento

```bash
python train.py \
  [--config config.yaml] \
  [--model ann|svm|all] \
  [--mode single|sweep|final] \
  [--wandb online|offline|disabled] \
  [--count N]
```

- `--config`: configuración YAML. Por defecto, `config.yaml`.
- `--model`: modelo a ejecutar. `all` ejecuta ANN y SVM.
- `--mode`: tipo de ejecución (ver abajo).
- `--wandb`: modo de Weights & Biases. Si se omite, usa `wandb.mode` de
  `config.yaml`.
- `--count`: número de corridas del barrido. Sobrescribe
  `sweep.count.<modelo>`.

### Modo `single`

Entrena una sola vez con los valores de `ann.defaults` o `svm.defaults`:

```bash
python train.py --config config.yaml --model ann --mode single
python train.py --config config.yaml --model svm --mode single
python train.py --config config.yaml --model all --mode single
```

### Modo `sweep`

Ejecuta el barrido definido en `config.yaml`:

```bash
# ANN: 30 corridas (o las que indique sweep.count.ann)
python train.py --config config.yaml --model ann --mode sweep --count 30

# SVM: recorre todo el grid de sweep.svm
python train.py --config config.yaml --model svm --mode sweep
```

Al terminar, se elige la mejor corrida por `val/macro_f1` y se guarda en:

```text
models/best_ann.yaml
models/best_svm.yaml
```

Para probar el flujo de W&B con una sola corrida:

```bash
python train.py --config config.yaml --model ann --mode sweep --count 1 --wandb online
```

### Modo `final`

Entrena con los hiperparámetros ganadores de `models/best_<modelo>.yaml` y
guarda los artefactos listos para la demo:

```bash
python train.py --config config.yaml --model all --mode final
```

Este modo requiere haber ejecutado antes el barrido correspondiente. No vuelve
a evaluar test.

### Weights & Biases

Instalación y autenticación (una sola vez):

```bash
source .venv/bin/activate
wandb login
```

La configuración del proyecto está en `config.yaml`:

```yaml
wandb:
  mode: online
  entity: null
  project: hcp-2026
  groups:
    ann: ann-sweep
    svm: svm-sweep
```

- `mode: online`: usa `wandb.sweep()` y `wandb.agent()`.
- `mode: offline`: busca localmente y cada trial se registra como corrida
  offline en `./wandb/`. Sincroniza después con:
  ```bash
  wandb sync wandb/offline-run-*
  ```
- `mode: disabled`: no usa W&B; guarda solo los CSV locales.
- Si W&B no está instalado, no hay sesión iniciada o falla la red, el
  entrenamiento continúa con búsqueda local y CSV.

También puedes forzar el modo desde la CLI:

```bash
python train.py --config config.yaml --model ann --mode sweep --count 30 --wandb online
python train.py --config config.yaml --model ann --mode sweep --count 30 --wandb offline
python train.py --config config.yaml --model ann --mode sweep --count 30 --wandb disabled
```

W&B registra solo números, curvas, tablas y matrices de confusión de
validación. Nunca sube imágenes ni recortes.

### Artefactos generados

```text
models/
├── splits.json        # partición por recorte (train/val/test)
├── normalizer.json    # media y desviación estándar de train
├── sweep_ann.csv      # métricas locales del barrido ANN
├── sweep_svm.csv      # métricas locales del barrido SVM
├── best_ann.yaml      # mejor configuración ANN por val/macro_f1
├── best_svm.yaml      # mejor configuración SVM por val/macro_f1
├── ann.pt             # pesos de la ANN (modo final)
├── svm.joblib         # modelo SVM (modo final)
├── config_ann.yaml    # configuración efectiva ANN (modo final)
└── config_svm.yaml    # configuración efectiva SVM (modo final)
```

Si cambia el conjunto de recortes, borra `models/splits.json` para forzar una
nueva partición. Si el archivo tiene el formato antiguo basado en personas,
`train.py` lo detecta y lo regenera automáticamente.

## Opciones de la CLI de preparación

```bash
python features.py <etapa> [--config config.yaml] [--overwrite]
```

- `--config`: ruta del archivo YAML de configuración. Por defecto:
  `config.yaml`.
- `--overwrite`: sobrescribe los archivos de salida existentes. Sin esta
  opción, la etapa es idempotente y omite los archivos que ya existen.

Ejemplos:

```bash
python features.py crops --config config.yaml
python features.py split --overwrite
python features.py augment --overwrite
```

## Estructura de salida completa

```text
dataset/
├── crops/
│   ├── hpc/
│   │   └── <foto>_<i>.jpg
│   ├── bigdata/
│   │   └── <foto>_<i>.jpg
│   └── revisar/
│       └── <foto>_<i>.jpg
├── debug/
│   └── <foto>.jpg
└── splits/
    ├── train/
    │   └── <clase>/
    │       └── <foto>_<i>.jpg
    ├── val/
    │   └── <clase>/
    │       └── <foto>_<i>.jpg
    ├── test/
    │   └── <clase>/
    │       └── <foto>_<i>.jpg
    ├── train_aug/
    │   └── <clase>/
    │       └── <foto>_<i>_aug<k>.jpg
    └── splits.json
```

## Configuración

Todos los parámetros relevantes se encuentran en `config.yaml`:

- `seed`: semilla global para particiones y aumento.
- `paths`: carpetas de entrada y salida.
- `detector`: modelo de pose, tamaño de inferencia, confianza y filtros de
  hombros.
- `patch`: tamaño y geometría del parche de pecho.
- `color`: rangos HSV y fracción mínima para etiquetar.
- `classes`: clases consideradas por las etapas de preparación y entrenamiento.
- `split`: proporciones de train, val y test.
- `augment`: cantidad de copias y parámetros de las transformaciones.
- `ann`: dispositivo, valores por defecto y early stopping de la ANN.
- `svm`: valores por defecto de la SVM.
- `sweep`: método, métrica objetivo, espacios de búsqueda y número de corridas.
- `wandb`: proyecto, entidad, grupos y modo de Weights & Biases.

Las rutas relativas de `paths` se resuelven respecto del archivo de
configuración, no del directorio desde donde se ejecuta el comando.

## Reproducibilidad e idempotencia

- Las particiones de `features.py` usan `seed` de `config.yaml`, por lo que una
  misma configuración produce siempre la misma división por foto.
- La partición de `train.py` también usa `seed`: se guarda en
  `models/splits.json` y se reutiliza en todas las ejecuciones posteriores.
- `train.py` fija las semillas de Python, NumPy y PyTorch al iniciar.
- Cada copia aumentada usa un generador sembrado con `seed`, el CRC32 del
  nombre del recorte y el índice de la copia. Re-ejecutar con `--overwrite`
  produce exactamente las mismas imágenes.
- Si un archivo de salida ya existe, se omite salvo que se use
  `--overwrite`.

## Pruebas y calidad de código

```bash
pytest -q
ruff check features.py train.py tests/
flake8 features.py train.py tests/
```

Las pruebas de `features.py` usan imágenes sintéticas y no descargan modelos.
Las pruebas de `train.py` usan datos temporales y, si `torch` no está
instalado, omiten únicamente la prueba de probabilidades de la ANN.
