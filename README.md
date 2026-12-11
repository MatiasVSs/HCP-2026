# HPC-2026

Clasificación de personas en dos equipos según el color de su camisa:

- **HPC**: lila.
- **Big Data**: teal / verde azulado.

El pipeline de preparación de datos vive en `features.py` y consta de tres
etapas independientes: extracción de parches de pecho (`crops`), división por
foto (`split`) y aumento de datos de entrenamiento (`augment`).

## Requisitos

- Python 3.10 o superior.
- Dependencias declaradas en `requirements.txt`:
  `ultralytics`, `opencv-python`, `numpy`, `PyYAML` y `pytest`.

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

## Datos de entrada

Colocá las fotos grupales en `data/`. Se aceptan archivos `.jpg`, `.jpeg` y
`.png`, sin distinguir mayúsculas. La ruta se puede cambiar desde
`config.yaml`:

```yaml
paths:
  input_dir: data
  output_dir: dataset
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

## Opciones de la CLI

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
- `classes`: clases consideradas por la etapa `split`.
- `split`: proporciones de train, val y test.
- `augment`: cantidad de copias y parámetros de las transformaciones.

Las rutas relativas de `paths` se resuelven respecto del archivo de
configuración, no del directorio desde donde se ejecuta el comando.

## Reproducibilidad e idempotencia

- Las particiones usan `seed` de `config.yaml`, por lo que una misma
  configuración produce siempre la misma división por foto.
- Cada copia aumentada usa un generador sembrado con `seed`, el CRC32 del
  nombre del recorte y el índice de la copia. Re-ejecutar con `--overwrite`
  produce exactamente las mismas imágenes.
- Si un archivo de salida ya existe, se omite salvo que se use
  `--overwrite`.

## Pruebas y calidad de código

```bash
pytest -q
ruff check features.py tests/test_features.py
flake8 features.py tests/test_features.py
```

Las pruebas usan imágenes sintéticas y no descargan modelos ni ejecutan
entrenamientos.
