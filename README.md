# Cassava Disease Detection API

A Flask API that classifies a cassava leaf image with Google's CropNet cassava disease model.

## Requirements

- Git
- Python 3.10, 3.11, or 3.12
- An internet connection the first time a prediction is made, so TensorFlow Hub can download the model

The pinned requirements install TensorFlow 2.16.2. If TensorFlow installation fails, check that your Python version and operating system are supported by the [TensorFlow pip installation guide](https://www.tensorflow.org/install/pip).

## Clone and install

```bash
git clone https://github.com/Oguntayo/cassava_api.git
cd cassava_api

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, create and activate the virtual environment with:

```powershell
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1
```

Then run the two `python -m pip` install commands shown above.

## Run locally

With the virtual environment activated, start the Flask development server:

```bash
python app.py
```

The API will be available at `http://127.0.0.1:5000`. Debug mode is off by default. To enable it during local development, set `FLASK_DEBUG=1` before starting the app:

```bash
FLASK_DEBUG=1 python app.py
```

PowerShell equivalent:

```powershell
$env:FLASK_DEBUG = "1"
python app.py
```

## Check the API

Check that the server is responding:

```bash
curl http://127.0.0.1:5000/status
```

Expected response:

```json
{"status":"API is running"}
```

Send a cassava leaf image to `/predict`. Replace `/path/to/cassava_leaf.jpg` with the path to an image on your computer:

```bash
curl -X POST \
  -F "file=@/path/to/cassava_leaf.jpg" \
  http://127.0.0.1:5000/predict
```

The response contains the predicted class and a score for each class:

```json
{
  "predicted_class": "Healthy",
  "confidence_scores": {
    "Bacterial Blight": 0.01,
    "Brown Streak Disease": 0.02,
    "Green Mite": 0.01,
    "Mosaic Disease": 0.03,
    "Healthy": 0.91,
    "Unknown": 0.02
  }
}
```

Scores vary for each image. The first prediction may take longer while the model loads.

## Input limits and errors

- Uploads must use the multipart form field named `file`.
- Maximum upload size is 10 MiB.
- Images larger than 25 megapixels are rejected.
- The API accepts images Pillow can decode and converts them to RGB before prediction.
- Invalid images return HTTP 400, oversized uploads return HTTP 413, and an unavailable model returns HTTP 503.

## Run with Gunicorn

On Linux or macOS, you can run the app with Gunicorn instead of Flask's development server:

```bash
gunicorn --timeout 240 app:app
```

The repository's `Procfile` also defines a `web` process for platforms that support Procfiles.
