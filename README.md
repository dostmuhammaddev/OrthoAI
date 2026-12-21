# OrthoAI ML Prototype v2

## Run locally (recommended Python 3.11 or 3.12)
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Windows CMD:
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```
Open http://localhost:8501.

## ML features
- **Inference:** loads `Hemgg/bone-fracture-detection-using-xray` from Hugging Face on first inference. Requires internet and may take several minutes. It is a third-party research model with unknown dataset provenance; treat outputs as experimental only.
- **Training:** uploads a ZIP containing class-labelled image folders and fine-tunes an ImageNet-pretrained ResNet18. Recommended structure:
```
dataset.zip
  train/
    class_A/*.jpg
    class_B/*.jpg
  val/                 # optional
    class_A/*.jpg
    class_B/*.jpg
```
If `val/` is omitted, a random 80/20 split is used. Ensure labels are correct and classes match. The training demonstration can be slow on CPU. Downloaded weights can be saved from the app.

## Scope / safety
Only the X-ray inference tab has a pretrained model. MRI and CT are interface-only; no inference model is connected. The training module is a general transfer-learning demonstration on the dataset uploaded by the presenter; it does not make the trained model clinically valid. Do not use for patient care. Do not upload identifiable patient data. The app is not a medical device and is not clinically validated.

## Deployment
A cloud host may not have enough RAM/CPU for PyTorch and model downloads on a free tier. Test locally first. Do not deploy patient data or enable public uploads for clinical use.
