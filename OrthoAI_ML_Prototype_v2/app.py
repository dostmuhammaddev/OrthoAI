import io
import zipfile
import tempfile
from pathlib import Path, PurePosixPath

import streamlit as st
import numpy as np
from PIL import Image, UnidentifiedImageError

st.set_page_config(
    page_title="OrthoAI | Research Prototype",
    page_icon="🦴",
    layout="wide",
)

# ---------------- PAGE DESIGN ----------------

st.markdown("""
<style>
.main {background:#f7f9fc}
.hero {
    padding:1.4rem 1.6rem;
    border-radius:16px;
    background:linear-gradient(120deg,#10243a,#176b75);
    color:white;
}
.smallnote {
    padding:12px;
    border-left:4px solid #d69e36;
    background:#fff8e8;
    border-radius:6px;
}
</style>
""", unsafe_allow_html=True)

st.sidebar.title("🦴 OrthoAI")
page = st.sidebar.radio(
    "Workspace",
    [
        "Overview",
        "New Analysis",
        "ML Lab — Inference",
        "ML Lab — Training",
        "About & Safety",
    ],
)
st.sidebar.caption("Research prototype • Not for clinical use")

st.markdown("""
<div class="hero">
<h1>OrthoAI</h1>
<p>Orthopedic Imaging Research & Machine Learning Prototype</p>
</div>
""", unsafe_allow_html=True)
st.caption("Prototype v3.0 • Educational and research demonstration only")


# ---------------- COMMON FUNCTIONS ----------------

def safety():
    st.warning(
        "RESEARCH ONLY — outputs are not diagnoses and are not clinically "
        "validated. Do not use for patient care or treatment decisions. "
        "Do not upload identifiable patient data."
    )


def read_image(upload):
    try:
        upload.seek(0)
        return Image.open(upload).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        st.error("This file could not be read as a valid image.")
        return None


def show_scores(results):
    for label, score in results:
        st.write(f"**{label}** — {score * 100:.2f}% model score")
        st.progress(max(0.0, min(1.0, float(score))))
    st.caption(
        "Model scores are not calibrated clinical probabilities and do not "
        "confirm or exclude a fracture."
    )


def safe_extract_zip(zip_file, destination):
    """Extract ZIP files while blocking paths outside destination."""
    base = Path(destination).resolve()
    with zipfile.ZipFile(zip_file) as archive:
        for member in archive.infolist():
            member_path = PurePosixPath(member.filename)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise ValueError("Unsafe ZIP path detected.")
            target = (base / Path(*member_path.parts)).resolve()
            if target != base and base not in target.parents:
                raise ValueError("ZIP contains an unsafe file path.")
        archive.extractall(base)


def prepare_yolo_dataset(zip_file, root):
    """
    Prepare a Roboflow/YOLO segmentation ZIP with:
    train/images, train/labels, valid/images, valid/labels,
    test/images, test/labels, data.yaml.
    """
    import yaml

    safe_extract_zip(zip_file, root)
    yaml_files = list(root.rglob("data.yaml"))
    if not yaml_files:
        raise ValueError("ZIP ke andar data.yaml nahi mili.")

    candidates = sorted(
        yaml_files,
        key=lambda p: (
            not (p.parent / "train" / "images").is_dir(),
            len(p.parts),
        ),
    )
    source_yaml = candidates[0]
    dataset_root = source_yaml.parent

    for split in ("train", "valid", "test"):
        if not (dataset_root / split / "images").is_dir():
            raise ValueError(f"{split}/images folder missing hai.")
        if not (dataset_root / split / "labels").is_dir():
            raise ValueError(f"{split}/labels folder missing hai.")

    config = yaml.safe_load(source_yaml.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("data.yaml ka format valid nahi.")

    names = config.get("names")
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=lambda x: int(x))]
    if not isinstance(names, list) or len(names) < 2:
        raise ValueError("data.yaml mein kam az kam 2 class names honi chahiye.")

    nc = int(config.get("nc", len(names)))
    if nc != len(names):
        raise ValueError("data.yaml ka nc aur class names count match nahi karte.")

    # Validate every non-empty segmentation annotation line.
    label_files = list((dataset_root / "train" / "labels").glob("*.txt"))
    if not label_files:
        raise ValueError("Train labels folder mein .txt labels nahi milin.")

    for label_file in label_files:
        for line_no, line in enumerate(
            label_file.read_text(encoding="utf-8").splitlines(), start=1
        ):
            parts = line.split()
            if not parts:
                continue
            if len(parts) < 7 or len(parts) % 2 == 0:
                raise ValueError(
                    f"Invalid segmentation polygon: {label_file.name}, line {line_no}. "
                    "YOLO segmentation line mein class ID aur kam az kam 3 coordinate pairs chahiye."
                )
            try:
                class_id = int(float(parts[0]))
                coords = [float(x) for x in parts[1:]]
            except ValueError:
                raise ValueError(
                    f"Non-numeric label: {label_file.name}, line {line_no}."
                )
            if class_id < 0 or class_id >= nc:
                raise ValueError(
                    f"Class ID range se bahar hai: {label_file.name}, line {line_no}."
                )
            if any(not np.isfinite(x) or x < 0 or x > 1 for x in coords):
                raise ValueError(
                    f"Coordinates 0 aur 1 ke darmiyan honi chahiye: "
                    f"{label_file.name}, line {line_no}."
                )

    # Use explicit absolute paths; this avoids relative-path problems in ZIPs.
    output_yaml = dataset_root / "orthoai_data.yaml"
    output_config = {
        "path": str(dataset_root.resolve()),
        "train": str((dataset_root / "train" / "images").resolve()),
        "val": str((dataset_root / "valid" / "images").resolve()),
        "test": str((dataset_root / "test" / "images").resolve()),
        "nc": nc,
        "names": [str(x) for x in names],
    }
    output_yaml.write_text(
        yaml.safe_dump(output_config, sort_keys=False),
        encoding="utf-8",
    )
    return output_yaml, [str(x) for x in names]


# ---------------- X-RAY MODELS ----------------

@st.cache_resource
def load_pretrained_xray_model():
    import torch
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    model_id = "Hemgg/bone-fracture-detection-using-xray"
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForImageClassification.from_pretrained(model_id)
    model.eval()
    return processor, model


def run_pretrained_inference(image):
    import torch

    processor, model = load_pretrained_xray_model()
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
        probabilities = torch.softmax(logits, dim=-1)[0].cpu().tolist()

    labels = model.config.id2label
    results = [
        (
            str(labels.get(i, labels.get(str(i), f"Class {i}"))),
            float(probability),
        )
        for i, probability in enumerate(probabilities)
    ]
    return sorted(results, key=lambda item: item[1], reverse=True)


def load_custom_model(weights_file):
    import torch
    from torch import nn
    from torchvision import models

    checkpoint = torch.load(
        io.BytesIO(weights_file.getvalue()),
        map_location="cpu",
        weights_only=True,
    )
    if "classes" not in checkpoint or "state_dict" not in checkpoint:
        raise ValueError("This .pth file is not an OrthoAI ResNet checkpoint.")

    classes = checkpoint["classes"]
    net = models.resnet18(weights=None)
    net.fc = nn.Linear(net.fc.in_features, len(classes))
    net.load_state_dict(checkpoint["state_dict"])
    net.eval()
    return net, classes


def run_custom_inference(image, model, classes):
    import torch
    from torchvision import transforms

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225],
        ),
    ])
    tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0].tolist()

    results = [
        (str(classes[i]), float(probabilities[i]))
        for i in range(len(classes))
    ]
    return sorted(results, key=lambda item: item[1], reverse=True)


def run_yolo_segmentation(image, weights_file):
    from ultralytics import YOLO

    with tempfile.TemporaryDirectory() as temp_dir:
        weights_path = Path(temp_dir) / "uploaded_model.pt"
        weights_path.write_bytes(weights_file.getvalue())

        model = YOLO(str(weights_path))
        predictions = model.predict(
            source=image,
            imgsz=416,
            conf=0.25,
            device="cpu",
            verbose=False,
        )
        result = predictions[0]
        annotated_bgr = result.plot()
        annotated_rgb = annotated_bgr[:, :, ::-1].copy()

        detections = []
        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls.item())
                score = float(box.conf.item())
                class_name = model.names.get(class_id, str(class_id))
                detections.append({
                    "Label": str(class_name),
                    "Model score": round(score, 4),
                })

        return Image.fromarray(annotated_rgb), detections


# ---------------- DICOM / NIFTI VIEWERS ----------------

def normalize_medical_array(array):
    array = np.asarray(array)
    array = np.squeeze(array)
    if array.ndim != 2:
        raise ValueError(
            "Is file se 2D slice extract nahi hui. Multi-dimensional data "
            "ke liye supported slice viewer abhi limited hai."
        )
    array = array.astype(np.float32)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        raise ValueError("Scan mein display karne layak pixel values nahi hain.")
    low, high = np.percentile(finite, [1, 99])
    if high <= low:
        low, high = float(finite.min()), float(finite.max())
    if high <= low:
        return Image.fromarray(np.zeros(array.shape, dtype=np.uint8))
    scaled = np.clip((array - low) / (high - low), 0, 1)
    return Image.fromarray((scaled * 255).astype(np.uint8))


def read_dicom(upload):
    import pydicom

    upload.seek(0)
    dataset = pydicom.dcmread(upload, force=False)
    pixels = dataset.pixel_array

    # Display one frame if the DICOM contains multiple frames.
    if pixels.ndim == 3 and pixels.shape[0] > 1:
        pixels = pixels[pixels.shape[0] // 2]

    if pixels.ndim == 3 and pixels.shape[-1] in (3, 4):
        pixels = pixels[..., :3]
        return Image.fromarray(pixels.astype(np.uint8)).convert("RGB")

    pixels = pixels.astype(np.float32)
    if str(getattr(dataset, "PhotometricInterpretation", "")) == "MONOCHROME1":
        pixels = np.max(pixels) - pixels

    return normalize_medical_array(pixels).convert("RGB")


def read_nifti(upload):
    import nibabel as nib

    upload.seek(0)
    suffix = ".nii.gz" if upload.name.lower().endswith(".nii.gz") else ".nii"
    with tempfile.NamedTemporaryFile(suffix=suffix) as temp_file:
        temp_file.write(upload.getvalue())
        temp_file.flush()
        volume = nib.load(temp_file.name).get_fdata()

    if volume.ndim == 3:
        slice_array = volume[:, :, volume.shape[2] // 2]
    elif volume.ndim == 2:
        slice_array = volume
    else:
        raise ValueError("NIfTI file 2D ya 3D hona chahiye.")

    # Rotate for a more familiar display orientation; this is a preview only.
    preview = normalize_medical_array(np.rot90(slice_array))
    return preview.convert("RGB"), tuple(volume.shape)


def show_medical_upload(upload):
    name = upload.name.lower()
    if name.endswith(".dcm"):
        image = read_dicom(upload)
        st.image(image, caption="DICOM preview (display only)", width=600)
        st.info("DICOM metadata/pixel display only. No MRI/CT inference is connected.")
    elif name.endswith(".nii") or name.endswith(".nii.gz"):
        image, shape = read_nifti(upload)
        st.image(image, caption="NIfTI middle-slice preview (display only)", width=600)
        st.write("**Volume dimensions:**", shape)
        st.info(
            "NIfTI preview only. This displays a middle slice; it is not a "
            "3D diagnostic viewer and no MRI/CT inference is connected."
        )
    else:
        image = read_image(upload)
        if image:
            st.image(image, caption="Uploaded image preview", width=600)


# ---------------- OVERVIEW ----------------

if page == "Overview":
    safety()
    c1, c2, c3 = st.columns(3)
    c1.metric("Imaging pathways", "3", "X-ray • MRI • CT")
    c2.metric("Research modules", "2", "Inference + Training")
    c3.metric("Clinical status", "Not validated")

    st.subheader("Project workflow")
    st.write("""
    1. Upload a de-identified image or supported medical scan file.
    2. Select the imaging modality.
    3. Use an available X-ray research model where appropriate.
    4. Review model output and limitations.
    5. Train experimental models using labelled research datasets.
    """)

    st.info(
        "Connected models currently cover experimental X-ray classification "
        "and user-supplied YOLO segmentation weights. MRI and CT can be "
        "previewed, but have no connected analysis models."
    )

    st.subheader("Fracture research categories — future work")
    st.markdown("""
    - Complete fracture
    - Partial / incomplete fracture
    - Minor crack
    """)
    st.caption(
        "These are planned research labels only. The currently connected "
        "models do not reliably distinguish these severity categories."
    )


# ---------------- NEW ANALYSIS ----------------

elif page == "New Analysis":
    st.subheader("New Imaging Analysis")
    safety()

    modality = st.selectbox("Select imaging modality", ["X-ray", "MRI", "CT"])
    uploaded = st.file_uploader(
        "Upload de-identified scan/image",
        type=["png", "jpg", "jpeg", "dcm", "nii", "gz"],
        key="new_analysis_upload",
        help="Supported previews: PNG/JPG, DICOM (.dcm), NIfTI (.nii or .nii.gz).",
    )

    if uploaded:
        try:
            lower_name = uploaded.name.lower()
            if lower_name.endswith((".dcm", ".nii", ".nii.gz")):
                show_medical_upload(uploaded)
            else:
                image = read_image(uploaded)
                if image:
                    st.image(image, caption=f"{modality} upload", width=550)

            if modality == "X-ray":
                st.info("X-ray experimental inference is available in ML Lab — Inference.")
            else:
                st.warning(
                    f"No {modality} analysis model is connected. This is a file "
                    "preview only; OrthoAI will not make an MRI/CT prediction."
                )
        except Exception as error:
            st.error("Scan preview could not be opened.")
            st.exception(error)


# ---------------- INFERENCE ----------------

elif page == "ML Lab — Inference":
    st.subheader("Experimental X-ray Inference")
    safety()

    st.info(
        "Only use this section for X-ray images. The confirmation below is "
        "a user declaration, not an automatic X-ray authenticity check."
    )

    confirm_xray = st.checkbox(
        "I confirm this uploaded image is an X-ray and contains no identifiable patient information."
    )

    model_choice = st.radio(
        "Select model",
        [
            "Pretrained 2-class X-ray model",
            "My trained ResNet18 classifier (.pth)",
            "YOLOv8 Segmentation model (.pt)",
        ],
    )

    upload = st.file_uploader(
        "Upload a de-identified X-ray image",
        type=["png", "jpg", "jpeg"],
        key="inference_upload",
    )

    custom_weights = None
    if model_choice == "My trained ResNet18 classifier (.pth)":
        custom_weights = st.file_uploader(
            "Upload OrthoAI ResNet18 weights (.pth)",
            type=["pth"],
            key="custom_weights",
        )
    elif model_choice == "YOLOv8 Segmentation model (.pt)":
        custom_weights = st.file_uploader(
            "Upload YOLOv8 segmentation weights (.pt)",
            type=["pt"],
            key="yolo_weights",
        )

    if upload:
        image = read_image(upload)
        if image:
            st.image(image, caption="Uploaded research image", width=480)

            if st.button("Run Experimental Inference", type="primary"):
                if not confirm_xray:
                    st.error("Please confirm the image is an X-ray.")
                elif model_choice != "Pretrained 2-class X-ray model" and custom_weights is None:
                    st.error("Please upload the selected model weights.")
                else:
                    try:
                        with st.spinner("Running experimental inference..."):
                            if model_choice == "Pretrained 2-class X-ray model":
                                results = run_pretrained_inference(image)
                            elif model_choice == "My trained ResNet18 classifier (.pth)":
                                model, classes = load_custom_model(custom_weights)
                                results = run_custom_inference(image, model, classes)
                            else:
                                annotated, detections = run_yolo_segmentation(
                                    image, custom_weights
                                )

                        st.success("Experimental inference completed.")
                        if model_choice == "YOLOv8 Segmentation model (.pt)":
                            st.subheader("Segmentation overlay")
                            st.image(
                                annotated,
                                caption="Experimental YOLO segmentation output",
                                width=650,
                            )
                            st.subheader("Detected labelled regions")
                            if detections:
                                st.dataframe(detections, use_container_width=True)
                            else:
                                st.info(
                                    "No regions returned at the selected confidence threshold. "
                                    "This does not prove that no fracture is present."
                                )
                        else:
                            st.subheader("Model output")
                            show_scores(results)

                        st.warning(
                            "Research output only. Model scores and segmentation "
                            "regions are not confirmed medical findings."
                        )
                    except Exception as error:
                        st.error("Inference could not be completed.")
                        st.exception(error)


# ---------------- TRAINING ----------------

elif page == "ML Lab — Training":
    st.subheader("YOLOv8 Fracture Region Segmentation Training")
    safety()

    st.write(
        "Upload a YOLOv8 segmentation dataset ZIP containing train/valid/test "
        "images and labels folders plus data.yaml."
    )
    st.code("""
dataset.zip
  train/
    images/
    labels/
  valid/
    images/
    labels/
  test/
    images/
    labels/
  data.yaml
""")

    st.warning(
        "Dataset class 'humerus fracture' has only 3 training annotations and "
        "none in validation/test in the dataset structure previously inspected. "
        "That class cannot be meaningfully evaluated."
    )
    st.caption(
        "Your known dataset contains anatomical-region/fracture labels, not "
        "complete/partial/minor severity labels. Do not rename these as severity classes."
    )

    dataset_zip = st.file_uploader(
        "Upload YOLO segmentation dataset ZIP",
        type=["zip"],
        key="yolo_training_zip",
    )
    epochs = st.slider("Training epochs", 1, 10, 2)
    image_size = st.selectbox("Training image size", [320, 416, 512], index=1)
    batch_size = st.selectbox("Batch size (CPU)", [1, 2, 4], index=1)

    if dataset_zip and st.button("Start YOLOv8 Segmentation Training", type="primary"):
        try:
            from ultralytics import YOLO

            with tempfile.TemporaryDirectory() as temp_dir:
                root = Path(temp_dir)
                data_yaml, class_names = prepare_yolo_dataset(
                    io.BytesIO(dataset_zip.getvalue()), root
                )

                st.write("**Dataset classes:**", class_names)
                st.write("**Device:** CPU")
                st.write("**Task:** Instance segmentation")

                with st.spinner(
                    "Loading YOLOv8 nano segmentation weights. First run may download weights..."
                ):
                    network = YOLO("yolov8n-seg.pt")

                with st.spinner("Training started. CPU training can take a long time..."):
                    network.train(
                        data=str(data_yaml),
                        task="segment",
                        epochs=epochs,
                        imgsz=image_size,
                        batch=batch_size,
                        device="cpu",
                        workers=0,
                        amp=False,
                        cache=False,
                        pretrained=True,
                        project=str(root / "runs"),
                        name="orthoai_segmentation",
                        exist_ok=True,
                        plots=True,
                        verbose=True,
                    )

                best_weights = Path(network.trainer.best)
                if not best_weights.exists():
                    raise FileNotFoundError("Best model weights were not generated.")

                st.success("Training run completed.")
                st.write("**Best model:**", best_weights.name)

                with st.spinner("Evaluating on the held-out test split..."):
                    test_metrics = network.val(
                        data=str(data_yaml),
                        split="test",
                        imgsz=image_size,
                        batch=batch_size,
                        device="cpu",
                        workers=0,
                        plots=False,
                    )

                st.subheader("Test-set metrics")
                if hasattr(test_metrics, "seg"):
                    st.metric("Segmentation mAP50-95", f"{test_metrics.seg.map:.4f}")
                    st.metric("Segmentation mAP50", f"{test_metrics.seg.map50:.4f}")
                if hasattr(test_metrics, "box"):
                    st.metric("Box mAP50-95", f"{test_metrics.box.map:.4f}")

                model_bytes = best_weights.read_bytes()
                st.download_button(
                    "Download YOLOv8 Model (.pt)",
                    data=model_bytes,
                    file_name="orthoai_yolov8_segmentation.pt",
                    mime="application/octet-stream",
                )
                st.info(
                    "Inference page par YOLOv8 Segmentation model select karke "
                    "downloaded .pt file upload karein."
                )
                st.caption(
                    "Metrics describe performance on this dataset only. They do "
                    "not establish clinical accuracy or generalization to other hospitals."
                )
        except Exception as error:
            st.error("YOLO segmentation training failed.")
            st.exception(error)


# ---------------- ABOUT & SAFETY ----------------

elif page == "About & Safety":
    st.subheader("About OrthoAI")
    safety()

    st.markdown("""
    **OrthoAI** is an educational orthopedic imaging machine-learning prototype.
    It is intended for software development and research demonstrations.

    ### Currently available
    - Experimental pretrained two-class X-ray image classifier.
    - User-supplied ResNet18 `.pth` classifier inference.
    - YOLOv8 segmentation training using polygon-labelled datasets.
    - YOLOv8 segmentation inference using uploaded `.pt` weights.
    - Image, DICOM and NIfTI file preview (where the required libraries/codecs support the file).

    ### Not currently available
    - Connected MRI fracture analysis model.
    - Connected CT fracture analysis model.
    - Automated fracture severity classification (complete, partial/incomplete, minor crack).
    - Full 3D DICOM/NIfTI viewer, DICOM series reconstruction or clinical PACS integration.
    - Clinical validation, calibrated clinical probabilities or regulatory approval.

    ### Important dataset limitation
    The currently inspected Roboflow YOLO dataset labels anatomical regions/fracture
    categories. It does not provide the planned complete/partial/minor severity labels.
    At least one class has extremely few examples, so its performance cannot be
    meaningfully assessed.

    ### Research safeguards
    - Model outputs are not diagnoses.
    - Scores are not calibrated clinical probabilities.
    - No treatment recommendations are generated.
    - Do not upload identifiable patient information.
    - Use patient/study-level separation when creating train, validation and test splits.
    - Independent expert review and external validation are needed before any clinical research claims.
    """)
