
import os
import json
import uuid
import time
import shutil
import zipfile
import threading

from pathlib import Path
from datetime import datetime, timezone

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse

from workflow.graph import ml_workflow


app = FastAPI(
    title="MLOrchestrator API",
    description="Automated Machine Learning Orchestration Service",
    version="1.0.0"
)

BASE_DIR = Path(__file__).resolve().parent
RUNS_DIR = BASE_DIR / "runs"
MODELS_DIR = BASE_DIR / "models"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

RUNS_DIR.mkdir(exist_ok=True)

# Prevent simultaneous workflows from overwriting shared artifacts.
TRAINING_LOCK = threading.Lock()


def json_serializer(obj):

    if hasattr(obj, "model_dump"):
        return obj.model_dump()

    if hasattr(obj, "item"):
        return obj.item()

    return str(obj)


def save_json(data, path):

    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            default=json_serializer
        )


def collect_model_files(destination, start_time):

    destination.mkdir(parents=True, exist_ok=True)

    if not MODELS_DIR.exists():
        return []

    collected = []

    for file in MODELS_DIR.rglob("*"):

        if not file.is_file():
            continue

        if file.suffix not in [".joblib", ".pkl"]:
            continue

        if file.stat().st_mtime >= start_time - 2:

            target = destination / file.name

            shutil.copy2(file, target)
            collected.append(target)

    return collected


def create_run_reports(result, report_dir):

    report_dir.mkdir(parents=True, exist_ok=True)

    report_mapping = {
        "dataset_report.json": result.get("dataset_report"),
        "analysis_report.json": result.get("analysis_result"),
        "evaluation_report.json": result.get("evaluation_result"),
        "optimization_report.json": result.get("optimization_result"),
        "model_selection_report.json": result.get("selection_result")
    }

    for filename, data in report_mapping.items():

        if data is not None:
            save_json(data, report_dir / filename)


def collect_prediction_schema(destination):

    destination.mkdir(parents=True, exist_ok=True)

    source = ARTIFACTS_DIR / "prediction_schema.json"

    if source.exists():
        shutil.copy2(
            source,
            destination / "prediction_schema.json"
        )


def create_zip(run_dir):

    zip_path = run_dir / "ml_orchestrator_result.zip"

    with zipfile.ZipFile(
        zip_path,
        "w",
        zipfile.ZIP_DEFLATED
    ) as archive:

        for file in run_dir.rglob("*"):

            if file.is_file() and file != zip_path:

                archive.write(
                    file,
                    file.relative_to(run_dir)
                )

    return zip_path


@app.get("/api/v1/health")
def health_check():

    return {
        "status": "healthy",
        "service": "MLOrchestrator"
    }


@app.post("/api/v1/train")
def train_model(file: UploadFile = File(...)):

    if not file.filename or Path(file.filename).suffix.lower() != ".csv":
        raise HTTPException(
            status_code=400,
            detail="Please upload a CSV dataset."
        )

    run_id = str(uuid.uuid4())

    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True)

    dataset_path = run_dir / "input.csv"

    try:

        # Save uploaded dataset
        with open(dataset_path, "wb") as destination:

            shutil.copyfileobj(
                file.file,
                destination
            )

        with TRAINING_LOCK:

            start_time = time.time()

            # Execute existing LangGraph workflow
            initial_state = {
                "file_path": str(dataset_path),
                "status": "running"
            }

            result = ml_workflow.invoke(initial_state)

            if result.get("status") != "completed":
                raise HTTPException(
                    status_code=422,
                    detail=result.get(
                        "error",
                        "ML workflow execution failed."
                    )
                )

            # Collect generated model
            model_dir = run_dir / "models"

            model_files = collect_model_files(
                model_dir,
                start_time
            )

            if not model_files:
                raise RuntimeError(
                    "No newly generated model file was found."
                )

            # Save reports
            create_run_reports(
                result,
                run_dir / "reports"
            )

            # Collect prediction schema
            collect_prediction_schema(
                run_dir / "artifacts"
            )

            # Save workflow summary
            summary = {
                "run_id": run_id,
                "status": result.get("status"),
                "problem_type": result["analysis_result"].problem_type,
                "target_column": result["analysis_result"].target_column,
                "selected_models": result["selection_result"]["selected_models"],
                "best_model": result["evaluation_result"]["best_model"],
                "optimization_result": result["optimization_result"]
            }

            save_json(
                summary,
                run_dir / "workflow_summary.json"
            )

            # Package everything
            zip_path = create_zip(run_dir)

        return FileResponse(
            path=zip_path,
            media_type="application/zip",
            filename=f"ml_orchestrator_{run_id}.zip"
        )

    except HTTPException:
        raise

    except Exception as e:

        shutil.rmtree(run_dir, ignore_errors=True)

        raise HTTPException(
            status_code=500,
            detail=f"ML workflow failed: {str(e)}"
        )

    finally:
        file.file.close()
