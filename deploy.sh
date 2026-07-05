#!/bin/bash
set -e

echo "=== Step 1: Loading environment configurations ==="
if [ -f .env ]; then
    export $(cat .env | grep -v '#' | xargs)
else
    echo "Error: .env file not found!"
    exit 1
fi

# Ensure vital variables exist
: "${PROJECT_ID:?Need to set PROJECT_ID}"
: "${LOCATION:?Need to set LOCATION}"
: "${CUSTOM_BASE_IMAGE_URI:?Need to set CUSTOM_BASE_IMAGE_URI}"


echo "=== Step 2: Authenticating Docker with GCP ==="
# We authenticate FIRST so subsequent commands have permission to read/write to GCP
gcloud auth configure-docker ${LOCATION}-docker.pkg.dev --quiet

echo "=== Step 3: Checking/Creating Artifact Registry Vault ==="
REPO_NAME="mlops-images"
if ! gcloud artifacts repositories describe $REPO_NAME --location=$LOCATION --project=$PROJECT_ID &>/dev/null; then
    echo "Repository '$REPO_NAME' not found. Creating it now..."
    gcloud artifacts repositories create $REPO_NAME \
        --repository-format=docker \
        --location=$LOCATION \
        --description="Docker repository for productionized MLOps pipeline assets" \
        --project=$PROJECT_ID
else
    echo "Artifact Registry repository '$REPO_NAME' verified successfully."
fi

echo "=== Step 4: Building and Pushing Custom Image ==="
docker build -t $CUSTOM_BASE_IMAGE_URI -f Dockerfile .
docker push $CUSTOM_BASE_IMAGE_URI

echo "=== Step 5: Compiling Kubeflow Template ==="
uv run src/training.py     

echo "=== Step 6: Launching Orchestrated Job on Vertex AI ==="
uv run run_pipeline.py