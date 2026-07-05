
import pickle
import logging
from datetime import datetime
from typing import Optional, Dict, Any
import google.cloud.aiplatform as aiplatform
from google.cloud import storage

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VertexAIModelRegistry:
    """Handle model registration with Vertex AI."""
    
    def __init__(self, project_id: str, location: str = "us-west1"):
        """Initialize the Vertex AI initialization framework."""
        self.project_id = project_id
        self.location = location
        aiplatform.init(project=project_id, location=location)
        self.storage_client = storage.Client(project=project_id)

    def register_from_gcs_path(
        self,
        gcs_uri: str,
        model_display_name: str,
        model_description: str = "",
        serving_container_image_uri: str = "us-docker.pkg.dev/vertex-ai/prediction/xgboost-cpu.1-7:latest"
    ) -> aiplatform.Model:
        """
        References the exact GCS artifact directory already created and managed by Kubeflow.
        """
        sanitized_labels = {
            "framework": "xgboost",
            "registered_at": datetime.now().strftime("%Y%m%d"),
        }
        
        logger.info(f"Registering model asset directly from existing GCS URI: {gcs_uri}")
        
        model = aiplatform.Model.upload(
            display_name=model_display_name,
            artifact_uri=gcs_uri,
            serving_container_image_uri=serving_container_image_uri,
            description=model_description,
            labels=sanitized_labels,
            sync=True
        )
        logger.info(f"Model successfully registered: {model.resource_name}")
        return model

    def register_from_local_memory(
        self,
        model_object: Any,
        model_display_name: str,
        target_bucket_name: str,
        model_description: str = "",
        serving_container_image_uri: str = "us-docker.pkg.dev/vertex-ai/prediction/xgboost-cpu.1-7:latest"
    ) -> aiplatform.Model:
        """
        Fallback method used ONLY when testing flat python execution scripts locally.
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        gcs_folder_path = f"models/{model_display_name}/{timestamp}"
        
        # Vertex AI pre-built XGBoost containers strictly expect 'model.bst' name structure
        gcs_file_path = f"{gcs_folder_path}/model.bst" 
        
        bucket = self.storage_client.bucket(target_bucket_name)
        blob = bucket.blob(gcs_file_path)
        
        logger.info(f"Uploading local model object to: gs://{target_bucket_name}/{gcs_file_path}")
        
        model_bytes = pickle.dumps(model_object)
        blob.upload_from_string(model_bytes, content_type="application/octet-stream")
        
        full_gcs_dir_uri = f"gs://{target_bucket_name}/{gcs_folder_path}"
        return self.register_from_gcs_path(
            gcs_uri=full_gcs_dir_uri,
            model_display_name=model_display_name,
            model_description=model_description,
            serving_container_image_uri=serving_container_image_uri
        )

if __name__ == "__main__":
    logger.info("Model registration registry class engine loaded successfully.")