# pipeline/run_pipeline.py
import os
from google.cloud import aiplatform
from dotenv import load_dotenv

def launch_vertex_pipeline():

    load_dotenv()
    experiment_name = os.environ.get("EXPERIMENT_NAME")
    run_name = os.environ.get("RUN_NAME")
    model_name = os.environ.get("MODEL_NAME")
    location = os.environ.get("LOCATION")
    project_id = os.environ.get("PROJECT_ID")
    bucket_name = os.environ.get("BUCKET_NAME")
    serving_container_image_uri = os.environ.get("SERVING_CONTAINER_IMAGE_URI")

    aiplatform.init(project=project_id, location=location)
    
    print("Connecting to Vertex AI Pipeline engine...")
    compiled_yaml_path = "src/xgboost_pipeline.yaml"
    
    if not os.path.exists(compiled_yaml_path):
        raise FileNotFoundError(
            f"Could not find {compiled_yaml_path}."
        )

    job = aiplatform.PipelineJob(
        display_name=f"prod-{model_name}-run",
        template_path=compiled_yaml_path,
        parameter_values={
            "project_id": project_id,
            "location": location,
            "experiment_name": experiment_name,
            "run_name": run_name,
            "model_display_name": model_name,
            "bucket_name": bucket_name,
            "serving_container_image_uri": serving_container_image_uri
        }
    )
    
    job.submit()
    print("\nPIPELINE SUBMITTED SUCCESSFULLY!")
    print(f"Click this link to watch your code run live in the cloud dashboard:\n{job._dashboard_uri()}\n")

if __name__ == "__main__":
    launch_vertex_pipeline()