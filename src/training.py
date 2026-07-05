import os
from dotenv import load_dotenv
from kfp import dsl
from kfp import compiler
from kfp.dsl import Input, Output, Dataset, Model

load_dotenv()
experiment_name = os.environ.get("EXPERIMENT_NAME")
run_name = os.environ.get("RUN_NAME")
model_name = os.environ.get("MODEL_NAME")
location = os.environ.get("LOCATION")
project_id = os.environ.get("PROJECT_ID")
bucket_name = os.environ.get("BUCKET_NAME")
serving_container_image_uri = os.environ.get("SERVING_CONTAINER_IMAGE_URI")
CUSTOM_BASE_IMAGE = os.environ.get("CUSTOM_BASE_IMAGE_URI")


@dsl.component(base_image=CUSTOM_BASE_IMAGE)
def load_data_step(
        project_id: str,
        raw_data_output: Output[Dataset]
    ) -> None:
    from query_data import load_data_from_bigquery
    
    if not raw_data_output.uri.endswith(".csv"):
        raw_data_output.uri += ".csv"
        
    loaded_df = load_data_from_bigquery(project_id)
    print(f"Saving database extraction to cloud staging sandbox: {raw_data_output.path}")
    loaded_df.to_csv(raw_data_output.path, index=False)


@dsl.component(base_image=CUSTOM_BASE_IMAGE)
def preprocess_data_step(raw_data_input: Input[Dataset], preprocessed_data: Output[Dataset]):
    import pandas as pd
    from preprocessing import validate_and_clean_data, create_stratification_features

    print(f"Downloading raw extraction snapshot directly from cloud: {raw_data_input.path}")
    df = pd.read_csv(raw_data_input.path)
    df = (
        df
        .pipe(validate_and_clean_data)
        .pipe(create_stratification_features)
    )

    df.to_csv(preprocessed_data.path, index=False)
    print(f"Data engineered and dropped to pipeline path: {preprocessed_data.path}")


@dsl.component(base_image=CUSTOM_BASE_IMAGE)
def train_and_evaluate_step(
    project_id: str, 
    location: str, 
    experiment_name: str, 
    run_name: str, 
    target_col: str,
    bucket_name: str,
    training_data: Input[Dataset], 
    optimized_model: Output[Model]
):
    import os
    import pandas as pd
    import numpy
    import xgboost as xgb
    from sklearn.model_selection import GridSearchCV
    from sklearn.metrics import root_mean_squared_error, mean_absolute_error
    import google.cloud.aiplatform as aiplatform
    from google.cloud import storage
    
    from preprocessing import validate_and_clean_data, create_stratification_features, train_test_split, feature_engineering
    from experiment_utils import visualize_fare_analysis, visualize_trip_analysis, visual_decile_table_image

    df = pd.read_csv(training_data.path)
    df = (
        df
        .pipe(validate_and_clean_data)
        .pipe(create_stratification_features)
    )
    X_train, X_test, y_train, y_test = train_test_split(
        df.sample(frac=0.2), target_col=target_col, test_size=0.2, stratify_sampling_flag=True
    )
    X_train, X_test, y_train, y_test = feature_engineering(X_train, X_test, y_train, y_test)

    # aiplatform.init(project=project_id, location=location, experiment=experiment_name)
    # aiplatform.metadata.metadata_service_client.MetadataServiceClient()
    storage_client = storage.Client(project=project_id)
    
    if bucket_name:
        bucket_obj = storage_client.bucket(bucket_name)
        if not bucket_obj.exists():
            bucket = storage_client.create_bucket(bucket_name, location=location)
        else:
            bucket = bucket_obj
    else:
        bucket = None

    aiplatform.init(
        project=project_id, 
        location=location, 
        experiment=experiment_name,
        staging_bucket=f"gs://{bucket_name}" if bucket_name else None
    )
    print(f"Running training optimization loop for run: {run_name}")
    with aiplatform.start_run(run=run_name):
        xgb_reg = xgb.XGBRegressor(
            tree_method='hist',
            random_state=77,
            device='cpu',
            n_jobs=4
        )

        params = {
            'learning_rate': [0.05],
            'n_estimators': [250],
            'max_depth': [5],
            'min_child_weight': [7],
            'subsample': [1.0],
            'colsample_bytree': [0.6],
            'colsample_bylevel': [1.0],
            'gamma': [0.8],
            'reg_lambda': [1.0],
            'reg_alpha': [0]
        }

        grid_search = GridSearchCV(
            estimator=xgb_reg,
            param_grid=params,
            scoring='neg_root_mean_squared_error',
            cv=5,
            verbose=2,
            refit=True
        )
        
        grid_search.fit(X_train, y_train)
        best_model = grid_search.best_estimator_
        y_pred = best_model.predict(X_test)
        test_rmse = root_mean_squared_error(y_test, y_pred)
        test_mae = mean_absolute_error(y_test, y_pred)

        test_df = df.loc[X_test.index].copy()
        test_df['y_pred'] = y_pred
        test_df['y_actual'] = y_test

        aiplatform.log_params(grid_search.best_params_)
        aiplatform.log_metrics({
            'train_cv_rmse': round(-grid_search.best_score_, 4),
            'test_rmse': round(test_rmse, 4),
            'test_mae': round(test_mae, 4)
        })

        visualize_fare_analysis(df=test_df, run_name=run_name, bucket_client=bucket)
        visualize_trip_analysis(df=test_df, run_name=run_name, bucket_client=bucket)
        visual_decile_table_image(df=test_df, run_name=run_name, bucket_client=bucket)

        os.makedirs(optimized_model.path, exist_ok=True)
        model_file_path = os.path.join(optimized_model.path, "model.bst")
        best_model.save_model(model_file_path)
        print(f"Model successfully saved to automated KFP staging layer: {model_file_path}")


@dsl.component(base_image=CUSTOM_BASE_IMAGE)
def register_model_step(
    project_id: str, 
    location: str, 
    model_display_name: str, 
    serving_container_image_uri: str,
    model_artifact: Input[Model]
):
    from datetime import datetime
    from register_model import VertexAIModelRegistry
    
    kfp_gcs_uri = model_artifact.uri
    final_model_name = model_display_name or f"xgboost-tips-predictor-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    
    print(f"Registering existing cloud staging asset path: {kfp_gcs_uri}")
    registry = VertexAIModelRegistry(project_id=project_id, location=location)
    
    registered_model = registry.register_from_gcs_path(
        gcs_uri=kfp_gcs_uri,
        model_display_name=final_model_name,
        serving_container_image_uri=serving_container_image_uri,
        model_description="Production-grade XGBoost asset registered via automated pipeline."
    )
    print(f"Pipeline component registration success. Resource Name: {registered_model.resource_name}")


@dsl.pipeline(
    name="xgboost-tips-predictor-pipeline",
    description="Pipeline for training and registering an XGBoost model for tips prediction."
)
def ml_pipeline(
    project_id: str, 
    location: str, 
    experiment_name: str, 
    run_name: str, 
    model_display_name: str, 
    bucket_name: str,
    serving_container_image_uri: str,
    target_col: str = "tips"
):
    data_load_task = load_data_step(project_id=project_id)
    
    data_preprocess_task = preprocess_data_step(
        raw_data_input=data_load_task.outputs['raw_data_output']
    )
    
    train_task = train_and_evaluate_step(
        project_id=project_id, 
        location=location, 
        experiment_name=experiment_name,
        run_name=run_name, 
        target_col=target_col, 
        bucket_name=bucket_name,
        training_data=data_preprocess_task.outputs['preprocessed_data']
    )

    # train_task.set_cpu_limit('4')
    # train_task.set_memory_limit('16G')
    # train_task.set_accelerator_type('NVIDIA_TESLA_T4')
    # train_task.set_accelerator_limit(1)

    
    register_task = register_model_step(
        project_id=project_id, 
        location=location, 
        model_display_name=model_display_name,
        serving_container_image_uri=serving_container_image_uri,
        model_artifact=train_task.outputs['optimized_model']
    )


if __name__ == "__main__":
    compiler.Compiler().compile(
        pipeline_func=ml_pipeline,
        package_path="src/xgboost_pipeline.yaml"
    )
    print("Compilation complete. 'xgboost_pipeline.yaml' generated successfully.")