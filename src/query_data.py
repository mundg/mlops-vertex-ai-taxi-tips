from google.cloud import bigquery 
import pandas as pd


def load_data_from_bigquery(project_id: str) -> pd.DataFrame:
    """Load data from BigQuery using a SQL query."""
    client = bigquery.Client(project=project_id)
    QUERY = """
        DECLARE max_date DATE DEFAULT '2023-12-31';

        SELECT unique_key,
            trip_start_timestamp,
            trip_end_timestamp,
            trip_seconds,
            trip_miles,
            payment_type,
            pickup_community_area,
            dropoff_community_area,
            fare,
            extras,
            tips,
            trip_total,
            company
        FROM `bigquery-public-data.chicago_taxi_trips.taxi_trips`
        WHERE DATE(trip_start_timestamp) BETWEEN DATE_SUB(max_date, INTERVAL 13 month) and DATE_SUB(max_date, INTERVAL 1 MONTH)
          and payment_type IN ('Credit Card', 'Mobile')
          and tips IS NOT NULL
          and trip_seconds > 120
          and (trip_miles > 0 and trip_miles <= 100)
          and pickup_community_area IS NOT NULL
          and dropoff_community_area IS NOT NULL
    """
    query_job = client.query(QUERY)
    df = query_job.to_dataframe()
    return df
