import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder



def validate_and_clean_data(df: pd.DataFrame) -> pd.DataFrame:  

    if df.duplicated().sum() > 0:
        print("Duplicate rows found. Dropping duplicates.")
        df = df.drop_duplicates()

    SCHEMA_MAP = {
        'float64':  ['trip_miles', 'fare', 'extras', 'tips', 'trip_total'],
        'int64':    ['trip_seconds', 'pickup_community_area', 'dropoff_community_area'],
        'category': ['payment_type', 'company'],
        'str': ['unique_key'],
        'datetime': ['trip_start_timestamp', 'trip_end_timestamp']
        
    }
    
    for dtype, columns in SCHEMA_MAP.items():
        existing_cols = [c for c in columns if c in df.columns]
        if dtype == 'datetime':
            for col in existing_cols:
                df[col] = pd.to_datetime(df[col])    
        else:
            df[existing_cols] = df[existing_cols].astype(dtype)

    return df


def create_stratification_features(df: pd.DataFrame) -> pd.DataFrame:
    df['trip_distance_category'] = pd.cut(
        df['trip_miles'], 
        bins = [0, 3, 10, 100], 
        labels = ['Short', 'Medium', 'Long']
    )

    return df


def stratify_column(df: pd.DataFrame, strat_cols: list) -> pd.DataFrame:
    """Create a stratification group column from multiple columns."""
    df = df.copy()
    df['stratify_group'] = df[strat_cols[0]].astype(str)
    for col in strat_cols[1:]:
        df['stratify_group'] += '-' + df[col].astype(str)

    return df

def stratify_sampling(
        df: pd.DataFrame, 
        strat_cols: list, 
        stratify_pct: float = 0.10, 
        random_state: int = 77
    ) -> pd.DataFrame:

    """Apply stratified sampling based on a stratification group column."""
    df = stratify_column(df, strat_cols)
    sampled_df = (
        df.groupby('stratify_group', group_keys=False)
        .apply(
            lambda x: x.sample(frac=stratify_pct, random_state=random_state),
            include_groups=False
        )
    )
    return sampled_df

def train_test_split(
        df: pd.DataFrame, 
        target_col: str = 'tips',
        test_size: float = 0.2, 
        stratify_sampling_flag: bool = True
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split data into train/test sets based on temporal ordering, with optional stratification.
    """
    
    # Temporal split
    days = (df['trip_start_timestamp'].max() - df['trip_start_timestamp'].min()) / np.timedelta64(1, 'D')
    cutoff_date = df['trip_start_timestamp'].min() + pd.DateOffset(days=int(days * (1 - test_size)))
    train = df.loc[df['trip_start_timestamp'] <= cutoff_date, :].copy()
    test = df.loc[df['trip_start_timestamp'] > cutoff_date, :].copy()

    if stratify_sampling_flag:
        strat_cols = ['trip_distance_category', 'pickup_community_area', 'company']
        train = stratify_sampling(train, strat_cols, stratify_pct=0.10, random_state=77)
        test = stratify_sampling(test, strat_cols, stratify_pct=0.10, random_state=77)
    
    # Drop unnecessary columns (only those that exist)
    cols_to_drop = [
        'trip_start_timestamp', 'trip_end_timestamp',
        'unique_key', 'trip_distance_category', 
        'fare', 'extras', 'trip_total'
    ]
    cols_to_drop = [col for col in cols_to_drop if col in train.columns]
    train.drop(cols_to_drop, axis=1, inplace=True)
    test.drop(cols_to_drop, axis=1, inplace=True)

    # Split features and target
    X_train = train.drop(target_col, axis=1)
    X_test = test.drop(target_col, axis=1)
    y_train = train[target_col]
    y_test = test[target_col]

    return X_train, X_test, y_train, y_test

def feature_engineering(
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,  
        y_train: pd.Series,
        y_test: pd.Series
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:

    # Placeholder for feature engineering steps
    cat_cols = X_train.select_dtypes(include = ['category']).columns
    X_train_ohe = OneHotEncoder(
            handle_unknown='ignore', 
            sparse_output=False, 
            drop='first'
        )
    X_train_ohe.fit(X_train[cat_cols])
    X_train = pd.concat([
        X_train.drop(cat_cols, axis=1),
        pd.DataFrame(
            X_train_ohe.transform(X_train[cat_cols]),
            columns=X_train_ohe.get_feature_names_out(),
            index=X_train.index
        )
    ], axis=1)

    X_test = pd.concat([
        X_test.drop(cat_cols, axis=1),
        pd.DataFrame(
            X_train_ohe.transform(X_test[cat_cols]),
            columns=X_train_ohe.get_feature_names_out(),
            index=X_test.index
        )
    ], axis=1)

    return X_train, X_test, y_train, y_test



