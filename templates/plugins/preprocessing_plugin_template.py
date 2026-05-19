PIPELINE_NAME = "MyPreprocessing"


def preprocess(df, target_column, config=None):
    clean_df = df.copy()
    metadata = {"note": "Replace with your own preprocessing logic.", "target_column": target_column}
    return clean_df, metadata
