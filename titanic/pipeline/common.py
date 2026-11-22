import os
import kagglehub
import pandas as pd


script_dir = os.path.dirname(os.path.abspath(__file__))

def read_train_test_df() -> list[pd.DataFrame, pd.DataFrame]:
    # Download latest version
    if not os.path.exists(os.path.join(os.path.join(script_dir, 'data'))):
        os.mkdir(os.path.join(os.path.join(script_dir, 'data')))
    if not os.listdir(os.path.join(os.path.join(script_dir, 'data'))):
        path = kagglehub.competition_download('titanic', output_dir=os.path.join(script_dir, 'data'))
        print("Path to competition files:", path)

    df_train = pd.read_csv(os.path.join(script_dir, 'data', 'train.csv'))
    df_test = pd.read_csv(os.path.join(script_dir, 'data', 'test.csv'))
    return df_train, df_test

def write_submission(data: pd.DataFrame, info: str, file_name: str = 'search_cv.csv') -> None:
    submission_dir = os.path.join(os.path.join(script_dir, 'result'))
    if not os.path.exists(submission_dir):
        os.mkdir(submission_dir)
    submission_path = os.path.join(os.path.join(submission_dir, file_name))
    data.to_csv(submission_path, index=False)
    print(f'{info} wrote by path: {submission_path}')

