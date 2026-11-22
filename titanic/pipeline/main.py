import pandas as pd
import numpy as np
import logging
import warnings
import argparse
import os

from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.base import clone, BaseEstimator
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, GridSearchCV, RandomizedSearchCV
from sklearn.decomposition import PCA
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


from transformers import AgeFiller, FareFiller, EmbarkedFiller, cabin_transformer, family_size_transformer, make_clear_features_transformer, set_category_as_type_transformer
from config import Config, Model, Search, CV, get_config
from model import get_model
from common import read_train_test_df, write_submission, script_dir
from hard_voting import HardVoting
logging.basicConfig(
    filename="pipeline.log",
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    encoding="utf-8",
)
logging.captureWarnings(True)
warnings.simplefilter("default")



def make_stratified_k_fold(
    X: pd.DataFrame,
    y: pd.DataFrame,
    model: Pipeline,
    n_splits: int = 5,
    shuffle:bool = True,
    random_state: int = 42,
):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)
    accuracies = []
    for i, (train_index, val_index) in enumerate(skf.split(X, y)):
        train_data, val_data = X.iloc[train_index], X.iloc[val_index]
        y_train, y_val = y.iloc[train_index], y.iloc[val_index]

        fitted_model = model.fit(train_data, y_train)
        y_pred = fitted_model.predict(val_data)
        acc = accuracy_score(y_val, y_pred)
        print(f'{i} KFold ended.')
        accuracies.append(acc)
    table_view = {}
    for i, acc in enumerate(accuracies):
        table_view[f'{i} Kfold'] = acc
    table_view['Mean KFold'] = np.mean(accuracies)
    df = pd.DataFrame([table_view])
    print(df.to_markdown(index=False, tablefmt="grid"))

def create_pipeline(model_config: Model) -> Pipeline:
    #Make common preprocessing
    columns_to_clean = [
            'SibSp',
            'Parch',
            'PassengerId',
            'Name',
            'Ticket'
    ]
    common_preprocessing = make_pipeline(
        AgeFiller(),
        FareFiller(),
        EmbarkedFiller(),
        Pipeline(
            [
                ('cabin_transformer', cabin_transformer),
                ('family_size_transformer', family_size_transformer),
                ('clear_features_transformer', make_clear_features_transformer(columns_to_clean))
        ])
    )

    num_features = ['Age', 'Fare', 'FamilySize']
    num_transformer = make_pipeline(StandardScaler())
    categorical_features = ['Pclass', 'Cabin', 'Embarked', 'Sex']
    categorical_transformer = make_pipeline(OneHotEncoder(sparse_output=False))
    common_transformer = make_column_transformer(
        (num_transformer, num_features),
        (categorical_transformer, categorical_features)
    )
    common_transformer.set_output(transform='pandas')

    # ensembles
    if model_config['name'] == 'hard_voting':
        models = []
        inherit_models_config = model_config['models']
        for inherit_model_config in inherit_models_config:
            models.append(create_pipeline(inherit_model_config))
        return HardVoting(models)

    model = get_model(model_config)
    if model_config['name'] == 'CatBoostClassifier':
        return make_pipeline(clone(common_preprocessing), model)
    if model_config['name'] == 'KNeighborsClassifier':
        return make_pipeline(clone(common_preprocessing), clone(common_transformer), PCA(**model_config.get('pca', {})), model)
    if model_config['name'] in ['LogisticRegression', 'dnn']:
        return make_pipeline(clone(common_preprocessing), clone(common_transformer), model)
    if model_config['name'] in ['DecisionTreeClassifier', 'RandomForestClassifier']:
        common_transformer = make_column_transformer(('passthrough', num_features), (categorical_transformer, categorical_features))
        common_transformer.set_output(transform='pandas')
        return make_pipeline(clone(common_preprocessing), clone(common_transformer), model)
    if model_config['name'] in ['LGBMClassifier', 'XGBClassifier']:
        columns = ['Sex', 'Pclass', 'Cabin', 'Embarked',]
        return make_pipeline(
            clone(common_preprocessing),
            set_category_as_type_transformer(columns),
            model
        )

    raise Exception('Pipeline does not create')

def make_search_cv(X: pd.DataFrame, y: pd.DataFrame, pipeline, search: Search, cv: CV) -> GridSearchCV | RandomizedSearchCV:
    if search['name'] == 'GridSearchCV':
        grid_search_cv = GridSearchCV(estimator=pipeline, param_grid=search['params_grid'], cv=StratifiedKFold(**cv['parameters']))
        grid_search_cv.fit(X, y)
        return grid_search_cv
    if search['name'] == 'RandomizedSearchCV':
        randomized_search_cv = RandomizedSearchCV(
            estimator=pipeline,
            random_state=search['random_state'],
            param_distributions=search['param_distributions'],
            n_iter=search['n_iter'],
            cv=StratifiedKFold(**cv['parameters']),
            error_score='raise',
        )
        randomized_search_cv.fit(X, y)
        return randomized_search_cv


def train_and_validate_model(config: Config, X: pd.DataFrame, y: pd.DataFrame, pipeline: Pipeline) -> Pipeline | BaseEstimator:
    if config.get('search') is not None:
        search_cv = make_search_cv(X=X, y=y, pipeline=pipeline, search=config['search'], cv=config['cv'])
        fitted_model = search_cv.best_estimator_
        df_metric = pd.DataFrame(search_cv.cv_results_)
        print(f'Top Accuracy {search_cv.best_score_}')
        write_submission(data=df_metric.sort_values(by='rank_test_score'), info='Search cv', file_name=config['search'].get('file_name'))
    else:
        make_stratified_k_fold(
            X=X,
            y=y,
            model=pipeline,
            **config['cv']['parameters']
        )
        fitted_model = pipeline.fit(X, y)
    return fitted_model

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default=os.path.join(script_dir, 'config.json'),
        help="path to config pipeline"
    )
    args = parser.parse_args()
    config = get_config(args.config)

    # Read Data
    df_train, df_test = read_train_test_df()

    # get pipeline
    pipeline = create_pipeline(config['model'])
    y = df_train.Survived
    X = df_train.drop(columns=['Survived'])

    #cross-validation
    fitted_model = train_and_validate_model(
        config=config,
        X=X,
        y=y,
        pipeline=pipeline
    )

    # compute answers for test data
    y_pred = fitted_model.predict(df_test)
    submission = pd.DataFrame({
        "PassengerId": df_test["PassengerId"].to_numpy(),
        "Survived": np.asarray(y_pred, dtype=int),
    })
    write_submission(data=submission, file_name='submission.csv', info='Submission')

if __name__ == "__main__":
    main()