import pandas as pd
from sklearn.preprocessing import FunctionTransformer
from sklearn.base import BaseEstimator,TransformerMixin
from sklearn.impute import SimpleImputer

def _create_family_feature(df: pd.DataFrame) -> pd.Series:
    df = pd.DataFrame(df).copy()
    df['FamilySize'] = df.SibSp + df.Parch + 1
    return df
family_size_transformer = FunctionTransformer(_create_family_feature)

def _preprocess_cabin(df):
    df = pd.DataFrame(df).copy()
    df.loc[:, 'Cabin'] = df.Cabin.transform(lambda cabin: cabin[0] if (pd.notna(cabin)) else 'M')
    df.loc[df.Cabin.isin(['A', 'B', 'C', 'T']), 'Cabin'] = 'ABCT'
    return df

cabin_transformer = FunctionTransformer(_preprocess_cabin)


def make_clear_features_transformer(cols_to_delete: list[str]) -> FunctionTransformer:
    return FunctionTransformer(
        lambda df: df.drop(
            columns=cols_to_delete
        )
    )


def set_category_as_type_transformer(columns: list[str]):
    return FunctionTransformer(lambda X: X.astype({column: "category" for column in columns}))

class EmbarkedFiller(BaseEstimator, TransformerMixin):
    def __init__(self):
        super().__init__()

    def fit(self, X, y=None):
        X = pd.DataFrame(X).copy()
        self.__imputer = SimpleImputer(strategy='most_frequent')
        self.__imputer.fit(X[['Embarked']])
        return self

    def transform(self, X, y=None):
        X = pd.DataFrame(X).copy()
        X.loc[:, 'Embarked'] = self.__imputer.transform(X[['Embarked']]).ravel()
        return X

class FareFiller(BaseEstimator, TransformerMixin):
    def __init__(self):
        super().__init__()

    def fit(self, X, y=None):
        self.__mean_fare_for_first_class = X[X.Pclass == 1].Fare.mean()
        self.__mean_fare_for_second_class = X[X.Pclass == 2].Fare.mean()
        self.__mean_fare_for_third_class = X[X.Pclass == 3].Fare.mean()
        return self

    def transform(self, X, y=None):
        X = pd.DataFrame(X).copy()
        X.loc[pd.isna(X.Fare) & (X.Pclass == 1), 'Fare'] = self.__mean_fare_for_first_class
        X.loc[pd.isna(X.Fare) & (X.Pclass == 2), 'Fare'] = self.__mean_fare_for_second_class
        X.loc[pd.isna(X.Fare) & (X.Pclass == 3), 'Fare'] = self.__mean_fare_for_third_class
        return X

class AgeFiller(BaseEstimator, TransformerMixin):
    def __init__(self):
        super().__init__()

    def fit(self, X, y=None):
        self.__mean_age_for_third_class = X[X.Pclass == 3].Age.mean()
        self.__mean_age_for_second_class = X[X.Pclass == 2].Age.mean()
        self.__mean_age_for_first_class = X[X.Pclass == 1].Age.mean()
        return self

    def transform(self, X, y=None):
        X = pd.DataFrame(X).copy()
        X.loc[pd.isna(X.Age) & (X.Pclass == 1), 'Age'] = self.__mean_age_for_first_class
        X.loc[pd.isna(X.Age) & (X.Pclass == 2), 'Age'] = self.__mean_age_for_second_class
        X.loc[pd.isna(X.Age) & (X.Pclass == 3), 'Age'] = self.__mean_age_for_third_class
        return X
