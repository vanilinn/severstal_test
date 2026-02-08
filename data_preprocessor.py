import pandas as pd
import numpy


class DataPreprocessor:
    def __init__(self, data: pd.DataFrame):
        if not isinstance(data, pd.DataFrame):
            raise TypeError("На вход получен не pandas.DataFrame")
        self.data = data.copy()
        self.removed_columns = []
        self.fill_values = {}
        self.categorical_columns = []
        self.one_hot_columns = []
        self.numeric_columns = []
        self.scaling_params = {}
        self.normalization_method = None

    def remove_missing(self, threshold: float = 0.5):
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold должен быть в диапазоне [0, 1]")
        missing_ratio = self.data.isna().mean()
        self.removed_columns = missing_ratio[missing_ratio > threshold].index.tolist()
        self.data.drop(columns=self.removed_columns, inplace=True)

        for column in self.data.columns:
            if self.data[column].isna().any():
                if pd.api.types.is_numeric_dtype(self.data[column]):
                    value = self.data[column].median()
                else:
                    value = self.data[column].mode().iloc[0]
                self.fill_values[column] = value
                self.data[column] = self.data[column].fillna(value)
        return self

    def encode_categorical(self):
        self.categorical_columns = self.data.select_dtypes(
            include=["object", "category", "string"]
        ).columns.tolist()

        if self.categorical_columns:
            encoded = pd.get_dummies(self.data[self.categorical_columns], drop_first=False)
            self.one_hot_columns = encoded.columns.tolist()
            self.data = pd.concat(
                [self.data.drop(columns=self.categorical_columns), encoded],
                axis=1
            )
        return self

    def normalize_numeric(self, method: str = "minmax"):
        if method not in {"minmax", "std"}:
            raise ValueError("Метод нормализации должен быть 'minmax' или 'std'")
        self.normalization_method = method
        self.numeric_columns = self.data.select_dtypes(include=[numpy.number]).columns.tolist()

        if method == "minmax":
            for col in self.numeric_columns:
                min_val = self.data[col].min()
                max_val = self.data[col].max()
                self.scaling_params[col] = (min_val, max_val)
                if max_val != min_val:
                    self.data[col] = (self.data[col] - min_val) / (max_val - min_val)
                else:
                    self.data[col] = 0.0
        else:
            for col in self.numeric_columns:
                mean = self.data[col].mean()
                std = self.data[col].std()
                self.scaling_params[col] = (mean, std)
                if std != 0:
                    self.data[col] = (self.data[col] - mean) / std
                else:
                    self.data[col] = 0.0
        return self

    def fit(self, threshold: float = 0.5, method: str = "minmax"):
        self.remove_missing(threshold)
        self.required_input_columns = self.data.columns.tolist()
        self.encode_categorical()
        self.normalize_numeric(method)
        return self

    def transform(self, new_data: pd.DataFrame):
        if not isinstance(new_data, pd.DataFrame):
            raise TypeError("На вход transform ожидается pandas.DataFrame")
        data = new_data.copy()
        data.drop(columns=self.removed_columns, errors="ignore", inplace=True)
        for col, value in self.fill_values.items():
            if col in data.columns:
                data[col] = data[col].fillna(value)
        categorical_cols = data.select_dtypes(
            include=["object", "category", "string"]
        ).columns.tolist()
        encoded = pd.get_dummies(data[categorical_cols], drop_first=False)
        data = pd.concat(
            [data.drop(columns=categorical_cols), encoded],
            axis=1
        )
        for col in self.numeric_columns:
            if col not in data.columns:
                data[col] = 0.0
        for col in self.one_hot_columns:
            if col not in data.columns:
                data[col] = 0
        data = data[self.numeric_columns + self.one_hot_columns]
        if self.normalization_method == "minmax":
            for col, (min_val, max_val) in self.scaling_params.items():
                if max_val != min_val:
                    data[col] = (data[col] - min_val) / (max_val - min_val)
                else:
                    data[col] = 0.0
        else:
            for col, (mean, std) in self.scaling_params.items():
                if std != 0:
                    data[col] = (data[col] - mean) / std
                else:
                    data[col] = 0.0
        return data

    def fit_transform(self, threshold: float = 0.5, method: str = "minmax"):
        self.fit(threshold, method)
        return self.data
