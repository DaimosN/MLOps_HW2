import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib


class DataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.features = ['square_footage', 'bedrooms', 'bathrooms', 'year_built', 'location_quality']
        self.is_fitted = False

    def generate_data(self, n_samples=1000):
        """Генерация синтетических данных с добавлением пропусков"""
        np.random.seed(42)

        data = {
            'square_footage': np.random.normal(1500, 500, n_samples),
            'bedrooms': np.random.randint(1, 6, n_samples),
            'bathrooms': np.random.randint(1, 4, n_samples),
            'year_built': np.random.randint(1950, 2020, n_samples),
            'location_quality': np.random.normal(0, 1, n_samples)
        }

        df = pd.DataFrame(data)

        # Добавляем пропуски для демонстрации (5% данных)
        mask = np.random.random(len(df)) < 0.05
        df.loc[mask, 'year_built'] = np.nan

        # Генерация целевой переменной
        df['price'] = (
                df['square_footage'] * 100 +
                df['bedrooms'] * 50000 +
                df['bathrooms'] * 30000 +
                (df['year_built'].fillna(1985) - 1950) * 1000 +  # Заполнение пропусков для генерации цены
                df['location_quality'] * 20000 +
                np.random.normal(0, 50000, n_samples)
        )

        return df

    def handle_missing_values(self, df):
        """Обработка пропущенных значений"""
        df_processed = df.copy()

        # Заполняем пропуски в year_built медианным значением
        df_processed['year_built'] = df_processed['year_built'].fillna(
            df_processed['year_built'].median()
        )

        return df_processed

    def create_new_features(self, df):
        """Создание новых признаков"""
        df_processed = df.copy()

        # Новый признак: возраст дома
        current_year = 2024
        df_processed['house_age'] = current_year - df_processed['year_built']

        # Новый признак: площадь на комнату
        df_processed['sqft_per_room'] = df_processed['square_footage'] / (
                df_processed['bedrooms'] + df_processed['bathrooms']
        )

        return df_processed

    def scale_features(self, df):
        """Масштабирование признаков"""
        if not self.is_fitted:
            df_scaled = self.scaler.fit_transform(df)
            self.is_fitted = True
        else:
            df_scaled = self.scaler.transform(df)

        return df_scaled

    def prepare_data(self, df, scale_features=True):
        """Полный пайплайн предобработки данных"""
        # Обработка пропусков
        df_processed = self.handle_missing_values(df)

        # Создание новых признаков
        df_processed = self.create_new_features(df_processed)

        # Выбор финального набора признаков
        final_features = self.features + ['house_age', 'sqft_per_room']
        X = df_processed[final_features]
        y = df_processed['price']

        # Масштабирование
        if scale_features:
            X_scaled = self.scale_features(X)
            return X_scaled, y, final_features
        else:
            return X, y, final_features

    def save_preprocessor(self, path='models/preprocessor_v0.2.0.pkl'):
        """Сохранение препроцессора"""
        joblib.dump({
            'scaler': self.scaler,
            'features': self.features,
            'is_fitted': self.is_fitted
        }, path)

    def load_preprocessor(self, path='models/preprocessor_v0.2.0.pkl'):
        """Загрузка препроцессора"""
        preprocessor_data = joblib.load(path)
        self.scaler = preprocessor_data['scaler']
        self.features = preprocessor_data['features']
        self.is_fitted = preprocessor_data['is_fitted']