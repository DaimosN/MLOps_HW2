import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import pytest
import pandas as pd
import numpy as np
from data.preprocessor import DataPreprocessor


def test_preprocessor_initialization():
    """Тест инициализации препроцессора"""
    preprocessor = DataPreprocessor()
    assert preprocessor.scaler is not None
    assert not preprocessor.is_fitted


def test_missing_values_handling():
    """Тест обработки пропущенных значений"""
    preprocessor = DataPreprocessor()
    df = preprocessor.generate_data(100)

    # Проверяем наличие пропусков
    assert df['year_built'].isna().sum() > 0

    # Обрабатываем пропуски
    df_processed = preprocessor.handle_missing_values(df)
    assert df_processed['year_built'].isna().sum() == 0


def test_feature_creation():
    """Тест создания новых признаков"""
    preprocessor = DataPreprocessor()
    df = preprocessor.generate_data(100)
    df_with_new_features = preprocessor.create_new_features(df)

    assert 'house_age' in df_with_new_features.columns
    assert 'sqft_per_room' in df_with_new_features.columns


def test_data_preparation_pipeline():
    """Тест полного пайплайна предобработки"""
    preprocessor = DataPreprocessor()
    df = preprocessor.generate_data(100)
    X, y, features = preprocessor.prepare_data(df)

    assert X.shape[0] == len(y)
    assert len(features) == 7  # 5 оригинальных + 2 новых признака