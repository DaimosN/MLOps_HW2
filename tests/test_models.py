import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import pytest
from models.baseline import BaselineModel


def test_baseline_model_initialization():
    """Тест инициализации baseline модели"""
    model = BaselineModel()
    assert model.model is not None
    assert len(model.features) == 5


def test_data_generation():
    """Тест генерации данных"""
    model = BaselineModel()
    df = model.generate_data(100)

    assert len(df) == 100
    assert 'price' in df.columns
    assert all(feature in df.columns for feature in model.features)


def test_model_training():
    """Тест обучения модели"""
    model = BaselineModel()
    df = model.generate_data(50)
    metrics = model.train(df)

    assert 'mae' in metrics
    assert 'mse' in metrics
    assert 'r2' in metrics
    assert isinstance(metrics['r2'], float)