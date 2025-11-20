# House Price Prediction MLOps Project

Проект для предсказания цен на дома с применением MLOps практик.

## Стратегия ветвления

Мы используем **GitHub Flow**:

- `main` - основная ветка, всегда в рабочем состоянии
- `feature/*` - ветки для новых функций
- `hotfix/*` - ветки для срочных исправлений

### Процесс разработки:

1. Создать feature-ветку от `main`
2. Разработать функциональность с коммитами по Conventional Commits
3. Создать Pull Request в `main`
4. Пройти code review и проверки CI/CD
5. Смержить PR после аппрува
6. Создать тегированный релиз

## Установка и запуск

```bash
# Установка зависимостей
pip install -r requirements.txt

# Запуск тестов
pytest tests/

# Обучение baseline модели
python -m src.models.baseline