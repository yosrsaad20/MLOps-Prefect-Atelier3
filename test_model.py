from pathlib import Path

from model_pipeline import (
    evaluate_model, load_model, predict, prepare_data, save_model, train_model,
)

DATA = Path(__file__).with_name("iris.csv")


def test_pipeline(tmp_path):
    x_train, x_test, y_train, y_test = prepare_data(DATA)
    assert len(x_train) == 120
    assert len(x_test) == 30
    model = train_model(x_train, y_train)
    path = tmp_path / "model.joblib"
    save_model(model, path)
    restored = load_model(path)
    assert evaluate_model(restored, x_test, y_test)["accuracy"] >= 0.8
    assert len(predict(restored, x_test.iloc[:1])) == 1
