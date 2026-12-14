import argparse

from model_pipeline import (
    evaluate_model,
    load_model,
    predict,
    prepare_data,
    save_model,
    train_and_log,
    train_model,
)

__all__ = [
    "prepare_data",
    "train_and_log",
    "train_model",
    "save_model",
    "load_model",
    "evaluate_model",
    "predict",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="iris.csv")
    parser.add_argument("--target", default="target")
    parser.add_argument("--model", default="models/model.joblib")
    args = parser.parse_args()
    x_train, x_test, y_train, y_test = prepare_data(args.data, args.target)
    model = train_model(x_train, y_train)
    save_model(model, args.model)
    model = load_model(args.model)
    print(evaluate_model(model, x_test, y_test))
    print("Prediction:", predict(model, x_test.iloc[:1]))


if __name__ == "__main__":
    main()
