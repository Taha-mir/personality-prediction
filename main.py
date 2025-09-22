# main.py
from src.data_preprocessing import prepare_data
from src.train_models import train_classical_models, train_ann
from src.evaluate import eval_model
import joblib

def run_all():
    pipeline = prepare_data("data/personality_dataset.csv")
    X_train = pipeline['X_train']
    X_val = pipeline['X_val']
    X_test = pipeline['X_test']
    y_train = pipeline['y_train']
    y_val = pipeline['y_val']
    y_test = pipeline['y_test']

    # train classical
    models = train_classical_models(X_train, y_train, X_val, y_val, save_dir="models")
    # evaluate each
    for name, m in models.items():
        print("Evaluating:", name)
        eval_model(m, X_test, y_test, model_name=name)

    # train ann
    ann = train_ann(X_train, y_train, X_val, y_val, save_path="models/ann.h5")
    # keras evaluate wrapper (load via evaluate.py if desired)
    print("Done.")

if __name__ == "__main__":
    run_all()
