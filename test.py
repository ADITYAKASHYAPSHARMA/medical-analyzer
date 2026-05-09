import joblib
import numpy as np

model = joblib.load("models/stackingensemble_model.joblib")
X = np.random.rand(1, 768)

# monkey patch multi_class
if hasattr(model, 'final_estimator_') and not hasattr(model.final_estimator_, 'multi_class'):
    setattr(model.final_estimator_, 'multi_class', 'auto')
for name, est in getattr(model, 'named_estimators_', {}).items():
    if not hasattr(est, 'multi_class'):
        setattr(est, 'multi_class', 'auto')

try:
    print("Trying to predict...")
    model.predict(X)
    print("Success")
except Exception as e:
    print("Error:", repr(e))

# try patching monotonic_cst
print("Patching monotonic_cst...")
if 'rf' in getattr(model, 'named_estimators_', {}):
    rf_model = model.named_estimators_['rf']
    if hasattr(rf_model, 'estimators_'):
        for tree in rf_model.estimators_:
            if not hasattr(tree, 'monotonic_cst'):
                setattr(tree, 'monotonic_cst', None)

try:
    print("Trying to predict again...")
    model.predict(X)
    print("Success")
except Exception as e:
    print("Error:", repr(e))
