from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.stats import kurtosis, skew
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover - optional dependency fallback
    XGBClassifier = None

try:
    from tslearn.neighbors import KNeighborsTimeSeriesClassifier
except ImportError:  # pragma: no cover - optional dependency fallback
    KNeighborsTimeSeriesClassifier = None


RANDOM_STATE = 42
N_SPLITS = 5


@dataclass
class ModelResult:
    name: str
    estimator: object
    cv_mean: float
    cv_std: float
    supports_proba: bool
    is_dtw: bool = False


def load_data(data_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Load the Kaggle competition CSV files."""
    train_df = pd.read_csv(data_dir / "train.csv", header=None)
    test_df = pd.read_csv(data_dir / "test.csv")

    y_train = train_df.iloc[:, 0].to_numpy(dtype=int)
    X_train = train_df.iloc[:, 1:].to_numpy(dtype=float)
    test_ids = test_df.iloc[:, 0].astype(str).tolist()
    X_test = test_df.iloc[:, 1:].to_numpy(dtype=float)

    return X_train, y_train, X_test, test_ids


def _safe_stat(func, values: np.ndarray) -> float:
    try:
        result = func(values)
        if np.isnan(result):
            return 0.0
        return float(result)
    except Exception:
        return 0.0


def _zero_crossings(values: np.ndarray) -> float:
    signs = np.sign(values)
    signs[signs == 0] = 1
    return float(np.sum(signs[:-1] != signs[1:]))


def _autocorr(values: np.ndarray, lag: int) -> float:
    if values.size <= lag:
        return 0.0

    x = values[:-lag]
    y = values[lag:]
    if np.std(x) == 0 or np.std(y) == 0:
        return 0.0

    corr = np.corrcoef(x, y)[0, 1]
    if np.isnan(corr):
        return 0.0
    return float(corr)


def _top_fft_magnitudes(values: np.ndarray, n_coeffs: int = 10) -> np.ndarray:
    magnitudes = np.abs(np.fft.rfft(values))
    if magnitudes.size < n_coeffs:
        magnitudes = np.pad(magnitudes, (0, n_coeffs - magnitudes.size))
    top = np.sort(magnitudes)[-n_coeffs:][::-1]
    return top.astype(float)


def extract_features(series: np.ndarray) -> np.ndarray:
    """Extract statistical and frequency-domain features from one series."""
    values = np.asarray(series, dtype=float)

    features: list[float] = [
        float(np.mean(values)),
        float(np.std(values)),
        float(np.min(values)),
        float(np.max(values)),
        float(np.median(values)),
        float(np.percentile(values, 25)),
        float(np.percentile(values, 75)),
        _safe_stat(lambda x: skew(x, bias=False), values),
        _safe_stat(lambda x: kurtosis(x, bias=False), values),
        _zero_crossings(values),
        float(np.sum(values**2)),
    ]

    features.extend(_top_fft_magnitudes(values, n_coeffs=10).tolist())
    features.extend(
        [
            _autocorr(values, 1),
            _autocorr(values, 2),
            _autocorr(values, 3),
            float(len(find_peaks(values)[0])),
        ]
    )

    return np.asarray(features, dtype=float)


def build_feature_matrix(series_matrix: np.ndarray) -> np.ndarray:
    return np.vstack([extract_features(row) for row in series_matrix])


def build_candidate_models(n_classes: int) -> list[tuple[str, object, bool]]:
    models: list[tuple[str, object, bool]] = [
        (
            "random_forest",
            RandomForestClassifier(
                n_estimators=500,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            True,
        ),
        (
            "svm_rbf",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        SVC(
                            C=10,
                            gamma="scale",
                            kernel="rbf",
                            probability=True,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            True,
        ),
        ("gradient_boosting", GradientBoostingClassifier(random_state=RANDOM_STATE), True),
    ]

    if XGBClassifier is not None:
        models.append(
            (
                "xgboost",
                XGBClassifier(
                    n_estimators=150,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    objective="multi:softprob",
                    num_class=n_classes,
                    eval_metric="mlogloss",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                    tree_method="hist",
                ),
                True,
            )
        )

    for k in (3, 5, 7):
        models.append(
            (
                f"knn_{k}",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("clf", KNeighborsClassifier(n_neighbors=k)),
                    ]
                ),
                True,
            )
        )

    return models


def evaluate_feature_models(X_features: np.ndarray, y_train: np.ndarray) -> list[ModelResult]:
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    results: list[ModelResult] = []

    for name, estimator, supports_proba in build_candidate_models(n_classes=len(np.unique(y_train))):
        print(f"Evaluating {name}...", flush=True)
        scores = cross_val_score(estimator, X_features, y_train, cv=cv, scoring="accuracy", n_jobs=1)
        results.append(
            ModelResult(
                name=name,
                estimator=estimator,
                cv_mean=float(scores.mean()),
                cv_std=float(scores.std()),
                supports_proba=supports_proba,
            )
        )
        print(f"  {name}: mean={scores.mean():.4f} std={scores.std():.4f}", flush=True)

    return results


def evaluate_dtw_model(X_train: np.ndarray, y_train: np.ndarray) -> ModelResult | None:
    if KNeighborsTimeSeriesClassifier is None:
        return None

    # DTW on the full 1460-step series is very expensive for 5-fold CV.
    # A light downsampling keeps the shape signal while making the comparison practical.
    dtw_X = X_train[:, ::8, np.newaxis]
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    estimator = KNeighborsTimeSeriesClassifier(n_neighbors=1, metric="dtw")
    print("Evaluating dtw_1nn...", flush=True)
    scores = cross_val_score(estimator, dtw_X, y_train, cv=cv, scoring="accuracy", n_jobs=1)
    print(f"  dtw_1nn: mean={scores.mean():.4f} std={scores.std():.4f}", flush=True)
    return ModelResult(
        name="dtw_1nn",
        estimator=estimator,
        cv_mean=float(scores.mean()),
        cv_std=float(scores.std()),
        supports_proba=False,
        is_dtw=True,
    )


def evaluate_soft_voting(results: list[ModelResult], X_features: np.ndarray, y_train: np.ndarray) -> ModelResult | None:
    proba_models = [result for result in results if result.supports_proba]
    if len(proba_models) < 3:
        return None

    top_three = sorted(proba_models, key=lambda item: item.cv_mean, reverse=True)[:3]
    estimators = [(result.name, result.estimator) for result in top_three]
    ensemble = VotingClassifier(estimators=estimators, voting="soft", n_jobs=-1)

    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    print("Evaluating soft_voting_top3...", flush=True)
    scores = cross_val_score(ensemble, X_features, y_train, cv=cv, scoring="accuracy", n_jobs=1)
    print(f"  soft_voting_top3: mean={scores.mean():.4f} std={scores.std():.4f}", flush=True)

    return ModelResult(
        name="soft_voting_top3",
        estimator=ensemble,
        cv_mean=float(scores.mean()),
        cv_std=float(scores.std()),
        supports_proba=True,
    )


def fit_and_predict(
    best_result: ModelResult,
    X_train_features: np.ndarray,
    y_train: np.ndarray,
    X_test_features: np.ndarray,
    X_train_raw: np.ndarray,
    X_test_raw: np.ndarray,
) -> np.ndarray:
    if best_result.is_dtw:
        model = best_result.estimator
        model.fit(X_train_raw[:, ::8, np.newaxis], y_train)
        predictions = model.predict(X_test_raw[:, ::8, np.newaxis])
        return np.asarray(predictions, dtype=int)

    model = best_result.estimator
    model.fit(X_train_features, y_train)
    predictions = model.predict(X_test_features)
    return np.asarray(predictions, dtype=int)


def print_results(results: list[ModelResult], dtw_result: ModelResult | None, ensemble_result: ModelResult | None) -> None:
    print("Cross-validation results:", flush=True)
    for result in sorted(results, key=lambda item: item.cv_mean, reverse=True):
        print(f"  {result.name:20s} mean={result.cv_mean:.4f} std={result.cv_std:.4f}", flush=True)

    if ensemble_result is not None:
        print(f"  {ensemble_result.name:20s} mean={ensemble_result.cv_mean:.4f} std={ensemble_result.cv_std:.4f}", flush=True)

    if dtw_result is not None:
        print(f"  {dtw_result.name:20s} mean={dtw_result.cv_mean:.4f} std={dtw_result.cv_std:.4f}", flush=True)


def select_best_model(results: list[ModelResult], dtw_result: ModelResult | None, ensemble_result: ModelResult | None) -> ModelResult:
    candidates = list(results)
    if ensemble_result is not None:
        candidates.append(ensemble_result)
    if dtw_result is not None:
        candidates.append(dtw_result)
    return max(candidates, key=lambda item: item.cv_mean)


def main() -> None:
    warnings.filterwarnings("ignore")

    data_dir = Path(__file__).resolve().parent
    X_train_raw, y_train, X_test_raw, test_ids = load_data(data_dir)

    print(f"Loaded train shape: {X_train_raw.shape}")
    print(f"Loaded test shape:  {X_test_raw.shape}")
    print("Extracting engineered features...")
    X_train_features = build_feature_matrix(X_train_raw)
    X_test_features = build_feature_matrix(X_test_raw)

    feature_results = evaluate_feature_models(X_train_features, y_train)
    dtw_result = evaluate_dtw_model(X_train_raw, y_train)
    ensemble_result = evaluate_soft_voting(feature_results, X_train_features, y_train)

    print_results(feature_results, dtw_result, ensemble_result)

    best_result = select_best_model(feature_results, dtw_result, ensemble_result)
    print(f"Selected model: {best_result.name} (cv_mean={best_result.cv_mean:.4f})", flush=True)

    predictions = fit_and_predict(
        best_result=best_result,
        X_train_features=X_train_features,
        y_train=y_train,
        X_test_features=X_test_features,
        X_train_raw=X_train_raw,
        X_test_raw=X_test_raw,
    )

    submission = pd.DataFrame({"Id": test_ids, "label": predictions})
    submission_path = data_dir / "submission.csv"
    submission.to_csv(submission_path, index=False)
    print(f"Saved submission to: {submission_path}", flush=True)
    print(submission.head(), flush=True)


if __name__ == "__main__":
    main()