from pathlib import Path
import os
import tempfile

matplotlib_cache_dir = Path(tempfile.gettempdir()) / "miniproject_matplotlib_cache"
matplotlib_cache_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_cache_dir))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import KNNImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

# ----------------------------------------------------------------------------
# Cấu hình
# ----------------------------------------------------------------------------

TARGET = "Recovery_Score"
ID_COLUMN = "Athlete_ID"

NUMERIC_FEATURES = [
    "Day", "Day_of_Week", "Week",
    "Age",
    "Training_Duration_Min", "Training_Intensity", "Caffeine_Intake_mg",
    "HRV_ms", "Resting_Heart_Rate", "Sleep_Duration_Hours",
    "Energy_Level", "Mood_Score", "Muscle_Soreness", "Stress_Level",
]

# Chỉ dùng TRƯỚC khi encode — sau encode các cột này bị thay bằng dummies
CAT_FEATURES_RAW = ["Gender", "Sport_Type", "Training_Type"]

CAL_FEATURES = [
    "Training_Load", "Sleep_Deficit", "ANS_ratio", "Subjective_index", "Strain_per_sleep",
]
TIME_FEATURES = [
    "HRV_dev", "Acute_load_3d",
]

# Các feature muốn loại khỏi model (chỉ giữ lại 8 feature: HRV_ms, Energy_Level, Sleep_Duration_Hours, Stress_Level, Week, Mood_Score, Day, Muscle_Soreness)
EXCLUDE_FEATURES = {

}

RANDOM_STATE = 42
TEST_SIZE = 0.25

# Stress_Level ordinal mapping (Low < Medium < High)
ORD = {"Low": 0, "Medium": 1, "High": 2}

# ----------------------------------------------------------------------------
# 1. Đọc dữ liệu
# ----------------------------------------------------------------------------

def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu: {path}")
    df = pd.read_csv(path)
    print(f"Đã đọc {path.name}: {df.shape}")
    return df

# ----------------------------------------------------------------------------
# 2. Split theo thời gian (per-athlete)
# ----------------------------------------------------------------------------

def time_based_split(df: pd.DataFrame, test_size: float = TEST_SIZE):
    """
    Với mỗi athlete: sort theo Day, lấy (1-test_size) ngày đầu → train,
    test_size ngày cuối → test.
    Tránh lệch athlete và leak tương lai vào quá khứ.
    """
    train_parts, test_parts = [], []
    for _, group in df.groupby(ID_COLUMN):
        group_sorted = group.sort_values("Day")
        split_idx = max(1, int(len(group_sorted) * (1 - test_size)))
        train_parts.append(group_sorted.iloc[:split_idx])
        test_parts.append(group_sorted.iloc[split_idx:])

    df_train = pd.concat(train_parts).reset_index(drop=True)
    df_test  = pd.concat(test_parts).reset_index(drop=True)
    print(f"Train: {len(df_train)} rows | Test: {len(df_test)} rows")
    return df_train, df_test

# ----------------------------------------------------------------------------
# 3. Imputation — fit trên train, transform cả hai (cùng hệ quy chiếu)
# ----------------------------------------------------------------------------

KNN_FEATURES = ["Mood_Score", "Energy_Level", "HRV_ms"]
USE_STRESS   = True


def build_knn_matrix(df: pd.DataFrame, features: list, use_stress: bool = True) -> pd.DataFrame:
    X = df[features].copy()
    if use_stress:
        X["Stress_ord"] = df["Stress_Level"].map(ORD)
    X["Sleep"] = df["Sleep_Duration_Hours"].copy()
    return X


class KNNImputerModule:
    def __init__(self, k: int = 15, features: list = None, use_stress: bool = True):
        self.k          = k
        self.features   = features or KNN_FEATURES
        self.use_stress = use_stress
        self.scaler     = StandardScaler()
        self.imputer    = KNNImputer(n_neighbors=k)
        self.sleep_index = None

    def fit(self, df: pd.DataFrame) -> "KNNImputerModule":
        if df["Training_Intensity"].isna().sum() > 0:
            mode_val = df["Training_Intensity"].mode()[0]
            df = df.copy()
            df["Training_Intensity"] = df["Training_Intensity"].fillna(mode_val)

        mat = build_knn_matrix(df, self.features, self.use_stress)
        self.scaler.fit(mat)
        self.imputer.fit(self.scaler.transform(mat))
        self.sleep_index = mat.columns.get_loc("Sleep")
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if df["Training_Intensity"].isna().sum() > 0:
            mode_val = df["Training_Intensity"].mode()[0]
            df["Training_Intensity"] = df["Training_Intensity"].fillna(mode_val)

        was_missing = df["Sleep_Duration_Hours"].isna()
        mat         = build_knn_matrix(df, self.features, self.use_stress)

        # FIX: inverse_transform sau khi impute để lấy lại đơn vị gốc (giờ)
        mat_scaled   = self.scaler.transform(mat)
        mat_imputed  = self.imputer.transform(mat_scaled)
        mat_original = self.scaler.inverse_transform(mat_imputed)

        df["Sleep_Duration_Hours"] = mat_original[:, self.sleep_index]
        df["Sleep_was_missing"]    = was_missing.astype(int)
        return df


def run_knn_imputation(df_train: pd.DataFrame, df_test: pd.DataFrame, k: int = 15):
    imputer = KNNImputerModule(k=k)
    imputer.fit(df_train)
    return imputer.transform(df_train), imputer.transform(df_test), imputer



def add_recovery_lag(df_train: pd.DataFrame, df_test: pd.DataFrame):
    """
    Tạo feature Recovery_lag1 (Recovery_Score ngày hôm trước).

    Hàm này được giữ lại để dùng trong tương lai nếu cần thêm lag feature.
    Hiện tại KHÔNG được gọi trong pipeline chính (run_regression_experiment)
    vì mô hình hiện tại không dùng Recovery_lag1 như một feature đầu vào.

    Cách dùng khi cần:
        df_train, df_test = add_recovery_lag(df_train, df_test)

    Logic fill NaN (ngày đầu tiên của mỗi athlete):
    - Train : fill bằng 0 (không có thông tin trước đó).
    - Test  : fill bằng Recovery_Score cuối cùng của athlete đó trong train.
              Nếu athlete hoàn toàn mới → 0.
    Không dùng mean(TARGET) để fill — tránh leakage.
    """
    # Train
    df_train = df_train.copy()
    df_train["Recovery_lag1"] = df_train.groupby(ID_COLUMN)[TARGET].shift(1)
    df_train["is_first_day"]  = df_train["Recovery_lag1"].isna().astype(int)
    df_train["Recovery_lag1"] = df_train["Recovery_lag1"].fillna(0)

    # Giá trị Recovery_Score cuối cùng của mỗi athlete trong train
    last_train_score = df_train.groupby(ID_COLUMN)[TARGET].last()

    # Test
    df_test = df_test.copy()
    df_test["Recovery_lag1"] = df_test.groupby(ID_COLUMN)[TARGET].shift(1)
    df_test["is_first_day"]  = df_test["Recovery_lag1"].isna().astype(int)

    def _fill_first_day(group):
        athlete = group.name
        group["Recovery_lag1"] = group["Recovery_lag1"].fillna(
            last_train_score.get(athlete, 0)
        )
        return group

    df_test = df_test.groupby(ID_COLUMN, group_keys=False).apply(_fill_first_day)
    return df_train, df_test

# ----------------------------------------------------------------------------
# 5. Encoding — fit trên train, transform cả hai
#    Tách 2 preprocessor theo loại model (đề xuất notebook):
#    - Linear : Stress ordinal + nominal OneHot  → nhiều cột hơn, phù hợp hồi quy
#    - Tree   : Stress ordinal + nominal Ordinal → ít cột hơn, phù hợp cây quyết định
# ----------------------------------------------------------------------------

def _get_num_cols(df_train: pd.DataFrame, extra_drop=None) -> list:
    """Trả về danh sách numeric cols sau khi loại TARGET, ID, cat, flag cols."""
    always_drop = {TARGET, ID_COLUMN, "Stress_Level", "Sleep_was_missing", "is_first_day"}
    if extra_drop:
        always_drop |= set(extra_drop)
    drop_cols = always_drop | set(CAT_FEATURES_RAW)
    return [
        c for c in df_train.columns
        if c not in drop_cols
        and pd.api.types.is_numeric_dtype(df_train[c])
    ]


def build_linear_preprocessor(df_train: pd.DataFrame) -> ColumnTransformer:
    """
    Preprocessor cho model TUYẾN TÍNH:
    - OrdinalEncoder  : Stress_Level (Low=0, Medium=1, High=2)
    - OneHotEncoder   : Gender, Sport_Type, Training_Type  (drop='first')
    - RobustScaler    : tất cả numeric còn lại
    Fit trên df_train (raw, chưa encode Stress).
    """
    cat_cols = [c for c in CAT_FEATURES_RAW if c in df_train.columns and c not in EXCLUDE_FEATURES]
    num_cols = _get_num_cols(df_train, extra_drop=EXCLUDE_FEATURES)

    transformers = []
    
    if "Stress_Level" not in EXCLUDE_FEATURES and "Stress_Level" in df_train.columns:
        transformers.append(("stress", OrdinalEncoder(
            categories=[["Low", "Medium", "High"]],
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        ), ["Stress_Level"]))
        
    if cat_cols:
        transformers.append(("cat", OneHotEncoder(
            handle_unknown="ignore",
            drop="first",
            sparse_output=False,
        ), cat_cols))
        
    if num_cols:
        transformers.append(("num", RobustScaler(), num_cols))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )
    preprocessor.fit(df_train)
    return preprocessor


def build_tree_preprocessor(df_train: pd.DataFrame) -> ColumnTransformer:
    """
    Preprocessor cho model CÂY (Decision Tree, Random Forest):
    - OrdinalEncoder  : Stress_Level (Low=0, Medium=1, High=2)
    - OrdinalEncoder  : Gender, Sport_Type, Training_Type  (label encode)
    - RobustScaler    : tất cả numeric còn lại
    Fit trên df_train (raw, chưa encode Stress).
    """
    cat_cols = [c for c in CAT_FEATURES_RAW if c in df_train.columns and c not in EXCLUDE_FEATURES]
    num_cols = _get_num_cols(df_train, extra_drop=EXCLUDE_FEATURES)

    transformers = []
    
    if "Stress_Level" not in EXCLUDE_FEATURES and "Stress_Level" in df_train.columns:
        transformers.append(("stress", OrdinalEncoder(
            categories=[["Low", "Medium", "High"]],
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        ), ["Stress_Level"]))
        
    if cat_cols:
        transformers.append(("cat", OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        ), cat_cols))
        
    if num_cols:
        transformers.append(("num", RobustScaler(), num_cols))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )
    preprocessor.fit(df_train)
    return preprocessor

# ----------------------------------------------------------------------------
# 6. Tách features / target
# ----------------------------------------------------------------------------

def split_X_y(df: pd.DataFrame):
    drop_cols = [TARGET, ID_COLUMN]
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    y = df[TARGET]
    return X, y

# ----------------------------------------------------------------------------
# 7. Models
# ----------------------------------------------------------------------------

def get_linear_estimators() -> dict:
    return {
        "Linear Regression": LinearRegression(),
    }


def get_tree_estimators() -> dict:
    return {
        "Decision Tree":          DecisionTreeRegressor(max_depth=6, random_state=RANDOM_STATE),
        "Decision Tree No Limit": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "Random Forest":          RandomForestRegressor(
            n_estimators=100, 
            max_depth=10,
            random_state=RANDOM_STATE, 
            n_jobs=-1,
        ),
        "XGBoost Regression": XGBRegressor(
            random_state=42,
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.8,
            colsample_bytree=0.8,
            random_sate=RANDOM_STATE,
            n_jobs=-1,
        ),
        "LightGBM Regression": LGBMRegressor(
            random_state=42,
            n_estimators=200,
            num_leaves=31,
            learning_rate=0.05,
            max_depth=-1,
            min_child_samples=30,
            n_jobs=-1,
            verbose=-1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_sate=RANDOM_STATE,
        )
    }


def get_model_estimators() -> dict:
    """Trả về toàn bộ model (dùng cho learning curve / overfit chart)."""
    return {**get_linear_estimators(), **get_tree_estimators()}


def evaluate_model(model_name, model, X_train, y_train, X_test, y_test) -> dict:
    y_tr = model.predict(X_train)
    y_te = model.predict(X_test)
    tr_mse = mean_squared_error(y_train, y_tr)
    te_mse = mean_squared_error(y_test,  y_te)
    return {
        "Model":      model_name,
        "Train MAE":  mean_absolute_error(y_train, y_tr),
        "Test MAE":   mean_absolute_error(y_test,  y_te),
        "Train MSE":  tr_mse,
        "Test MSE":   te_mse,
        "Train RMSE": np.sqrt(tr_mse),
        "Test RMSE":  np.sqrt(te_mse),
        "Train R2":   r2_score(y_train, y_tr),
        "Test R2":    r2_score(y_test,  y_te),
    }

# ----------------------------------------------------------------------------
# 8. Lưu kết quả & biểu đồ
# ----------------------------------------------------------------------------

def _slug(text: str) -> str:
    return text.lower().replace(" ", "_")


def save_comparison_chart(results_df: pd.DataFrame, output_dir: Path):
    output_dir.mkdir(exist_ok=True)
    for metric in ["Test RMSE", "Test R2"]:
        plt.figure(figsize=(10, 5))
        sns.barplot(data=results_df, x="Model", y=metric)
        plt.title(f"So sánh {metric} giữa các mô hình")
        plt.xticks(rotation=20)
        plt.tight_layout()
        plt.savefig(output_dir / f"model_comparison_{_slug(metric)}.png", dpi=150)
        plt.close()


def save_feature_importance(model, feature_names: list, output_dir: Path, model_name="light_gbm"):
    output_dir.mkdir(exist_ok=True)
    fi_df = (
        pd.DataFrame({"Feature": feature_names, "Importance": model.feature_importances_})
        .sort_values("Importance", ascending=False)
    )
    fi_df.to_csv(output_dir / f"{model_name}_feature_importance.csv", index=False)

    plt.figure(figsize=(10, 6))
    sns.barplot(data=fi_df.head(15), x="Importance", y="Feature")
    plt.title(f"Top 15 đặc trưng quan trọng nhất — {model_name.replace('_', ' ').title()}")
    plt.tight_layout()
    plt.savefig(output_dir / f"{model_name}_feature_importance.png", dpi=150)
    print("Đã lưu biểu đồ Feature Importance")
    plt.close()


def save_sample_predictions(model, X_test, y_test, output_dir: Path, n: int = 10):
    sx, sy = X_test.iloc[:n], y_test.iloc[:n]
    pred = model.predict(sx)
    pd.DataFrame({
        f"Actual {TARGET}":    sy.values,
        f"Predicted {TARGET}": pred,
        "Absolute Error":      np.abs(sy.values - pred),
    }).to_csv(output_dir / "sample_predictions.csv", index=False)



def save_shap_summary_plot(model, X_train: pd.DataFrame, output_dir: Path, model_name: str = "LGBM_Regressor"):
    """
    Vẽ và lưu biểu đồ SHAP Summary Plot cho các mô hình dạng Tree.
    """
    output_dir.mkdir(exist_ok=True)
    
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_train, check_additivity=False)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_train, show=False)
    
    plt.title(f"SHAP Summary Plot — {model_name.replace('_', ' ').title()}")
    plt.tight_layout()

    plt.savefig(output_dir / f"{model_name}_shap_summary.png", dpi=150)
    print("Đã lưu biểu đồ SHAP")
    plt.close()
    
    
def save_learning_curve_charts(X_train, y_train, X_test, y_test, output_dir: Path):
    """
    Learning curve với shuffle index để tránh bias thời gian khi lấy subset nhỏ.
    """
    output_dir.mkdir(exist_ok=True)
    # FIX: shuffle trước để các subset nhỏ không chỉ chứa ngày đầu tiên
    shuffled_idx = np.random.RandomState(RANDOM_STATE).permutation(len(X_train))
    X_shuf = X_train.iloc[shuffled_idx].reset_index(drop=True)
    y_shuf = y_train.iloc[shuffled_idx].reset_index(drop=True)

    rows = []
    for model_name, estimator in get_model_estimators().items():
        print(f"Đang tạo learning curve: {model_name}")
        for ratio in np.linspace(0.1, 1.0, 10):
            size = max(10, int(len(X_shuf) * ratio))
            model = clone(estimator)
            model.fit(X_shuf.iloc[:size], y_shuf.iloc[:size])
            r = evaluate_model(model_name, model,
                               X_shuf.iloc[:size], y_shuf.iloc[:size],
                               X_test, y_test)
            rows.append({"Model": model_name, "Train Size": size,
                         "Train RMSE": r["Train RMSE"], "Test RMSE": r["Test RMSE"],
                         "Train R2":   r["Train R2"],   "Test R2":   r["Test R2"]})

    lc_df = pd.DataFrame(rows)
    lc_df.to_csv(output_dir / "learning_curves_all_models.csv", index=False)

    for model_name in lc_df["Model"].unique():
        mdf  = lc_df[lc_df["Model"] == model_name]
        slug = _slug(model_name)
        for pair, ylabel in [
            (("Train RMSE", "Test RMSE"), "RMSE"),
            (("Train R2",   "Test R2"),   "R2 Score"),
        ]:
            plt.figure(figsize=(10, 5))
            for col in pair:
                plt.plot(mdf["Train Size"], mdf[col], marker="o", label=col)
            plt.xlabel("Số lượng mẫu train")
            plt.ylabel(ylabel)
            plt.title(f"Learning Curve {ylabel} — {model_name}")
            plt.legend(); plt.tight_layout()
            plt.savefig(output_dir / f"learning_curve_{slug}_{_slug(ylabel)}.png", dpi=150)
            plt.close()

    # Thêm biểu đồ tổng hợp so sánh tất cả các mô hình
    for metric in ["Test RMSE", "Test R2"]:
        plt.figure(figsize=(12, 6))
        for model_name in lc_df["Model"].unique():
            mdf = lc_df[lc_df["Model"] == model_name]
            plt.plot(mdf["Train Size"], mdf[metric], marker="o", label=model_name)
        plt.xlabel("Số lượng mẫu train")
        plt.ylabel(metric)
        plt.title(f"Learning Curve ({metric}) - Tất cả mô hình")
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(output_dir / f"learning_curve_all_{_slug(metric)}.png", dpi=150)
        plt.close()


def save_validation_curves(X_train, y_train, X_test, y_test, output_dir: Path):
    output_dir.mkdir(exist_ok=True)
    
    experiments = [
        # 1. DECISION TREE
        {
            "model_name": "Decision_Tree",
            "base_model": DecisionTreeRegressor(random_state=RANDOM_STATE),
            "param_name": "max_depth",
            "param_values": [3, 5, 7, 10, 15],
            "display_name": "Decision Tree No Limit"
        },
        
        # 2. RANDOM FOREST
        {
            "model_name": "Random_Forest_n_estimators",
            "base_model": RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1, max_depth=10),
            "param_name": "n_estimators",
            "param_values": [50, 100, 200, 300],
            "display_name": "Random Forest"
        },
        {
            "model_name": "Random_Forest_max_depth",
            "base_model": RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1, n_estimators=100),
            "param_name": "max_depth",
            "param_values": [5,7, 10, 15],
            "display_name": "Random Forest"
        },

        # 3. XGBOOST REGRESSION
        {
            "model_name": "XGBoost_n_estimators",
            "base_model": XGBRegressor(random_state=RANDOM_STATE, learning_rate=0.05, max_depth=3, n_jobs=-1),
            "param_name": "n_estimators",
            "param_values": [50, 100, 150, 200, 300],
            "display_name": "XGBoost Regression"
        },
        {
            "model_name": "XGBoost_learning_rate",
            "base_model": XGBRegressor(random_state=RANDOM_STATE, n_estimators=100, max_depth=3, n_jobs=-1),
            "param_name": "learning_rate",
            "param_values": [0.01, 0.05, 0.1, 0.15, 0.2, 0.3],
            "display_name": "XGBoost Regression"
        },
        {
            "model_name": "XGBoost_max_depth",
            "base_model": XGBRegressor(random_state=RANDOM_STATE, n_estimators=100, learning_rate=0.05, n_jobs=-1),
            "param_name": "max_depth",
            "param_values": [3, 5, 7, 10], 
            "display_name": "XGBoost Regression"
        },
        
        # 4. LIGHTGBM REGRESSION
        {
            "model_name": "LightGBM_num_leaves",
            "base_model": LGBMRegressor(random_state=RANDOM_STATE, n_jobs=-1, verbose=-1, max_depth=-1),
            "param_name": "num_leaves",
            "param_values": [20, 31, 35, 40],
            "display_name": "LightGBM Regression"
        },
        {
            "model_name": "LightGBM_min_child_samples",
            "base_model": LGBMRegressor(random_state=RANDOM_STATE, n_jobs=-1, verbose=-1, max_depth=-1, num_leaves=31),
            "param_name": "min_child_samples",
            "param_values": [10, 20, 50, 100],
            "display_name": "LightGBM Regression"
        }
    ]
    
    for exp in experiments:
        model_key = exp["model_name"]
        display_name = exp.get("display_name", model_key)
        param_name = exp["param_name"]
        param_values = exp["param_values"]
        base_model = exp["base_model"]
        
        print(f"Đang tạo validation curve cho {display_name} theo {param_name}...")
        
        rows = []
        for val in param_values:
            model = clone(base_model)
            model.set_params(**{param_name: val})
            model.fit(X_train, y_train)
            
            r = evaluate_model(f"{display_name} {param_name}={val}", model,
                               X_train, y_train, X_test, y_test)
            rows.append({
                param_name: val,
                "Train RMSE": r["Train RMSE"], "Test RMSE": r["Test RMSE"],
                "Train R2":   r["Train R2"],   "Test R2":   r["Test R2"],
            })
            
        curve_df = pd.DataFrame(rows)
        csv_filename = f"validation_curve_{_slug(model_key)}_{param_name}.csv"
        curve_df.to_csv(output_dir / csv_filename, index=False)
        
        for pair, ylabel in [
            (("Train RMSE", "Test RMSE"), "RMSE"),
            (("Train R2",   "Test R2"),   "R2 Score"),
        ]:
            plt.figure(figsize=(10, 5))
            for col in pair:
                plt.plot(curve_df[param_name], curve_df[col], marker="o", label=col)
            
            plt.xlabel(f"{param_name}")
            plt.ylabel(ylabel)
            plt.title(f"Validation Curve: {display_name} — {ylabel} theo {param_name}")
            plt.legend()
            plt.tight_layout()
            img_filename = f"validation_curve_{_slug(model_key)}_{param_name}_{_slug(ylabel)}.png"
            plt.savefig(output_dir / img_filename, dpi=150)
            plt.close()

# ----------------------------------------------------------------------------
# 9. Pipeline tổng thể (không data leakage)
# ----------------------------------------------------------------------------

def run_regression_experiment(data_path: Path, output_dir: Path):
    """
    Thứ tự chuẩn:
    Split → Impute → Encode/Scale (tách theo loại model) → Train → Save

    - Model tuyến tính  dùng build_linear_preprocessor (nominal → OneHot)
    - Model cây         dùng build_tree_preprocessor   (nominal → OrdinalEncoder)

    Lưu ý: add_recovery_lag() KHÔNG được gọi ở đây theo thiết kế hiện tại.
    """
    output_dir.mkdir(exist_ok=True)

    df_raw = load_data(data_path)
    df_raw = df_raw.sort_values([ID_COLUMN, "Day"]).reset_index(drop=True)

    # 1. Split per-athlete time-based — TRƯỚC mọi preprocessing
    df_train_raw, df_test_raw = time_based_split(df_raw)

    # 2. KNN Impute Sleep: fit trên train → transform cả hai
    df_train, df_test, knn_module = run_knn_imputation(df_train_raw, df_test_raw, k=15)

    # 3. Tách X / y (df vẫn giữ nguyên Stress_Level dạng string)
    X_train_raw, y_train = split_X_y(df_train)
    X_test_raw,  y_test  = split_X_y(df_test)

    # 4. Build 2 preprocessor — fit chỉ trên train
    linear_prep = build_linear_preprocessor(df_train)
    tree_prep   = build_tree_preprocessor(df_train)

    def _apply_prep(prep, X_raw_train, X_raw_test, df_idx_train, df_idx_test):
        names = prep.get_feature_names_out()
        Xtr = pd.DataFrame(prep.transform(X_raw_train), columns=names, index=df_idx_train)
        Xte = pd.DataFrame(prep.transform(X_raw_test),  columns=names, index=df_idx_test)
        return Xtr, Xte

    X_train_lin, X_test_lin = _apply_prep(
        linear_prep, X_train_raw, X_test_raw, df_train.index, df_test.index)
    X_train_tree, X_test_tree = _apply_prep(
        tree_prep, X_train_raw, X_test_raw, df_train.index, df_test.index)

    print(f"\nLinear preprocessor — số feature: {X_train_lin.shape[1]}")
    print(f"Tree preprocessor   — số feature: {X_train_tree.shape[1]}")

    # 5. Train & đánh giá — mỗi nhóm dùng đúng bộ feature
    trained_models, results = {}, []

    for name, est in get_linear_estimators().items():
        print(f"Huấn luyện (linear): {name}")
        model = clone(est)
        model.fit(X_train_lin, y_train)
        trained_models[name] = (model, X_train_lin, X_test_lin)
        r = evaluate_model(name, model, X_train_lin, y_train, X_test_lin, y_test)
        results.append(r)
        print(f"  Test RMSE={r['Test RMSE']:.4f} | Test R2={r['Test R2']:.4f}")

    for name, est in get_tree_estimators().items():
        print(f"Huấn luyện (tree): {name}")
        model = clone(est)
        model.fit(X_train_tree, y_train)
        trained_models[name] = (model, X_train_tree, X_test_tree)
        r = evaluate_model(name, model, X_train_tree, y_train, X_test_tree, y_test)
        results.append(r)
        print(f"  Test RMSE={r['Test RMSE']:.4f} | Test R2={r['Test R2']:.4f}")

    results_df = pd.DataFrame(results).sort_values("Test RMSE")
    print("\nBảng so sánh mô hình:")
    print(results_df.to_string(index=False))
    results_df.to_csv(output_dir / "model_results.csv", index=False)

    # 6. Lưu biểu đồ & kết quả
    lgbm_model, X_tr_lgbm, X_te_lgbm = trained_models["LightGBM Regression"]
    save_comparison_chart(results_df, output_dir)
    save_shap_summary_plot(lgbm_model, X_tr_lgbm, output_dir, model_name="LightGBM_Regression")
    save_feature_importance(lgbm_model, list(X_tr_lgbm.columns), output_dir, model_name="LightGBM_Regression")
    save_sample_predictions(lgbm_model, X_te_lgbm, y_test, output_dir)
    # Learning curve & validation curve khi nào cần hẵng thêm để chạy nhanh hơn
    #save_learning_curve_charts(X_train_tree, y_train, X_test_tree, y_test, output_dir)
    #save_validation_curves(X_train_tree, y_train, X_test_tree, y_test, output_dir)

    print(f"\nĐã lưu kết quả vào thư mục {output_dir}/")
    return results_df, trained_models, X_train_lin, X_train_tree, y_train, X_test_lin, X_test_tree, y_test

# ----------------------------------------------------------------------------
# 10. Test từng giai đoạn
# ----------------------------------------------------------------------------

def test_load_data():
    df = load_data(Path("data/athlete_recovery.csv"))
    assert not df.empty,              "Dữ liệu rỗng"
    assert ID_COLUMN in df.columns,   f"Thiếu cột {ID_COLUMN}"
    assert TARGET in df.columns,      f"Thiếu cột {TARGET}"
    print("test_load_data passed")


def test_clean_data():
    df = load_data(Path("data/athlete_recovery.csv"))
    df_train, df_test = time_based_split(df)
    df_train_imp, df_test_imp, _ = run_knn_imputation(df_train, df_test)
    assert df_train_imp["Sleep_Duration_Hours"].isna().sum() == 0, "Còn NaN sau impute (train)"
    assert df_test_imp["Sleep_Duration_Hours"].isna().sum() == 0,  "Còn NaN sau impute (test)"
    # FIX: kiểm tra Sleep nằm trong khoảng hợp lý (giờ thực tế, không phải scaled)
    assert df_train_imp["Sleep_Duration_Hours"].between(0, 24).all(), \
        "Sleep_Duration_Hours ngoài khoảng hợp lý sau impute (train)"
    assert df_test_imp["Sleep_Duration_Hours"].between(0, 24).all(), \
        "Sleep_Duration_Hours ngoài khoảng hợp lý sau impute (test)"
    df_train_imp.to_csv("data/athlete_recovery_clean_train.csv", index=False)
    df_test_imp.to_csv("data/athlete_recovery_clean_test.csv",  index=False)
    print("test_clean_data passed")
