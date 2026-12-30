"""UCI Bike Sharing verisiyle saatlik bisiklet talebi tahmini."""

from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
DATA_URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
TARGET = "cnt"

CATEGORICAL_FEATURES = [
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
]
NUMERIC_FEATURES = ["temp", "atemp", "hum", "windspeed"]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def create_model() -> Pipeline:
    """Ön işleme ve Rassal Orman adımlarını tek bir sızıntısız Pipeline'da birleştir."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=300,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def load_data() -> pd.DataFrame:
    """Önce yerel CSV'yi, yoksa UCI arşivindeki saatlik veriyi kullan."""
    local_csv = DATA_DIR / "hour.csv"
    if local_csv.exists():
        return pd.read_csv(local_csv)

    print("Veri dosyası bulunamadı; UCI'den indiriliyor...")
    with urlopen(DATA_URL, timeout=60) as response:
        archive_bytes = response.read()
    with ZipFile(BytesIO(archive_bytes)) as archive:
        with archive.open("hour.csv") as csv_file:
            data = pd.read_csv(csv_file)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    data.to_csv(local_csv, index=False)
    return data


def main() -> None:
    sns.set_theme(style="whitegrid")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    print(f"İlk veri boyutu: {df.shape}")
    print("\nVeri tipleri:\n", df.dtypes)
    print("\nİstatistiksel özet:\n", df.describe().round(2).T)
    print("\nEksik değer sayıları:\n", df.isna().sum())

    df = df.drop_duplicates().copy()
    df["dteday"] = pd.to_datetime(df["dteday"])
    df = df.dropna(subset=[TARGET])
    df = df.sort_values(["dteday", "hr"]).reset_index(drop=True)
    print(f"\nTemizleme sonrası veri boyutu: {df.shape}")

    # cnt, casual ve registered toplamıdır; bu iki alan hedef sızıntısı yaratır.
    # instant ve dteday da modele özellik olarak verilmez.
    X = df[FEATURES]
    y = df[TARGET]

    # Zamana göre ayırma: geçmiş kayıtlarla eğit, en yeni %20 ile değerlendir.
    split_index = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]
    print(
        f"\nEğitim: {len(X_train)} satır | Test: {len(X_test)} satır "
        f"| Test dönemi başlangıcı: {df.loc[split_index, 'dteday'].date()}"
    )

    model = create_model()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "R²": r2_score(y_test, predictions),
        "MAE (bisiklet)": mean_absolute_error(y_test, predictions),
        "RMSE (bisiklet)": mean_squared_error(y_test, predictions) ** 0.5,
    }
    print("\nTest sonuçları:")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.3f}")
    print(
        f"\nYorum: Model test dönemindeki saatlik kiralama sayısını "
        f"ortalama {metrics['MAE (bisiklet)']:.1f} bisiklet MAE ile tahmin ediyor. "
        f"R²={metrics['R²']:.3f}; değer 1'e yaklaştıkça açıklanan varyans artar."
    )
    pd.Series(metrics, name="deger").to_csv(OUTPUT_DIR / "metrikler.csv")

    # Hedef değişkenin dağılımı
    plt.figure(figsize=(8, 5))
    sns.histplot(df[TARGET], bins=40, kde=True)
    plt.title("Saatlik bisiklet kiralama sayısının dağılımı")
    plt.xlabel("Kiralama sayısı (cnt)")
    plt.ylabel("Saat sayısı")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "hedef_dagilimi.png", dpi=150)
    plt.close()

    # Sayısal değişkenlerin ilişkileri
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        df[NUMERIC_FEATURES + [TARGET]].corr(),
        annot=True,
        cmap="coolwarm",
        center=0,
        fmt=".2f",
    )
    plt.title("Sayısal değişkenler ve hedef arasındaki korelasyon")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "korelasyon_isiharitasi.png", dpi=150)
    plt.close()

    # Gün içindeki ortalama kiralama örüntüsü
    hourly_average = df.groupby("hr", as_index=False)[TARGET].mean()
    plt.figure(figsize=(9, 5))
    sns.lineplot(data=hourly_average, x="hr", y=TARGET, marker="o")
    plt.title("Saatlere göre ortalama bisiklet kiralama")
    plt.xlabel("Saat")
    plt.ylabel("Ortalama kiralama sayısı")
    plt.xticks(range(0, 24, 2))
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "saatlik_ortalama.png", dpi=150)
    plt.close()

    # Gerçek ve tahmin edilen değerler
    plt.figure(figsize=(7, 6))
    sns.scatterplot(x=y_test, y=predictions, alpha=0.35, s=18)
    limits = [0, max(float(y_test.max()), float(predictions.max()))]
    plt.plot(limits, limits, "r--", label="Kusursuz tahmin")
    plt.xlim(limits)
    plt.ylim(limits)
    plt.title("Test verisi: gerçek ve tahmin edilen değerler")
    plt.xlabel("Gerçek kiralama sayısı")
    plt.ylabel("Tahmin edilen kiralama sayısı")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "gercek_tahmin.png", dpi=150)
    plt.close()

    print(f"\nGrafikler ve metrikler '{OUTPUT_DIR.name}' klasörüne kaydedildi.")


if __name__ == "__main__":
    main()
