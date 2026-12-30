"""Streamlit arayüzü: bisiklet kiralama tahmini ve model değerlendirmesi."""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from rassal_orman_bisiklet_talebi import FEATURES, TARGET, create_model, load_data


st.set_page_config(
    page_title="Bisiklet Talebi Tahmini",
    page_icon="🚲",
    layout="wide",
)

st.title("🚲 Saatlik Bisiklet Kiralama Tahmini")
st.markdown(
    "UCI Bike Sharing verisi ve **Rassal Orman Regresyonu** ile hava ve "
    "takvim bilgilerine göre saatlik kiralama sayısını tahmin edin."
)


@st.cache_data(show_spinner="Veri seti yükleniyor...")
def get_data() -> pd.DataFrame:
    return load_data()


@st.cache_data(show_spinner="Model eğitiliyor ve test ediliyor...")
def evaluate_model(data: pd.DataFrame):
    cleaned = data.drop_duplicates().copy()
    cleaned["dteday"] = pd.to_datetime(cleaned["dteday"])
    cleaned = cleaned.dropna(subset=[TARGET])
    cleaned = cleaned.sort_values(["dteday", "hr"]).reset_index(drop=True)

    split_index = int(len(cleaned) * 0.8)
    train = cleaned.iloc[:split_index]
    test = cleaned.iloc[split_index:]
    model = create_model()
    model.fit(train[FEATURES], train[TARGET])
    predictions = model.predict(test[FEATURES])
    metrics = {
        "R²": r2_score(test[TARGET], predictions),
        "MAE": mean_absolute_error(test[TARGET], predictions),
        "RMSE": mean_squared_error(test[TARGET], predictions) ** 0.5,
    }
    return cleaned, test, predictions, metrics, model


data = get_data()
cleaned, test, predictions, metrics, model = evaluate_model(data)

st.subheader("Model performansı")
metric_columns = st.columns(3)
metric_columns[0].metric("R²", f"{metrics['R²']:.3f}")
metric_columns[1].metric("MAE", f"{metrics['MAE']:.1f} bisiklet")
metric_columns[2].metric("RMSE", f"{metrics['RMSE']:.1f} bisiklet")
st.caption(
    "Metrikler kronolojik ayrımda geçmiş %80 ile eğitilen modelin en yeni %20 "
    "üzerindeki sonuçlarıdır. MAE ortalama mutlak hatayı, RMSE büyük hataları "
    "daha fazla ağırlıklandıran hata ölçüsünü gösterir."
)

st.divider()
left, right = st.columns(2)
with left:
    st.subheader("Gerçek ve tahmin edilen kiralamalar")
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.scatterplot(x=test[TARGET], y=predictions, alpha=0.35, s=18, ax=ax)
    max_value = max(float(test[TARGET].max()), float(predictions.max()))
    ax.plot([0, max_value], [0, max_value], "r--", label="Kusursuz tahmin")
    ax.set(
        xlabel="Gerçek kiralama sayısı",
        ylabel="Tahmin edilen kiralama sayısı",
        title="Test kümesi",
    )
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with right:
    st.subheader("Saatlere göre ortalama kiralama")
    hourly = cleaned.groupby("hr", as_index=True)[TARGET].mean()
    st.line_chart(hourly, x_label="Saat", y_label="Ortalama kiralama")

with st.expander("Veri setini ve dağılımları incele"):
    info_columns = st.columns(3)
    info_columns[0].metric("Satır sayısı", f"{cleaned.shape[0]:,}")
    info_columns[1].metric("Sütun sayısı", f"{cleaned.shape[1]}")
    info_columns[2].metric(
        "Eksik hedef değeri", f"{int(cleaned[TARGET].isna().sum())}"
    )

    st.markdown("**İstatistiksel özet**")
    st.dataframe(
        cleaned.select_dtypes(include="number").describe().T.round(2),
        width="stretch",
    )

    chart_columns = st.columns(2)
    with chart_columns[0]:
        st.markdown("**Saatlik kiralama dağılımı**")
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.histplot(cleaned[TARGET], bins=40, kde=True, ax=ax)
        ax.set(xlabel="Kiralama sayısı", ylabel="Saat sayısı")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with chart_columns[1]:
        st.markdown("**Sayısal değişkenlerin korelasyonu**")
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.heatmap(
            cleaned[["temp", "atemp", "hum", "windspeed", TARGET]].corr(),
            annot=True,
            cmap="coolwarm",
            center=0,
            fmt=".2f",
            ax=ax,
        )
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

st.divider()
st.subheader("Kendi tahminini oluştur")
st.write(
    "Aşağıdaki koşulları seçin. Sıcaklık, hissedilen sıcaklık, nem ve rüzgar "
    "değerleri veri setindeki gibi 0–1 aralığında normalize edilmiştir."
)

season_labels = {
    "İlkbahar": 1,
    "Yaz": 2,
    "Sonbahar": 3,
    "Kış": 4,
}
weather_labels = {
    "Açık / az bulutlu": 1,
    "Sisli / bulutlu": 2,
    "Hafif yağmurlu / karlı": 3,
    "Şiddetli hava": 4,
}
weekday_labels = {
    "Pazar": 0,
    "Pazartesi": 1,
    "Salı": 2,
    "Çarşamba": 3,
    "Perşembe": 4,
    "Cuma": 5,
    "Cumartesi": 6,
}

with st.form("prediction_form"):
    calendar_columns = st.columns(4)
    year_label = calendar_columns[0].selectbox("Yıl", ["2011", "2012"], index=1)
    month = calendar_columns[1].selectbox("Ay", list(range(1, 13)), index=5)
    hour = calendar_columns[2].slider("Saat", min_value=0, max_value=23, value=8)
    season_label = calendar_columns[3].selectbox(
        "Mevsim", list(season_labels), index=1
    )

    day_columns = st.columns(4)
    weekday_label = day_columns[0].selectbox(
        "Haftanın günü", list(weekday_labels), index=1
    )
    holiday_label = day_columns[1].selectbox(
        "Resmî tatil mi?", ["Hayır", "Evet"], index=0
    )
    workingday_label = day_columns[2].selectbox(
        "İş günü mü?", ["Evet", "Hayır"], index=0
    )
    weather_label = day_columns[3].selectbox(
        "Hava durumu", list(weather_labels), index=0
    )

    weather_columns = st.columns(4)
    temp = weather_columns[0].slider("Sıcaklık", 0.0, 1.0, 0.5, 0.01)
    atemp = weather_columns[1].slider(
        "Hissedilen sıcaklık", 0.0, 1.0, 0.48, 0.01
    )
    humidity = weather_columns[2].slider("Nem", 0.0, 1.0, 0.63, 0.01)
    windspeed = weather_columns[3].slider("Rüzgar hızı", 0.0, 1.0, 0.19, 0.01)

    submitted = st.form_submit_button("Tahmin et", type="primary")

if submitted:
    input_row = pd.DataFrame(
        [
            {
                "season": season_labels[season_label],
                "yr": int(year_label) - 2011,
                "mnth": month,
                "hr": hour,
                "holiday": int(holiday_label == "Evet"),
                "weekday": weekday_labels[weekday_label],
                "workingday": int(workingday_label == "Evet"),
                "weathersit": weather_labels[weather_label],
                "temp": temp,
                "atemp": atemp,
                "hum": humidity,
                "windspeed": windspeed,
            }
        ],
        columns=FEATURES,
    )
    estimate = max(0, round(float(model.predict(input_row)[0])))
    st.success(f"Tahmini saatlik kiralama: **{estimate:,} bisiklet**")
    st.caption(
        "Bu değer modelin tahminidir; gerçek talep hava ve kullanım "
        "alışkanlıklarına göre değişebilir."
    )
