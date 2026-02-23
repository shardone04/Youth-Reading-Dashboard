import os
import re
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation

# 📌 CSV 파일 로드
file_path = "/Users/shardone/Desktop/SW/BOAZ/1차 미니 프로젝트/data2/인기대출도서_청소년(14~19세)_전체_전처리.csv"

# CSV 파일 읽기 (UTF-8 또는 CP949 인코딩 시도)
try:
    df = pd.read_csv(file_path, encoding="utf-8")
except UnicodeDecodeError:
    df = pd.read_csv(file_path, encoding="cp949")

# 📌 '서명' 열만 수집
df = df[['서명']].dropna()

# 📌 불용어 리스트
stopwords = [
    "것", "거", "그거", "이거", "저거", "아무", "누구", "무엇", "어디", "언제", "어떻게", "왜", "어느", "나", "너", "우리", "저", "여러분", "당신",
    "그녀", "그", "이것", "저것", "그것", "모든", "각", "여러", "각종", "각자", "각각", "아무개", "아무것", "아무도", "아무렇게", "대충", "대략",
    "대개", "등등", "등", "등지", "뭐", "무슨", "어떤", "어쩌구", "어째서", "어찌하여", "여기", "저기", "거기", "이곳", "저곳", "그곳", "아무데나",
    "어디든", "언제든", "무엇이든", "누구든", "어딘가", "언젠가", "무엇인가", "누군가", "이런", "저런", "그런", "어떠한", "이러한", "그러한", "저러한",
]

# 📌 텍스트 전처리 함수
def clean_text(text):
    text = re.sub(r'[^가-힣\s]', '', text)  # 한글 및 공백만 남기기
    words = text.split()  # 띄어쓰기 기준으로 분리
    words = [word for word in words if word not in stopwords and len(word) > 1]  # 불용어 제거 및 단어 길이 필터링
    return " ".join(words)

# 📌 전처리 적용
df["clean_title"] = df["서명"].apply(clean_text)

# 📌 TF-IDF 벡터화 적용
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["clean_title"])

# 📌 LDA 모델 적용 (토픽 개수 설정)
num_topics = 5
lda = LatentDirichletAllocation(n_components=num_topics, random_state=42)
lda.fit(X)

# 📌 각 책의 주요 토픽 할당
topic_results = lda.transform(X)
df["topic"] = topic_results.argmax(axis=1)

# 📌 토픽별 주요 키워드 출력 함수
def print_topics(model, feature_names, num_words=10):
    print("\n📢 LDA 토픽 모델링 결과:")
    for topic_idx, topic in enumerate(model.components_):
        keywords = [feature_names[i] for i in topic.argsort()[:-num_words - 1:-1]]
        print(f"\n🟢 토픽 {topic_idx + 1}:")
        print("   " + ", ".join(keywords))

# 📌 토픽별 주요 키워드 출력
print_topics(lda, vectorizer.get_feature_names_out())

# 📌 토픽별 책 개수 출력
print("\n📊 각 토픽별 책 개수:")
topic_counts = df["topic"].value_counts().sort_index()
for topic_idx, count in topic_counts.items():
    print(f"🟡 토픽 {topic_idx + 1}: {count}개 책")

# 📌 토픽별 책 개수 시각화
plt.figure(figsize=(10, 5))
sns.barplot(x=topic_counts.index, y=topic_counts.values)
plt.xlabel("토픽 번호")
plt.ylabel("책 개수")
plt.title("토픽별 책 개수")
plt.xticks(range(num_topics))
plt.grid(axis='y')

# 저장할 디렉토리 생성
output_dir = "/Users/shardone/Desktop/SW/BOAZ/1차 미니 프로젝트/data2"
os.makedirs(output_dir, exist_ok=True)

# 📌 그래프 저장
plot_path = os.path.join(output_dir, "topic_distribution.png")
plt.savefig(plot_path)
plt.close()

# 📌 결과를 CSV 파일로 저장
output_csv_path = os.path.join(output_dir, "lda_analysis_results.csv")
df.to_csv(output_csv_path, index=False, encoding="utf-8-sig")

# ✅ 최종 결과 파일 경로 출력
print(f"\n📁 CSV 저장 완료: {output_csv_path}")
print(f"📁 그래프 저장 완료: {plot_path}")