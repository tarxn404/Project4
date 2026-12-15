from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 1. Load data
data = load_breast_cancer()
X = data.data          # features (30 measurements per patient)
y = data.target        # 0 = malignant, 1 = benign
print("Total records :", X.shape[0])
print("Total features:", X.shape[1])

# 2. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
print("Training records:", len(X_train))
print("Testing records :", len(X_test))

# 3. Models
models = {
    'KNN': make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    'Decision Tree': DecisionTreeClassifier(max_depth=3, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
}

# 4. Train and compare
print("\nModel Accuracy")
for name, clf in models.items():
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)
    print(name, round(accuracy_score(y_test, pred), 4))

# 5. Experiment: change one parameter
print("\nExperiment: Decision Tree max_depth")
for d in [1, 3, 5, 10]:
    t = DecisionTreeClassifier(max_depth=d, random_state=42).fit(X_train, y_train)
    print("max_depth =", d, "->", round(t.score(X_test, y_test), 4))

print("\nExperiment: KNN n_neighbors")
for k in [1, 5, 15]:
    m = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k)).fit(X_train, y_train)
    print("n_neighbors =", k, "->", round(m.score(X_test, y_test), 4))