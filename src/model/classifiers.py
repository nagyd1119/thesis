from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier


def make_adaboost(random_state: int = 33) -> AdaBoostClassifier:

    base = DecisionTreeClassifier(
        max_depth=1,
        random_state=random_state,
    )
    return AdaBoostClassifier(
        estimator=base,
        n_estimators=100,
        learning_rate=1.0,
        random_state=random_state,
    )