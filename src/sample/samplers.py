from imblearn.over_sampling import (
    RandomOverSampler,
    SMOTE,
    BorderlineSMOTE,
    ADASYN,
    SMOTENC,
)


def get_sampler(
        name: str,
        *,
        categorical_indices=None,
        random_state: int = 33,
        sampling_strategy="auto",
):

    name = name.lower().strip()

    if name == "none":
        return None

    if name == "random":
        return RandomOverSampler(
            random_state=random_state,
            sampling_strategy=sampling_strategy,
        )

    if name == "smote":
        return SMOTE(
            random_state=random_state,
            sampling_strategy=sampling_strategy,
        )

    if name == "borderline":
        return BorderlineSMOTE(
            random_state=random_state,
            sampling_strategy=sampling_strategy,
        )

    if name == "adasyn":
        return ADASYN(
            random_state=random_state,
            sampling_strategy=sampling_strategy,
        )

    if name == "smotenc":
        if categorical_indices is None:
            raise ValueError(
                "SMOTENC requires categorical_indices; pass the list of "
                "categorical feature indices from make_sampling_preprocessor()."
            )
        return SMOTENC(
            categorical_features=categorical_indices,
            random_state=random_state,
            sampling_strategy=sampling_strategy,
        )

    raise ValueError(
        f"Unknown sampler: '{name}'. "
        f"Valid options: none, random, smote, borderline, adasyn, smotenc."
    )