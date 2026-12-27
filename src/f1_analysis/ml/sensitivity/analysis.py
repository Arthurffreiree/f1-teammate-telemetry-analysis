"""Sensibilidades pedidas pela banca, a partir dos produtos persistidos das Etapas 6, 7A e 7B.

- categories: teste de dependência da categoria (F1) com outros valores de k e outros métodos
  de agrupamento, sobre os mesmos registros da análise principal.
- segments: referência calculada dentro de cada segmento (Q1, Q2, Q3) e comparação restrita aos
  segmentos em que os dois companheiros têm passagens, para controlar a evolução da pista.
- classifiers: Random Forest e SVM no lugar da regressão logística, cada um com o próprio nulo.
- intervals: intervalo t com G − 1 graus de liberdade (G = etapas) no lugar do percentil.

Usa as funções da Etapa 7B sem alterá-las. Nada é gravado em data/processed.
"""

from dataclasses import replace

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import adjusted_rand_score, roc_auc_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from f1_analysis.ml.teammate_comparison.analysis import (
    category_heterogeneity,
    classify_pair,
    holm,
    paired_difference,
    rng_for,
)
from f1_analysis.ml.teammate_comparison.dataset import (
    KEY,
    observations,
    paired_frame,
    teammate_pairs,
    valid_passages,
)
from f1_analysis.ml.teammate_comparison.parameters import MODEL_FEATURES

RELATIVE = [f"{f}Relative" for f in MODEL_FEATURES]


def add_holm(frame, column="PValue"):
    """Holm na família formada por todas as linhas da tabela."""
    frame = frame.copy()
    frame[f"{column}Holm"] = holm(frame[column].to_numpy())
    return frame


# --- categorias ---------------------------------------------------------------------------


def _ordered(labels, x):
    """Renumera os grupos na ordem crescente da média de velocidade."""
    order = sorted(np.unique(labels), key=lambda g: x[labels == g].mean())
    return np.array([order.index(g) for g in labels])


def partitions(x, seed=42):
    """Rótulos ordenados por velocidade para cada solução comparada."""
    column = x.reshape(-1, 1)
    result = {}
    for k in (2, 3, 4, 5):
        model = KMeans(n_clusters=k, random_state=seed, n_init=20).fit(column)
        result[f"K-Means, k = {k}"] = _ordered(model.labels_, x)
    ward = AgglomerativeClustering(n_clusters=5, linkage="ward").fit(column)
    result["Hierárquico (Ward), k = 5"] = _ordered(ward.labels_, x)
    mixture = GaussianMixture(n_components=5, random_state=seed, n_init=20).fit(column)
    result["Mistura gaussiana, k = 5"] = _ordered(mixture.predict(column), x)
    quantiles = np.quantile(x, [0.2, 0.4, 0.6, 0.8])
    result["Quantis, k = 5"] = np.searchsorted(quantiles, x, side="right")
    return result


def dbscan_summary(x, eps_values=(3.0, 5.0, 8.0, 10.0), min_samples=5):
    rows = []
    for eps in eps_values:
        labels = DBSCAN(eps=eps, min_samples=min_samples).fit(x.reshape(-1, 1)).labels_
        sizes = np.bincount(labels[labels >= 0]) if (labels >= 0).any() else np.array([0])
        rows.append(
            {
                "EpsKmh": eps,
                "MinSamples": min_samples,
                "Clusters": int(len(set(labels) - {-1})),
                "LargestShare": float(sizes.max() / len(x)),
                "Noise": int((labels == -1).sum()),
            }
        )
    return pd.DataFrame(rows)


def category_sensitivity(categories, observed, params):
    """F1 refeito com cada partição, sobre os registros da análise principal."""
    table = categories.loc[categories.ClassificationStatus.eq("classified")]
    x = table.RepresentativeAnchorSpeedKmh.to_numpy(dtype=float)
    solutions = partitions(x)
    base = solutions["K-Means, k = 5"]
    summary, tests, medians = [], [], []
    for name, labels in solutions.items():
        groups = np.unique(labels)
        edges = [
            (x[labels == g].max() + x[labels == h].min()) / 2
            for g, h in zip(groups[:-1], groups[1:], strict=True)
        ]
        lookup = pd.Series(labels, index=pd.MultiIndex.from_frame(table[KEY]))
        rows = []
        for pair_id, frame in observed.groupby("PairId"):
            paired = paired_frame(frame)
            category = lookup.reindex(pd.MultiIndex.from_frame(paired[KEY])).to_numpy()
            counts = pd.Series(category).value_counts()
            eligible = [g for g in groups if counts.get(g, 0) >= params.min_category_records]
            for feature in MODEL_FEATURES:
                values = (paired[f"{feature}_A"] - paired[f"{feature}_B"]).to_numpy(dtype=float)
                medians += [
                    {
                        "Solution": name,
                        "PairId": pair_id,
                        "Feature": feature,
                        "Group": int(g),
                        "Records": int(counts[g]),
                        "MedianDifference": float(np.median(values[category == g])),
                    }
                    for g in eligible
                ]
                if len(eligible) < 2:
                    continue
                rng = rng_for(params, "all", pair_id, "heterogeneity", feature)
                result = category_heterogeneity(
                    values, paired.Round.to_numpy(), category, eligible, params, rng
                )
                rows.append(
                    {
                        "Solution": name,
                        "PairId": pair_id,
                        "Feature": feature,
                        "Groups": len(eligible),
                        **result,
                    }
                )
        rows = add_holm(pd.DataFrame(rows))
        tests.append(rows)
        summary.append(
            {
                "Solution": name,
                "Silhouette": float(silhouette_score(x.reshape(-1, 1), labels)),
                "AriToMain": float(adjusted_rand_score(base, labels)),
                "Sizes": ", ".join(str(int((labels == g).sum())) for g in groups),
                "EdgesKmh": ", ".join(f"{e:.0f}" for e in edges),
                "Tests": len(rows),
                "Nominal": int((rows.PValue < 0.05).sum()),
                "HolmBelow": int((rows.PValueHolm < 0.05).sum()),
                "Survivors": "; ".join(
                    f"{r.PairId}|{r.Feature}" for r in rows[rows.PValueHolm < 0.05].itertuples()
                ),
            }
        )
    return pd.DataFrame(summary), pd.concat(tests), pd.DataFrame(medians), dbscan_summary(x)


# --- segmentos ----------------------------------------------------------------------------


def segment_rows(valid, rounds, a, b, params, matched):
    """Uma linha por piloto e registro, com desvios medidos dentro de cada segmento.

    Cada passagem é comparada à mediana dos outros pilotos (pelo menos min_reference_drivers) no
    mesmo registro e segmento. Com matched, só contam segmentos em que A e B têm passagens.
    """
    unit = [*KEY, "QualifyingSegment"]
    frame = valid.loc[valid.Round.isin(rounds)]
    pair = frame.loc[frame.Driver.isin([a, b])]
    others = frame.loc[~frame.Driver.isin([a, b])]
    features = list(MODEL_FEATURES)
    by_driver = others.groupby([*unit, "Driver"])[features].median()
    reference = by_driver.groupby(level=unit).median()
    size = by_driver.groupby(level=unit).size()
    reference = reference[size >= params.min_reference_drivers].add_suffix("Reference")
    pair = pair.merge(reference.reset_index(), on=unit, how="inner")
    if matched:
        pair = pair[pair.groupby(unit).Driver.transform("nunique").eq(2)]
    for feature in features:
        pair[feature] = pair[feature] - pair[f"{feature}Reference"]
    if matched:
        # Peso igual por segmento, para que os dois pilotos tenham a mesma composição.
        cells = pair.groupby([*KEY, "SpeedCategory", "Driver", "QualifyingSegment"])[features]
        sizes = pair.groupby([*KEY, "Driver"]).size().rename("Passages")
        rows = cells.median().groupby(level=[0, 1, 2, 3]).mean().reset_index()
    else:
        grouped = pair.groupby([*KEY, "SpeedCategory", "Driver"])[features]
        sizes = pair.groupby([*KEY, "Driver"]).size().rename("Passages")
        rows = grouped.median().reset_index()
    rows = rows.merge(sizes.reset_index(), on=[*KEY, "Driver"])
    rows = rows[rows.Passages >= params.min_passages]
    rows = rows[rows.groupby(KEY).Driver.transform("nunique").eq(2)]
    for feature in features:
        rows[f"{feature}Relative"] = rows[feature]
    rows["AssociatedMinSpeedKmh"] = np.nan
    rows["Role"] = rows.Driver.map({a: "A", b: "B"})
    return rows.sort_values(["Round", "ComplexId", "Role"]).reset_index(drop=True)


def segment_sensitivity(passages, pairs, params, n_jobs):
    valid = valid_passages(passages, params, "all")
    all_pairs = teammate_pairs(passages)
    classifier, differences, composition = [], [], []
    for matched, label in ((False, "reference_by_segment"), (True, "matched_segments")):
        rows_classifier = []
        for pair_id, a, b in pairs:
            rounds = sorted(all_pairs.loc[all_pairs.PairId.eq(pair_id), "Round"].unique())
            rows = segment_rows(valid, rounds, a, b, params, matched)
            paired = paired_frame(rows)
            for feature in MODEL_FEATURES:
                values = (paired[f"{feature}_A"] - paired[f"{feature}_B"]).to_numpy(dtype=float)
                rng = rng_for(params, label, pair_id, feature)
                result = paired_difference(values, paired.Round.to_numpy(), params, rng, 1)
                differences.append(
                    {"Variant": label, "PairId": pair_id, "Feature": feature, **result}
                )
            rng = rng_for(params, label, pair_id, "classifier")
            y = rows.Role.eq("A").astype(int).to_numpy()
            result = classify_pair(
                rows[RELATIVE].to_numpy(float), y, rows.Round.to_numpy(), params, rng, n_jobs
            )
            rows_classifier.append(
                {
                    "Variant": label,
                    "PairId": pair_id,
                    "Records": len(paired),
                    "Rounds": int(paired.Round.nunique()),
                    **result,
                }
            )
            if not matched:
                used = valid[valid.Round.isin(rounds)]
                for driver in (a, b):
                    share = used[used.Driver.eq(driver)].QualifyingSegment.value_counts()
                    composition.append(
                        {"PairId": pair_id, "Driver": driver, "Passages": int(share.sum())}
                        | {q: int(share.get(q, 0)) for q in ("Q1", "Q2", "Q3")}
                    )
        classifier.append(add_holm(pd.DataFrame(rows_classifier)))
    return pd.concat(classifier), pd.DataFrame(differences), pd.DataFrame(composition)


# --- classificadores ----------------------------------------------------------------------


def make_model(name):
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=100, min_samples_leaf=10, random_state=42, n_jobs=1
        )
    return make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf", gamma="scale"))


def fold_scores(name, x, y, groups):
    scores = np.empty(len(y))
    for r in np.unique(groups):
        test = groups == r
        model = make_model(name).fit(x[~test], y[~test])
        if name == "random_forest":
            scores[test] = model.predict_proba(x[test])[:, 1]
        else:
            scores[test] = model.decision_function(x[test])
    return scores


def _auc(name, x, y, groups):
    return float(roc_auc_score(y, fold_scores(name, x, y, groups)))


def classifier_sensitivity(observed, params, n_jobs, name):
    rows = []
    for pair_id, frame in observed.groupby("PairId"):
        x = frame[RELATIVE].to_numpy(float)
        y = frame.Role.eq("A").astype(int).to_numpy()
        groups = frame.Round.to_numpy()
        auc = _auc(name, x, y, groups)
        rounds = np.unique(groups)
        position = np.searchsorted(rounds, groups)
        # Mesmo gerador da 7B: as trocas por etapa são as mesmas da regressão logística.
        rng = rng_for(params, "all", pair_id, "classifier")
        flips = rng.integers(0, 2, size=(params.permutations, len(rounds))).astype(bool)
        null = np.array(
            Parallel(n_jobs=n_jobs)(
                delayed(_auc)(name, x, np.where(flip[position], 1 - y, y), groups) for flip in flips
            )
        )
        rows.append(
            {
                "Model": name,
                "PairId": pair_id,
                "Auc": auc,
                "NullAucP95": float(np.quantile(null, 0.95)),
                "PValue": float((1 + np.sum(null >= auc)) / (1 + len(null))),
            }
        )
    return add_holm(pd.DataFrame(rows))


# --- intervalos ---------------------------------------------------------------------------


def interval_sensitivity(observed, params, samples=10_000):
    """Mediana ± t(G − 1) × erro-padrão do bootstrap por etapa × √(G / (G − 1))."""
    wide = replace(params, bootstrap_samples=samples)
    rows = []
    for pair_id, frame in observed.groupby("PairId"):
        paired = paired_frame(frame)
        rounds = paired.Round.to_numpy()
        unique = np.unique(rounds)
        g = len(unique)
        for feature in MODEL_FEATURES:
            values = (paired[f"{feature}_A"] - paired[f"{feature}_B"]).to_numpy(dtype=float)
            by_round = [values[rounds == r] for r in unique]
            rng = rng_for(wide, "t_interval", pair_id, feature)
            draws = np.array(
                [
                    np.median(np.concatenate([by_round[j] for j in rng.integers(0, g, g)]))
                    for _ in range(samples)
                ]
            )
            half = stats.t.ppf(0.975, g - 1) * draws.std(ddof=1) * np.sqrt(g / (g - 1))
            median = float(np.median(values))
            rows.append(
                {
                    "PairId": pair_id,
                    "Feature": feature,
                    "Records": len(values),
                    "Rounds": g,
                    "MedianDifference": median,
                    "TLow": median - half,
                    "THigh": median + half,
                }
            )
    return pd.DataFrame(rows)


def load_passages(processed, season):
    """Passagens da Etapa 6 dos circuitos com medidas e a tabela de categorias da 7A."""
    categories = pd.read_parquet(
        processed / f"corner_categories/season={season}/Q/corner_categories.parquet"
    )
    files = sorted((processed / f"driving_features/season={season}").rglob("*.parquet"))
    passages = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    classified = categories.loc[categories.ClassificationStatus.eq("classified")]
    merged = passages.merge(
        classified[[*KEY, "SpeedCategory"]], on=KEY, how="left", validate="many_to_one"
    )
    return merged, categories


__all__ = [
    "category_sensitivity",
    "classifier_sensitivity",
    "interval_sensitivity",
    "load_passages",
    "observations",
    "segment_sensitivity",
]
