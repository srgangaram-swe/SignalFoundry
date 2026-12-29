const names: Readonly<Record<string, string>> = {
  xgboost: "XGBoost",
  catboost: "CatBoost",
  gradient_boosting: "Histogram boosting",
  extra_trees: "Extra Trees",
  ridge: "ridge",
  random_forest: "Random forest",
};
export const titleFor = (key: string) => names[key] ?? key.replaceAll("_", " ");

export function comparisonSettings(key: string) {
  if (key === "random_forest" || key === "extra_trees")
    return [{ name: "n_estimators", value: 24 }];
  if (!["xgboost", "catboost", "gradient_boosting"].includes(key)) return [];
  return [
    {
      name: key === "gradient_boosting" ? "max_iter" : "n_estimators",
      value: 48,
    },
    { name: "max_depth", value: 4 },
    { name: "learning_rate", value: 0.05 },
  ];
}
