"""Metrics computed from counts, with absent classes explicit."""

from src.config import CLASSES


def classification_metrics(confusion):
    matrix = confusion.tolist() if hasattr(confusion, "tolist") else confusion
    total = sum(sum(row) for row in matrix)
    per_class = {}
    for index, label in enumerate(CLASSES):
        tp = matrix[index][index]
        support = sum(matrix[index])
        predicted = sum(row[index] for row in matrix)
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * tp / (support + predicted) if support + predicted else 0.0
        per_class[label] = {"precision": precision, "recall": recall,
                            "f1": f1, "support": support}
    return {
        "images": total, "accuracy": sum(matrix[i][i] for i in range(len(CLASSES))) / total if total else 0,
        "macro_f1": sum(v["f1"] for v in per_class.values()) / len(CLASSES),
        "balanced_accuracy": sum(v["recall"] for v in per_class.values()) / len(CLASSES),
        "per_class": per_class, "confusion_matrix": matrix,
    }


def combine_metrics(results):
    """Pool image counts, rather than averaging source-level F1 scores."""
    if not results:
        raise ValueError("At least one source is required")
    matrix = [[sum(result["confusion_matrix"][i][j] for result in results)
               for j in range(len(CLASSES))] for i in range(len(CLASSES))]
    combined = classification_metrics(matrix)
    if combined["images"] != sum(result["images"] for result in results):
        raise ValueError("Source image counts disagree with confusion matrices")
    if all("loss" in result for result in results):
        combined["loss"] = (sum(result["loss"] * result["images"] for result in results)
                            / combined["images"] if combined["images"] else 0.0)
    return combined
