"""Manual TonguExpert categories shared by training and inference."""

LABELS = {
    "labels_zhi": ("舌质颜色", {"light": "淡红", "regular": "红", "dark": "暗红"}),
    "labels_tai": ("舌苔颜色", {"white": "白", "light_yellow": "淡黄", "yellow": "深黄"}),
    "labels_fissure": ("裂纹程度", {"light": "轻度", "severe": "重度"}),
    "labels_tooth_mk": ("齿痕程度", {"light": "轻度", "severe": "重度"}),
}
FIELD_VALUES = {field: tuple(values.values()) for field, values in LABELS.values()}


def from_manual_labels(row: dict[str, str]) -> dict[str, str]:
    features = {}
    for column, (field, values) in LABELS.items():
        value = row[column].strip().lower()
        if value in ("", "na"):
            continue
        if value not in values:
            raise ValueError(f"Unknown label {value!r} in {column} for {row['SID']}")
        features[field] = values[value]
    return features


def question(field: str) -> str:
    choices = "、".join(FIELD_VALUES[field])
    return f"请观察这张舌象图像的{field}，从以下标注类别中选择一项：{choices}。只输出类别名称。"
