
from pathlib import Path, PurePosixPath


ROOT = Path("benchmarks/data/lane_dataset")

SPLITS = {
    "train": "list/train_gt.txt",
    "val": "list/val_gt.txt",
    "night": "list/test_split/test8_night.txt",
}


def load_split(root, list_file):
    list_path = root / list_file

    if not list_path.is_file():
        raise FileNotFoundError(
            f"Split list not found: {list_path}"
        )

    image_paths = []
    video_paths = set()

    for line in list_path.read_text(
        encoding="utf-8"
    ).splitlines():
        if not line.strip():
            continue

        relative_path = line.split()[0]
        relative_path = relative_path.replace("\\", "/").lstrip("/")

        image_path = PurePosixPath(relative_path)

        if len(image_path.parts) < 3:
            raise ValueError(
                f"Invalid CULane image path: {relative_path}"
            )

        image_paths.append(image_path.as_posix())
        video_paths.add(image_path.parent.as_posix())

    if len(image_paths) != len(set(image_paths)):
        raise ValueError(
            f"Duplicate image paths found in {list_file}"
        )

    return set(image_paths), video_paths


def main():
    splits = {}

    for name, list_file in SPLITS.items():
        images, videos = load_split(ROOT, list_file)

        splits[name] = {
            "images": images,
            "videos": videos,
        }

        print(
            f"{name}: "
            f"{len(images)} images, "
            f"{len(videos)} videos"
        )

    print("\nChecking split overlap...")

    pairs = [
        ("train", "val"),
        ("train", "night"),
        ("val", "night"),
    ]

    leakage_found = False

    for first, second in pairs:
        shared_images = (
            splits[first]["images"]
            & splits[second]["images"]
        )

        shared_videos = (
            splits[first]["videos"]
            & splits[second]["videos"]
        )

        print(
            f"{first} vs {second}: "
            f"{len(shared_images)} shared images, "
            f"{len(shared_videos)} shared videos"
        )

        if shared_images or shared_videos:
            leakage_found = True

    if leakage_found:
        raise SystemExit(
            "\nFAILED: Split overlap detected!"
        )

    print("\nPASSED: No image or video overlap detected.")


if __name__ == "__main__":
    main()
