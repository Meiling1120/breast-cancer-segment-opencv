import os
import cv2
import glob
import time

from preprocess import preprocess
from segment import watershed_segment
from count import count_nuclei, save_csv
from visualize import save_report


RAW_DIR = 'C:/Users/acer/PycharmProjects/Breast-cancer-seg/dataset/train'
OUTPUT_DIR = 'C:/Users/acer/PycharmProjects/Breast-cancer-seg/output'
os.makedirs(OUTPUT_DIR, exist_ok=True)


def main():
    # find all TIFF
    files = sorted(glob.glob(os.path.join(RAW_DIR, '*.tif*')))
    total = len(files)


    print(f"find  {total}  TIFF image\n")

    if not files:
        print("image not found")
        return

    all_stats = []
    total_nuclei = 0
    success = 0
    failed = 0
    start = time.time()

    for i, f in enumerate(files, 1):
        fname = os.path.splitext(os.path.basename(f))[0]

        # progress
        if i % 100 == 0 or i == total:
            elapsed = time.time() - start
            print(f"[{i}/{total}] success {success} fail {failed},{elapsed:.1f}s")

        try:
            # preprocess.py
            img, enhanced = preprocess(f)

            # segment.py：Watershed
            markers, result, binary, dist = watershed_segment(img, enhanced)

            # count.py
            count, stats = count_nuclei(markers)

            # save outcome
            base = os.path.join(OUTPUT_DIR, fname)
            save_report(img, binary, dist, markers, result, stats, base + "_report.png")
            cv2.imwrite(base + "_seg.png", result)
            save_csv(stats, base + "_stats.csv")

            total_nuclei += count
            all_stats.extend(stats)
            success += 1

        except Exception as e:
            failed += 1
            print(f" {fname} fail: {e}")

    # summarize
    if all_stats:
        save_csv(all_stats, os.path.join(OUTPUT_DIR, "summary.csv"))

    elapsed = time.time() - start
    print(f"\n{'='*50}")
    print(f"  all files done")
    print(f"  total images: {total}")
    print(f"  success: {success} | fail: {failed}")
    print(f"  total nuclears: {total_nuclei}")
    if success > 0:
        print(f"  average: {total_nuclei/success:.1f} per image")
        print(f"  time: {elapsed:.1f} seconds ({elapsed/success:.2f} s/images)")
    print(f"  output dir: {OUTPUT_DIR}")
    print(f"{'='*50}")


if __name__ == '__main__':
    main()
