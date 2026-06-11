import cv2
import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def save_report(img, binary, dist, markers, result, stats, path):
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    axes[0, 0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title('Original');
    axes[0, 0].axis('off')

    axes[0, 1].imshow(binary, cmap='gray')
    axes[0, 1].set_title('Binary');
    axes[0, 1].axis('off')

    dist_vis = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX)
    axes[0, 2].imshow(dist_vis, cmap='hot')
    axes[0, 2].set_title('Distance');
    axes[0, 2].axis('off')

    axes[1, 0].imshow(markers, cmap='nipy_spectral')
    axes[1, 0].set_title('Markers');
    axes[1, 0].axis('off')

    axes[1, 1].imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
    axes[1, 1].set_title(f'Segmented (N={len(stats)})');
    axes[1, 1].axis('off')

    if stats:
        areas = [s['area'] for s in stats]
        axes[1, 2].hist(areas, bins=20, color='steelblue', edgecolor='black')
        axes[1, 2].set_title('Area Distribution')

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"报告已保存: {path}")