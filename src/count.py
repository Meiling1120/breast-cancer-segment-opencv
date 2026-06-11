import cv2
import numpy as np
import csv
#min_aarea和max_area针对筛选的细胞核面积，min_circularity为细胞核形态，降低可以放宽标准考虑更小的核
def count_nuclei(markers, min_area=10, max_area=5000, min_circularity=0.05):
    stats = []
    count = 0
    for label in np.unique(markers):
        if label <= 1:
            continue
        mask = np.uint8(markers == label)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        cnt = contours[0]
        area = cv2.contourArea(cnt)
        if not (min_area < area < max_area):
            continue
        peri = cv2.arcLength(cnt, True)
        circ = 4 * np.pi * area / (peri**2) if peri > 0 else 0
        if circ < min_circularity:
            continue
        M = cv2.moments(cnt)
        cx, cy = (int(M["m10"]/M["m00"]), int(M["m01"]/M["m00"])) if M["m00"]>0 else (0,0)
        count += 1
        stats.append({
            'id': count, 'area': round(area,2), 'perimeter': round(peri,2),
            'circularity': round(circ,3), 'center': (cx, cy)
        })
    return count, stats

def save_csv(stats, path):
    if not stats:
        return
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['id','area','perimeter','circularity','center'])
        w.writeheader()
        for s in stats:
            s['center'] = str(s['center'])
            w.writerow(s)
