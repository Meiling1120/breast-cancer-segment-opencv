**MeilingZhong1120**
**2026/06/11**

今天来分享一下我学习opencv的一个实践项目。所使用的数据是BreastPathQ

数据下载地址：

https://aapm.app.box.com/s/hix7nn5eswa0bkfribvk7wtxkcmebwt3

使用的是AutoDL云计算平台。

环境配置：

```cpp
python 3.9
pip install opencv-python-headless numpy matplotlib scikit-image pandas -q
```

# 1.乳腺癌病理切片怎么看

乳腺癌是全球女性最常见的恶性肿瘤，早期诊断至关重要。H&E染色病理切片是诊断金标准，但人工分析存在主观性强、效率低的问题。
一般来说，我们重点关注切片里细胞核的形态是否正常，有没有出现异常增殖等情况。

**H&E染色原理：**
苏木精（Hematoxylin）将细胞核染成蓝紫色，伊红（Eosin）将细胞质染成粉红色。

在BreastPathQ数据中，训练集有2394个H&E切片，验证集有185个H&E切片。

我们的分割目标是提取蓝紫色的细胞核区域。

# 2.数据预处理

在对图像数据进行预处理的时候，由于HE染色的特性，细胞核会被染成蓝紫色，所有进行细胞核数量分割时关注蓝色通道的信息更有价值，所以我们分离了蓝色通道。

而后我们应用CLAHE（ **Contrast Limited Adaptive Histogram Equalization，**限制对比度自适应直方图均衡化）增强器处理病理切片这种光照和染色不均匀的现象。

```cpp
import cv2
import numpy as np

def preprocess(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    #cv2.IMREAD_COLOR以彩色三通道读取图像
    if img is None:
        raise ValueError(f"can not read file:{path}")
    
    #专门处理HE染色病理切片，cv2.IMREAD_COLOR读取的顺序是bgr而不是rgb
    b,g,r = cv2.split(img)
    #用cd.split分割三个单通道二维数组
    #由于HE染色的特性，细胞核会被染成蓝紫色，所有进行细胞核数量分割时关注蓝色通道的信息更有价值，设置高斯核为（5，5）5*5像素是病理图像的经验平衡点，标准差为0，这两个参数可以进行调整
    blur = cv2.GaussianBlur(b,(5,5),0)
    #采用高斯滤波降噪

    #创建clahe增强器
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(blur)
    return img,enhanced

```

但是一开始用上面的蓝色通道去做，效果不是很好，后面引入了颜色反卷积，把高斯滤波的核也变小了，在clahe的增强上，缩小了比对面积和增强了内部对比度。
颜色反卷积（Color/Stain Deconvolution）是一种适合用于免疫组化图像的一种基于光学物理定律的数学方法，能把一张多种染料混合染色的明场显微图像（如 H&E 或 H-DAB 免疫组化），在像素级别拆分成每种染料各自的浓度图，从而实现对各染色成分的独立、定量分析
```python
import cv2
import numpy as np

from skimage.color import rgb2hed

def preprocess(image_path=None, img=None):
    if img is None:
        img = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"can not read image: {image_path}")

    # 1. HED 颜色反卷积：提取苏木精(H)通道 = 纯细胞核信号
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    hed = rgb2hed(rgb)
    h_channel = (hed[:, :, 0] * 255).astype(np.uint8)

    # 2. 高斯滤波：核必须小，(3,3) 是细胞核级别的上限
    blur = cv2.GaussianBlur(h_channel, (1, 1), 0)
    #OpenCV 的 GaussianBlur 强制要求核大小必须是正奇数（1, 3, 5, 7...）

    # 3. CLAHE 增强小核对比度
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(4, 4))
    enhanced = clahe.apply(blur)

    return img, enhanced
```

# 3.分水岭分割

当我们拿到进行预处理过的图像enhanced之后，我们就开始对其进行分割。

我们的分割算法是应用Otsu自动阈值二值化方法，用enhanced图像来生成binary图像（也就是黑白图，细胞核为白，其余背景为黑）。Otsu自动阈值二值化方法的原理是假设整张图的灰度直方图是**双峰分布**（前景 = 细胞核，背景 = 其他），自动找一个全局阈值 T，使得类间方差最大。

而后我们再把二值化binary图通过开运算（主要目的是去噪）和闭运算（填补空洞）来形成干净的掩码，然后通过欧氏距离变换形成山地图dist（核的中心亮、边缘暗）。在u进行二次阈值，确定山顶种子点核山顶与山脚的过渡带。随后对连通组件进行标记核编码，生成标记图markers，再使用cv2.watershed来分割结果并并可视化输出。

```python
import cv2
import numpy as np

#实现watershed分割
def watershed_segment(img, enhanced, min_dist_ratio=0.2):
    #三个输入，img原始彩色图，enhanced是CLAHE增强后的蓝色通道灰度图，min_dist_ratio是距离变换阈值，控制切得多细，0.2表示只保留距离山顶20%以上的区域作为种子。
    _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY +cv2.THRESH_OTSU)
    #进行Otsu自动阈值二值化，cv2.THRESH_BINARY实现将大于阈值的变成255（白色），小于的变成0（黑色），这个阈值时用cv2.THRESH_OTSU自动计算得来的，0是占位符，Otsu计算后会自动填入。
    #这个结果就是输出一张binary的黑白图，蓝紫色的细胞核区域会变成白色团，但是如果多个细胞核重合可能会连成一片白色。
    #所以我们要来创建细胞核的形态学结构，处理上面的情况
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(1,1))
    #为了贴近细胞核的形态，使用椭圆核，核大小为1*1
    #开运算：开始去除噪声，先腐蚀，将白色区域内缩一圈，将孤立的小白点去除，再膨胀，将剩下的白色区域向外扩展一圈，恢复原来的大小。
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    #闭运算，先膨胀在服饰，主要是为了填满核仁造成的空隙
    #这是因为细胞核内部通常有核仁或者是染色不均匀造成的孔洞。
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=2)
    #进行距离变换，计算每个白色到黑色的直线距离。
    dist = cv2.distanceTransform(closed,cv2.DIST_L2, 5)
    #5是距离掩膜大小，影响精度 DIST_L2是欧式距离，DIST_L1是曼哈顿距离
    #在这一步就像是我们在构建一张山的地图的等高线，每个细胞核是山顶，细胞核边缘是山脚。
    #在距离变换图再次用阈值提取山顶区域。
    _, fg = cv2.threshold(dist, min_dist_ratio * dist.max(), 255, 0)
    #两个重叠细胞核在距离变换后形成两座独立山峰，通过切掉山脚只保留山顶，就得到每个细胞核的独立中心种子点
    fg = np.uint8(fg)
    #将fg转化为8位的无符号整数
    bg = cv2.dilate(closed, kernel, iterations=2)
    #把closed往外膨胀两圈，膨胀的区域之外就是确定的bg背景，也就是黑色非细胞核部分。
    #划分不确定地带
    unknown = cv2.subtract(bg, fg)
    #fg里可能有多个不连通白块，cv2.connectedComponents()则是针对连通的块打编号
    num_markers, markers = cv2.connectedComponents(fg)
    markers =  markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(img, markers)
    #执行分水岭算法
    result = img.copy()
    #复制原图用于可视化
    result[markers == -1] = [0,0,255]
    return markers, result, binary, dist

```

# 4.细胞核计数与可视化

然后我们对分割好的result图像进行细胞核的计数和可视化。

count.py

```python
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

```

visualize.py

```python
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
    print(f"report saved: {path}")

```

然后是main.py

```python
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

```

我们在终端执行下面的命令：

```shell
python main.py
```

最后就会生成这样的report结果：
![99793_41_report.png](output/99793_41_report.png)
![99807_13_report.png](output/99807_13_report.png)
说实话这个分割还可以，但是面对分辨率特别小的细胞核就会出现一些问题了，需要改一改阈值，还要优化一下形态学的定义，后面再更新优化吧ORZ
![99815_11_seg.png](output/99815_11_seg.png)
