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