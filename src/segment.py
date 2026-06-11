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


