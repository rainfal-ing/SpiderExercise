import cv2
import numpy as np
import scipy.ndimage.interpolation as ndii
import numpy.fft as fft
EXCESS_CONST = 1.1

"""已读部分"""
#获取边缘平均像素值
def get_borderval(img, radius=None):
    if radius is None:
        mindim = min(img.shape)
        radius = max(1, mindim // 20)
    mask = np.zeros_like(img, dtype=np.bool)
    mask[:, :radius] = True
    mask[:, -radius:] = True
    mask[:radius, :] = True
    mask[-radius:, :] = True

    mean = np.median(img[mask])
    return mean
#获取合适的对数参数坐标系的对数基底
def _get_log_base(shape, new_r):
    old_r = shape[0] * EXCESS_CONST
    old_r /= 2.0
    log_base = np.exp(np.log(old_r) / new_r)
    return log_base
#二维切趾窗算法
def get_apofield(shape, aporad):
    if aporad == 0:
        return np.ones(shape, dtype=float)
    apos = np.hanning(aporad * 2)
    vecs = []
    for dim in shape:
        assert dim > aporad * 2, \
            "切趾半径 %d 对于形状维度 %d 来说太大了" % (aporad, dim)
        toapp = np.ones(dim)
        toapp[:aporad] = apos[:aporad]
        toapp[-aporad:] = apos[-aporad:]
        vecs.append(toapp)
    apofield = np.outer(vecs[0], vecs[1])
    return apofield
#切趾处理算法
def _apodize(what, aporad=None, ratio=None):
    if aporad is None:
        mindim = min(what.shape)
        aporad = int(mindim * 0.12)
    apofield = get_apofield(what.shape, aporad)
    res = what * apofield
    if ratio is not None:
        ratio = float(ratio)
        bg = ndii.gaussian_filter(what, aporad / ratio, mode='wrap')
    else:
        bg = get_borderval(what, aporad // 2)
    res += bg * (1 - apofield)
    return res
def _argmax2D(array, reports=None):
    """
    简单的二维argmax函数，带有简单的锐度指示
    """
    amax = np.argmax(array)
    ret = list(np.unravel_index(amax, array.shape))

    return np.array(ret)
def _phase_correlation(im0, im1, callback=None, * args):
    """
    计算im0和im1之间的相位相关

    参数:
        im0
        im1
        callback (函数): 处理互功率谱（即选择最佳元素的坐标，通常是最高元素的坐标）。
            默认为 :func:`imreg_dft.utils.argmax2D`

    返回:
        元组: 平移向量 (Y, X)。平移向量为 (0, 0) 表示两幅图像匹配。
    """
    if callback is None:
        callback = _argmax2D

    # TODO: 实现某种形式的相位相关高通滤波
    f0, f1 = [fft.fft2(arr) for arr in (im0, im1)]
    # 频谱可能已经被滤波，因此必须采取预防措施避免除以零
    eps = abs(f1).max() * 1e-15
    # cps == im0和im1的互功率谱
    cps = abs(fft.ifft2((f0 * f1.conjugate()) / (abs(f0) * abs(f1) + eps)))
    # scps = 平移后的cps
    scps = fft.fftshift(cps)

    (t0, t1), success = callback(scps, * args)
    ret = np.array((t0, t1))

    # _compensate_fftshift在这里不合适，这样就可以了。
    t0 -= f0.shape[0] // 2
    t1 -= f0.shape[1] // 2
    ret -= np.array(f0.shape, int) // 2
    return ret, success
def wrap_angle(angles, ceil=2 * np.pi):
    """
    参数:
        angles (float 或 ndarray，单位取决于kwarg ``ceil``)
        ceil (float): 周转值
    """
    angles += ceil / 2.0
    angles %= ceil
    angles -= ceil / 2.0
    return angles
#获取极坐标的原始参数范围，范围是正方形，边长为长和宽的最大值
def _get_pcorr_shape(shape):
    ret = (int(max(shape) * 1.0),) * 2
    return ret
def _get_angles(shape):
    """
    在对数极坐标频谱中，（第一个）坐标对应角度。
    此函数返回（两个）坐标到相应角度的映射。
    """
    ret = np.zeros(shape, dtype=np.float64)
    ret -= np.linspace(0, np.pi, shape[0], endpoint=False)[:, np.newaxis]
    return ret
def _get_lograd(shape, log_base):
    """
    在对数极坐标频谱中，（第二个）坐标对应角度。
    此函数返回（两个）坐标到相应尺度的映射。

    返回:
        形状为 ``shape`` 的二维np.ndarray，-1坐标包含从0到log_base ** (shape[1] - 1)的尺度
    """
    ret = np.zeros(shape, dtype=np.float64)
    ret += np.power(log_base, np.arange(shape[1], dtype=float))[np.newaxis, :]
    return ret
def _logpolar(image, shape, log_base, bgval=None):
    """
    返回对数极坐标变换后的图像
    考虑矩形图像频谱的各向异性

    参数:
        image: 要变换的图像
        shape: 变换后图像的形状
        log_base: 变换参数，通过 :func:`_get_log_base` 获取
        bgval: 背景值。如果为None，使用图像的最小值。

    返回:
        变换后的图像
    """
    if bgval is None:
        bgval = np.percentile(image, 1)
    imshape = np.array(image.shape)
    center = imshape[0] / 2.0, imshape[1] / 2.0
    # 0 .. pi = 仅使用频谱的一半
    theta = _get_angles(shape)
    radius_x = _get_lograd(shape, log_base)
    radius_y = radius_x.copy()
    ellipse_coef = imshape[0] / float(imshape[1])
    # 我们必须承认，如果图像纵横比不是1.0，频谱可能会变形
    # 图像在x方向上较薄，因此我们承认x方向的频谱尺度被缩小了。
    radius_x /= ellipse_coef

    y = radius_y * np.sin(theta) + center[0]
    x = radius_x * np.cos(theta) + center[1]
    output = np.empty_like(y)
    ndii.map_coordinates(image, [y, x], output=output, order=3,
                         mode="constant", cval=bgval)
    return output
def rot180(arr):
    """
    将输入数组旋转180°
    """
    ret = np.rot90(arr, 2)
    return ret
def _get_ang_scale(ims, bgval, exponent='inf', constraints=None, reports=None):
    """
    给定两幅图像，返回它们的尺度和角度差异。

    参数:
        ims (二维ndarray的2元组类): 图像
        bgval: 我们在 :func:`map_coordinates` 中也进行填充
        exponent (float 或 'inf'): 指数相关内容，参见 :func:`similarity`
        constraints (dict, 可选)
        reports (可选)

    返回:
        元组: 尺度、角度。描述第二幅图像相对于第一幅图像的关系。
    """
    assert len(ims) == 2, \
        "仅支持两幅图像作为输入"
    shape = ims[0].shape

    ims_apod = [_apodize(im) for im in ims]
    dfts = [fft.fftshift(fft.fft2(im)) for im in ims_apod]
    filt = _logpolar_filter(shape)
    dfts = [dft * filt for dft in dfts]
    # 高通滤波以前在这里，但我们已经把它移到了更高层的接口

    pcorr_shape = _get_pcorr_shape(shape)
    log_base = _get_log_base(shape, pcorr_shape[1])
    stuffs = [_logpolar(np.abs(dft), pcorr_shape, log_base)
              for dft in dfts]
    (arg_ang, arg_rad), success = _phase_correlation(
        stuffs[0], stuffs[1],
        argmax_angscale, log_base, exponent, constraints, reports)

    angle = -np.pi * arg_ang / float(pcorr_shape[0])
    angle = np.rad2deg(angle)
    angle = wrap_angle(angle, 360)
    scale = log_base ** arg_rad

    angle = - angle
    scale = 1.0 / scale

    if reports is not None:
        reports["shape"] = filt.shape
        reports["base"] = log_base

        if reports.show("spectra"):
            reports["dfts_filt"] = dfts
        if reports.show("inputs"):
            reports["ims_filt"] = [fft.ifft2(np.fft.ifftshift(dft))
                                   for dft in dfts]
        if reports.show("logpolar"):
            reports["logpolars"] = stuffs

        if reports.show("scale_angle"):
            reports["amas-result-raw"] = (arg_ang, arg_rad)
            reports["amas-result"] = (scale, angle)
            reports["amas-success"] = success
            extent_el = pcorr_shape[1] / 2.0
            reports["amas-extent"] = (
                log_base ** (-extent_el), log_base ** extent_el,
                -90, 90
            )

    if not 0.5 < scale < 2:
        raise ValueError(
            "图像不兼容。尺度变化 %g 太大，不可信。"
            % scale)

    return scale, angle
def rectify_image(ref_path, target_path):
    img0 = cv2.imread(ref_path, cv2.IMREAD_GRAYSCALE)
    img1 = cv2.imread(target_path, cv2.IMREAD_GRAYSCALE)

    if img0 is None or img1 is None:
        print("错误：无法读取图像，请检查路径！")
        return

    print("正在计算配准参数...")
    result = similarity(img0, img1, numiter=3, constraints={'scale': [1.0, 1.0]})

    if result is None:
        print("配准失败")
        return

    angle = result['angle']
    tvec = result['tvec']  # [y, x]
    scale = result['scale']
    success = result['success']

    print(f"\n=== 变换参数 ===")
    print(f"置信度: {success:.4f}")
    print(f"旋转角度: {angle:.2f} 度")
    print(f"平移向量 (y, x): {tvec[0]:.2f}, {tvec[1]:.2f}")
    print("正在矫正图像...")
    img1_rectified = transform_img(
        img1,
        angle=angle,
        scale=scale,
        tvec=tvec
    )

    img1_rectified = np.clip(img1_rectified, 0, 255).astype(np.uint8)
    cv2.imwrite("rectified_result.png", img1_rectified)
    print("\n矫正完成！结果已保存为 rectified_result.png")
def transform_img(img, scale=1.0, angle=0.0, tvec=(0, 0),
                  mode="constant", bgval=None, order=1):
    """
    返回配准图像的平移向量。

    参数:
        img (二维或三维numpy数组): 要变换的内容。
            如果传递三维数组，则以RGB图像的方式处理——即假设坐标为 (Y, X, 通道)。
        scale (float): 尺度因子（scale > 1.0表示放大）
        angle (float): 旋转角度（顺时针）
        tvec (2元组): 像素平移向量，Y和X分量。
        mode (字符串): 变换模式（参见例如
            :func:`scipy.ndimage.shift` 及其kwarg ``mode``）。
        bgval (float): 背景的灰度（变换期间的填充）
            如果传递None，使用半径为5的 :func:`imreg_dft.get_borderval` 获取。
        order (int): 近似阶数（进行变换时）。1 =
            线性，3 = 三次等。线性效果出奇地好。

    返回:
        np.ndarray: 变换后的img，可能具有与源不同的
        （即更大的）形状。
    """
    if img.ndim == 3:
        # RGB图像的一个特别麻烦的特殊情况
        ret = np.empty_like(img)
        for idx in range(img.shape[2]):
            sli = (slice(None), slice(None), idx)
            ret[sli] = transform_img(img[sli], scale, angle, tvec,
                                     mode, bgval, order)
        return ret

    if bgval is None:
        bgval = get_borderval(img)

    bigshape = np.round(np.array(img.shape) * 1.2).astype(int)
    bg = np.zeros(bigshape, img.dtype) + bgval

    dest0 = embed_to(bg, img.copy())
    if scale != 1.0:
        dest0 = ndii.zoom(dest0, scale, order=order, mode=mode, cval=bgval)
    if angle != 0.0:
        dest0 = ndii.rotate(dest0, angle, order=order, mode=mode, cval=bgval)

    if tvec[0] != 0 or tvec[1] != 0:
        dest0 = ndii.shift(dest0, tvec, order=order, mode=mode, cval=bgval)

    bg = np.zeros_like(img) + bgval
    dest = embed_to(bg, dest0)
    return dest
def _get_odds(angle, target, stdev):
    """
    确定我们更有可能选择该角度，还是角度 + 180°

    参数:
        angle (float，度): 基础角度。
        target (float，度): 我们认为正确的角度。
            通常，我们从约束中获取这个值。
        stdev (float，度): 目标值的相关性。
            通常也从约束中获取。

    返回:
        float: 几率越大，越倾向于选择角度 + 180 而不是原始角度。几率为-1与无穷大相同。
    """
    ret = 1
    if stdev is not None:
        diffs = [abs(wrap_angle(ang, 360))
                 for ang in (target - angle, target - angle + 180)]
        odds0, odds1 = 0, 0
        if stdev > 0:
            odds0, odds1 = [np.exp(- diff ** 2 / stdev ** 2) for diff in diffs]
        if odds0 == 0 and odds1 > 0:
            # -1在_translation中被视为无穷大
            ret = -1
        elif stdev == 0 or (odds0 == 0 and odds1 == 0):
            ret = -1
            if diffs[0] < diffs[1]:
                ret = 0
        else:
            ret = odds1 / odds0
    return ret
def _similarity(im0, im1, numiter=1, order=3, constraints=None,
                filter_pcorr=0, exponent='inf', bgval=None, reports=None):
    """
    此函数接受一些输入并返回相互的旋转、尺度和平移。
    在此过程中它会做这些事情：

    * 处理正确的约束处理（默认值等）。
    * 迭代执行角度-尺度确定。
      这涉及保持约束同步。
    * 执行平移确定。
    * 计算精度。

    返回:
        包含结果的字典。
    """
    if bgval is None:
        bgval = get_borderval(im1, 5)

    shape = im0.shape
    if shape != im1.shape:
        raise ValueError("图像必须具有相同的形状。")
    elif im0.ndim != 2:
        raise ValueError("图像必须是二维的。")

    # 我们将迭代并精确化尺度和角度估计
    scale = 1.0
    angle = 0.0
    im2 = im1

    constraints_default = dict(angle=[0, None], scale=[1, None])
    if constraints is None:
        constraints = constraints_default

    # 我们防止调用者只传递一个约束键的情况。
    # 现在，提供的约束只会替换默认值。
    constraints_default.update(constraints)
    constraints = constraints_default

    # 在迭代期间，我们也必须处理约束。
    # 所以我们制作副本以保持原始不变
    constraints_dynamic = constraints.copy()
    constraints_dynamic["scale"] = list(constraints["scale"])
    constraints_dynamic["angle"] = list(constraints["angle"])

    if reports is not None and reports.show("transformed"):
        reports["after_tform"] = [im2.copy()]

    for ii in range(numiter):
        newscale, newangle = _get_ang_scale([im0, im2], bgval, exponent,
                                            constraints_dynamic, reports)
        scale *= newscale
        angle += newangle

        constraints_dynamic["scale"][0] /= newscale
        constraints_dynamic["angle"][0] -= newangle

        im2 = transform_img(im1, scale, angle, bgval=bgval, order=order)

        if reports is not None and reports.show("transformed"):
            reports["after_tform"].append(im2.copy())

    # 这里我们看看180度翻转的情况
    target, stdev = constraints.get("angle", (0, None))
    odds = _get_odds(angle, target, stdev)

    # 现在我们可以使用相位相关来猜测平移
    res = translation(im0, im2, filter_pcorr, odds,
                      constraints, reports)

    # 对数极坐标变换可能将角度搞错了180度。
    # 相位相关可以帮助我们纠正这一点
    angle += res["angle"]
    res["angle"] = wrap_angle(angle, 360)

    # 不知道它有什么用，但它会稍微改变尺度
    # scale = (im1.shape[1] - 1) / (int(im1.shape[1] / scale) - 1)

    Dangle, Dscale = _get_precision(shape, scale)

    res["scale"] = scale
    res["Dscale"] = Dscale
    res["Dangle"] = Dangle
    # 0.25因为我们现在有亚像素精度
    res["Dt"] = 0.25

    return res



"""未读部分"""

def _logpolar_filter(shape):
    """
    为对数极坐标变换制作径向余弦滤波器。
    此滤波器抑制低频并完全去除零频。
    """
    yy = np.linspace(- np.pi / 2., np.pi / 2., shape[0])[:, np.newaxis]
    xx = np.linspace(- np.pi / 2., np.pi / 2., shape[1])[np.newaxis, :]
    # 使用对数极坐标变换时必须抑制低空间频率。尺度信息在低频中反映很差。
    rads = np.sqrt(yy ** 2 + xx ** 2)
    filt = 1.0 - np.cos(rads) ** 2
    # vvv 这其实不重要，反正很高的频率也不太好用
    filt[np.abs(rads) > np.pi / 2] = 1
    return filt

def _get_constraint_mask(shape, log_base, constraints=None):
    """
    准备掩码以应用于互功率谱的约束。
    """
    if constraints is None:
        constraints = {}

    mask = np.ones(shape, float)

    # 这里，我们创建调制最佳对应关系选择的掩码。
    # 通常，我们查看对数极坐标数组并识别坐标到量值的映射。
    if "scale" in constraints:
        scale, sigma = constraints["scale"]
        scales = fft.ifftshift(_get_lograd(shape, log_base))
        # vvv 这是将_get_lograd的结果（以像素为单位的对数半径）转换为线性尺度的某种变换。
        scales *= log_base ** (- shape[1] / 2.0)
        # 这使得scales数组在scales接近'scale'的地方较低
        scales -= 1.0 / scale
        if sigma == 0:
            # 没有：ascales = np.abs(scales - scale)
            # 因为scales在接近'scale'的地方已经很低了
            ascales = np.abs(scales)
            scale_min = ascales.min()
            mask[ascales > scale_min] = 0
        elif sigma is None:
            pass
        else:
            mask *= np.exp(-scales ** 2 / sigma ** 2)

    if "angle" in constraints:
        angle, sigma = constraints["angle"]
        angles = _get_angles(shape)
        # 我们故意翻转符号
        # TODO: ^^^ 为什么？？？
        angles += np.deg2rad(angle)
        # TODO: 检查环绕处理。因为pi+1 != 1，这可能会很棘手
        wrap_angle(angles, np.pi)
        angles = np.rad2deg(angles)
        if sigma == 0:
            aangles = np.abs(angles)
            angle_min = aangles.min()
            mask[aangles > angle_min] = 0
        elif sigma is None:
            pass
        else:
            mask *= np.exp(-angles ** 2 / sigma ** 2)

    mask = fft.fftshift(mask)
    return mask

def _get_subarr(array, center, rad):
    """
    参数:
        array (ndarray): 要搜索的数组
        center (2元组): 数组中要搜索的中心点
        rad (int): 搜索半径，无半径（即获取单个点）意味着rad == 0
    """
    dim = 1 + 2 * rad
    subarr = np.zeros((dim,) * 2)
    corner = np.array(center) - rad
    for ii in range(dim):
        yidx = corner[0] + ii
        yidx %= array.shape[0]
        for jj in range(dim):
            xidx = corner[1] + jj
            xidx %= array.shape[1]
            subarr[ii, jj] = array[yidx, xidx]
    return subarr

def _argmax_ext(array, exponent):
    """
    计算提供数组的质心（COM）坐标。

    参数:
        array (ndarray): 要检查的数组。
        exponent (float 或 'inf'): 我们对数组进行幂运算的指数。如果给出'inf'，则取数组最大值的坐标。

    返回:
        np.ndarray: 质心坐标元组，允许浮点值！
    """

    # 当为_argmax_ext使用整数指数时，最好将中性旋转/尺度放在中心而不是靠近边缘

    ret = None
    if exponent == "inf":
        ret = _argmax2D(array)
    else:
        col = np.arange(array.shape[0])[:, np.newaxis]
        row = np.arange(array.shape[1])[np.newaxis, :]

        arr2 = array ** exponent
        arrsum = arr2.sum()
        if arrsum == 0:
            # 我们必须返回某个值，所以就返回(0, 0)
            return np.zeros(2)
        arrprody = np.sum(arr2 * col) / arrsum
        arrprodx = np.sum(arr2 * row) / arrsum
        ret = [arrprody, arrprodx]
        # 我们不使用它，但它仍然能告诉我们值的分布情况

    return np.array(ret)
def _interpolate(array, rough, rad=2):
    """
    返回在数组中经过四舍五入后的索引。

    结果索引元组的每个分量都在零和数组形状之间。
    """
    rough = np.round(rough).astype(int)
    surroundings = _get_subarr(array, rough, rad)
    com = _argmax_ext(surroundings, 1)
    offset = com - rad
    ret = rough + offset
    # 类似于win.wrap，所以
    # -0.2变成0.3，然后又变成-0.2，四舍五入为0
    # -0.8变成-0.3 -> len() - 0.3，然后len() - 0.8，四舍五入为len() - 1。对！
    ret += 0.5
    ret %= np.array(array.shape).astype(int)
    ret -= 0.5
    return ret


def _get_success(array, coord, radius=2):
    """
    给定一个坐标，检查其周围的数组并返回一个表示“匹配”程度的数字。

    参数:
        radius: 获取此半径内坐标邻域的和作为成功度
        coord: 最大值的坐标。允许浮点值（并在内部转换为整数）

    返回:
        0到1之间的浮点数作为成功度（可能略高于1）。
        这个数字的含义比较宽松，但越高越好。
    """
    coord = np.round(coord).astype(int)
    coord = tuple(coord)

    subarr = _get_subarr(array, coord, 2)

    theval = subarr.sum()
    theval2 = array[coord]
    # bigval = np.percentile(array, 97)
    # success = theval / bigval
    # TODO: 仔细考虑一下
    success = np.sqrt(theval * theval2)
    return success

def argmax_angscale(array, log_base, exponent, constraints=None, reports=None):
    """
    给定功率谱，我们选择最佳拟合。

    功率谱经过约束掩码处理，然后传递给 :func:`_argmax_ext`。
    """
    mask = _get_constraint_mask(array.shape, log_base, constraints)
    array_orig = array.copy()

    array *= mask
    ret = _argmax_ext(array, exponent)
    ret_final = _interpolate(array, ret)

    if reports is not None and reports.show("scale_angle"):
        reports["amas-orig"] = array_orig.copy()
        reports["amas-postproc"] = array.copy()

    success = _get_success(array_orig, tuple(ret_final), 0)
    return ret_final, success

def _get_precision(shape, scale=1):
    """
    给定对数极坐标变换的参数，获取正确值所在区间的宽度。

    参数:
        shape (tuple): 图像形状
        scale (float): 尺度差异（精度会变化）
    """
    pcorr_shape = _get_pcorr_shape(shape)
    log_base = _get_log_base(shape, pcorr_shape[1])
    # * 0.5 <= 最大偏差是步长的一半
    # * 0.25 <= 我们现在有亚像素精度，0.5 / 2 == 0.25
    # sccale: 尺度偏差取决于尺度值
    Dscale = scale * (log_base - 1) * 0.25
    # angle: 角度偏差是恒定的
    Dangle = 180.0 / pcorr_shape[0] * 0.25
    return Dangle, Dscale

def argmax_translation(array, filter_pcorr, constraints=None, reports=None):
    if constraints is None:
        constraints = dict(tx=(0, None), ty=(0, None))

    # 我们想保留原始版本，这里很明显不会被意外修改
    array_orig = array.copy()
    if filter_pcorr > 0:
        array = ndii.minimum_filter(array, filter_pcorr)

    ashape = np.array(array.shape, int)
    mask = np.ones(ashape, float)
    # 首先是Y，然后是X
    for dim, key in enumerate(("ty", "tx")):
        if constraints.get(key, (0, None))[1] is None:
            continue
        pos, sigma = constraints[key]
        alen = ashape[dim]
        dom = np.linspace(-alen // 2, -alen // 2 + alen, alen, False)
        if sigma == 0:
            # 生成一个最接近该位置的二进制数组
            idx = np.argmin(np.abs(dom - pos))
            vals = np.zeros(dom.size)
            vals[idx] = 1.0
        else:
            vals = np.exp(- (dom - pos) ** 2 / sigma ** 2)
        if dim == 0:
            mask *= vals[:, np.newaxis]
        else:
            mask *= vals[np.newaxis, :]

    array *= mask

    # 我们已经是FFTSHIFTED的了。
    # 禁止太大的平移
    aporad = (ashape // 6).min()
    mask2 = get_apofield(ashape, aporad)
    array *= mask2
    # 找到我们要找的东西
    tvec = _argmax_ext(array, 'inf')
    tvec = _interpolate(array_orig, tvec)

    # 如果我们使用约束或最小值滤波，
    # array_orig[tvec] 可能不是最大值
    success = _get_success(array_orig, tuple(tvec), 2)

    if reports is not None and reports.show("translation"):
        reports["amt-orig"] = array_orig.copy()
        reports["amt-postproc"] = array.copy()

    return tvec, success

def _translation(im0, im1, filter_pcorr=0, constraints=None, reports=None):
    """
    平移相位相关的简单包装器，没什么大不了的。
    """
    # 切趾和相位相关不太兼容
    # im0, im1 = [utils._apodize(im, ratio=1) for im in (im0, im1)]
    ret, succ = _phase_correlation(
        im0, im1,
        argmax_translation, filter_pcorr, constraints, reports)
    return ret, succ


def translation(im0, im1, filter_pcorr=0, odds=1, constraints=None,
                reports=None):
    """
    返回配准图像的平移向量。
    它告诉如何平移im1以得到im0。

    参数:
        im0 (二维numpy数组): 第一幅（模板）图像
        im1 (二维numpy数组): 第二幅（待配准）图像
        filter_pcorr (int): 用于平移检测的最小频谱滤波器半径，当检测失败时使用该滤波器。
            大于3的值可能没用。
        constraints (dict 或 None): 指定对寻找值的偏好。
            更详细的文档，请参考 :func:`similarity`。
            唯一的区别是，这里只使用键 ``tx`` 和/或 ``ty``
            （即两者、任意一个或都不使用）。
        odds (float): 几率越大，越倾向于选择角度 + 180 而不是原始角度。几率为-1与无穷大相同。
            值1是中性的，2的反面是1 / 2等。

    返回:
        dict: 包含以下键：``angle``、``tvec`` (Y, X)，
            和 ``success``。
    """
    angle = 0
    report_one = report_two = None
    if reports is not None and reports.show("translation"):
        report_one = reports.copy_empty()
        report_two = reports.copy_empty()

    # 我们估计原始图像的平移...
    tvec, succ = _translation(im0, im1, filter_pcorr, constraints, report_one)
    # ... 以及180度旋转图像的平移（旋转估计
    # 不区分x与x + 180度的旋转）。
    tvec2, succ2 = _translation(im0, rot180(im1), filter_pcorr,
                                constraints, report_two)

    pick_rotated = False
    if succ2 * odds > succ or odds == -1:
        pick_rotated = True

    if reports is not None and reports.show("translation"):
        reports["t0-orig"] = report_one["amt-orig"]
        reports["t0-postproc"] = report_one["amt-postproc"]
        reports["t0-success"] = succ
        reports["t0-tvec"] = tuple(tvec)

        reports["t1-orig"] = report_two["amt-orig"]
        reports["t1-postproc"] = report_two["amt-postproc"]
        reports["t1-success"] = succ2
        reports["t1-tvec"] = tuple(tvec2)

    if reports is not None and reports.show("transformed"):
        toapp = [
            transform_img(rot180(im1), tvec=tvec2, mode="wrap", order=3),
            transform_img(im1, tvec=tvec, mode="wrap", order=3),
        ]
        if pick_rotated:
            toapp = toapp[::-1]
        reports["after_tform"].extend(toapp)

    if pick_rotated:
        tvec = tvec2
        succ = succ2
        angle += 180

    ret = dict(tvec=tvec, success=succ, angle=angle)
    return ret


def _get_emslices(shape1, shape2):
    """
    :func:`embed_to` 和 :func:`undo_embed` 使用的通用代码
    """
    slices_from = []
    slices_to = []
    for dim1, dim2 in zip(shape1, shape2):
        diff = dim2 - dim1
        # 实际上：如果diff == 0:
        slice_from = slice(None)
        slice_to = slice(None)

        # dim2更大 => 我们将跳过它们的一些像素
        if diff > 0:
            # diff // 2 + rem == diff
            rem = diff - (diff // 2)
            slice_from = slice(diff // 2, dim2 - rem)
        if diff < 0:
            diff *= -1
            rem = diff - (diff // 2)
            slice_to = slice(diff // 2, dim1 - rem)
        slices_from.append(slice_from)
        slices_to.append(slice_to)
    return slices_from, slices_to

def transform_img_dict(img, tdict, bgval=None, order=1, invert=False):
    """
    :func:`transform_img` 的包装器，与 :func:`similarity` 的输出配合良好。

    参数:
        img
        tdict (字典): 变换字典——应该包含键 "scale"、"angle" 和 "tvec"
        bgval
        order
        invert (bool): 是否执行逆变换——对平移效果不太好。

    返回:
        np.ndarray: .. 另请参阅 :func:`transform_img`
    """
    scale = tdict["scale"]
    angle = tdict["angle"]
    tvec = np.array(tdict["tvec"])
    if invert:
        scale = 1.0 / scale
        angle *= -1
        tvec *= -1
    res = transform_img(img, scale, angle, tvec, bgval=bgval, order=order)
    return res

def embed_to(where, what):
    """
    给定源数组和目标数组，将源数组放入目标数组使其居中，并执行所有必要的操作（裁剪或对齐）

    参数:
        where: 目标数组（也会就地修改）
        what: 源数组

    返回:
        目标数组
    """
    slices_from, slices_to = _get_emslices(where.shape, what.shape)

    where[slices_to[0], slices_to[1]] = what[slices_from[0], slices_from[1]]
    return where


# TODO: 重构这个函数，当前的结构看起来很复杂。
def frame_img(img, mask, dst, apofield=None):
    """
    给定一个数组、一个掩码（0到1之间的浮点数）和一个距离，
    修改掩码较低的区域（大致在距离边缘dst的范围内），
    使其与掩码较高的区域良好融合。
    这样做的目的是去除图像傅里叶频谱中的杂散频率。

    参数:
        img (np.array): 我们想要修改的内容
        maski (np.array): 指示什么可以修改（0）什么不可以（1）的指示器
        dst (int): 控制边缘附近行为的参数，值可能可以从掩码中推导出来。
    """
    import scipy.ndimage as ndimg

    radius = dst / 1.8

    convmask0 = mask + 1e-10

    krad_max = radius * 6
    convimg = img
    convmask = convmask0
    convimg0 = img
    krad0 = 0.8
    krad = krad0

    while krad < krad_max:
        convimg = ndimg.gaussian_filter(convimg0 * convmask0,
                                        krad, mode='wrap')
        convmask = ndimg.gaussian_filter(convmask0, krad, mode='wrap')
        convimg /= convmask

        convimg = (convimg * (convmask - convmask0)
                   + convimg0 * (1 - convmask + convmask0))
        krad *= 1.8

        convimg0 = convimg
        convmask0 = convmask

    if apofield is not None:
        ret = convimg * (1 - apofield) + img * apofield
    else:
        ret = convimg
        ret[mask >= 1] = img[mask >= 1]

    return ret

def similarity(im0, im1, numiter=1, order=3, constraints=None,
               filter_pcorr=0, exponent='inf', reports=None):
    """
    返回相似变换后的图像im1和变换参数。
    变换参数是：各向同性尺度因子、旋转角度（度）和平移向量。

    相似变换是具有各向同性尺度且无剪切的仿射变换。

    参数:
        im0 (二维numpy数组): 第一幅（模板）图像
        im1 (二维numpy数组): 第二幅（待配准）图像
        numiter (int): 确定尺度和旋转时迭代多少次
        order (int): 近似阶数（进行变换时）。1 =
            线性，3 = 三次等。
        filter_pcorr (int): 平移检测的频谱滤波器半径
        exponent (float 或 'inf'): 处理期间使用的指数值。
            请参阅文档以获取详细解释。通常，保守时传递"inf"。
            否则，实验，低于5的值甚至不应该工作。
        constraints (dict 或 None): 指定对寻找值的偏好。
            传递None（默认）表示无约束，否则传递一个包含键
            ``angle``、``scale``、``tx`` 和/或 ``ty`` 的字典（即你可以传递
            所有、部分或不传递，都可以）。键的值应该是一个可变的2元组（例如列表），其中第一个
            值与约束中心相关，第二个值与约束的柔软度相关（数字越高，
            约束越柔软）。

            更具体地说，约束可以被视为移位高斯曲线形式的权重。
            然而，关于键和值的精确含义，
            请参阅文档部分 :ref:`constraints`。
            字典键的名称映射到命令行参数的名称。

    返回:
        dict: 包含以下键：``scale``、``angle``、``tvec`` (Y, X)，
        ``success`` 和 ``timg``（变换后的待配准图像）

    .. 注意:: 有一些限制

        * 尺度变化必须小于2。
        * 无子像素精度（但你可以使用*重采样*来解决这个问题）。
    """
    bgval = get_borderval(im1, 5)

    res = _similarity(im0, im1, numiter, order, constraints,
                      filter_pcorr, exponent, bgval, reports)

    im2 = transform_img_dict(im1, res, bgval, order)
    # 掩码的阶数应该始终为1 - 更高的值会产生奇怪的结果。
    imask = transform_img_dict(np.ones_like(im1), res, 0, 1)
    # 这去除了一些奇怪的伪影
    imask[imask > 0.8] = 1.0

    # 这里的构图 = 只是根据掩码将im2与其背景融合
    im3 = frame_img(im2, imask, 10)

    res["timg"] = im3
    return res




if __name__ == "__main__":
    ref_image_path = "../sample1.png"  # 参考图 (完美状态)
    target_image_path = "../sample3.png"  # 需要矫正的图

    rectify_image(ref_image_path, target_image_path)