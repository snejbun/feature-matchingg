import numpy as np
import matplotlib.pyplot as plt


def make_demo_image(size=220):
    img = np.zeros((size, size), dtype=float)
    img[25:80, 25:80] = 1.0
    img[120:175, 35:95] = 0.8
    img[45:95, 135:190] = 0.9
    img[120:170, 130:180] = 0.7

    for i in range(25, 190):
        if 0 <= i < size and 0 <= i + 10 < size:
            img[i, i + 10] = 1.0
            img[i, i + 11] = 1.0

    yy, xx = np.ogrid[:size, :size]
    mask = (xx - 160) ** 2 + (yy - 55) ** 2 < 18 ** 2
    img[mask] = 0.4
    return img


def affine_warp(image, matrix, output_shape):
    h, w = output_shape
    result = np.zeros((h, w), dtype=float)
    inv = np.linalg.inv(np.vstack([matrix, [0, 0, 1]]))[:2]

    for y in range(h):
        for x in range(w):
            sx, sy = inv @ np.array([x, y, 1.0])
            sx_i = int(round(sx))
            sy_i = int(round(sy))
            if 0 <= sx_i < image.shape[1] and 0 <= sy_i < image.shape[0]:
                result[y, x] = image[sy_i, sx_i]
    return result


def conv2d(image, kernel):
    kh, kw = kernel.shape
    py, px = kh // 2, kw // 2
    padded = np.pad(image, ((py, py), (px, px)), mode="edge")
    out = np.zeros_like(image, dtype=float)

    for y in range(image.shape[0]):
        for x in range(image.shape[1]):
            out[y, x] = np.sum(padded[y:y + kh, x:x + kw] * kernel)
    return out


def gaussian_kernel(size=5, sigma=1.0):
    ax = np.arange(-(size // 2), size // 2 + 1)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    return kernel / np.sum(kernel)


def harris_corners(image, max_points=90, threshold_ratio=0.02, min_distance=8):
    sx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float)
    sy = sx.T
    ix = conv2d(image, sx)
    iy = conv2d(image, sy)
    g = gaussian_kernel(5, 1.0)
    ix2 = conv2d(ix * ix, g)
    iy2 = conv2d(iy * iy, g)
    ixy = conv2d(ix * iy, g)

    k = 0.04
    response = (ix2 * iy2 - ixy ** 2) - k * (ix2 + iy2) ** 2
    threshold = threshold_ratio * response.max()
    candidates = np.argwhere(response > threshold)
    candidates = sorted(candidates, key=lambda p: response[p[0], p[1]], reverse=True)

    points = []
    for y, x in candidates:
        if all((x - px) ** 2 + (y - py) ** 2 >= min_distance ** 2 for px, py in points):
            points.append((x, y))
        if len(points) >= max_points:
            break
    return np.array(points, dtype=float)


def describe_points(image, points, patch_radius=6):
    descriptors = []
    valid_points = []
    r = patch_radius

    for x, y in points.astype(int):
        if y - r < 0 or y + r >= image.shape[0] or x - r < 0 or x + r >= image.shape[1]:
            continue
        patch = image[y - r:y + r + 1, x - r:x + r + 1].astype(float)
        patch = patch - patch.mean()
        norm = np.linalg.norm(patch)
        if norm > 1e-8:
            patch = patch / norm
        descriptors.append(patch.ravel())
        valid_points.append((x, y))

    return np.array(valid_points, dtype=float), np.array(descriptors, dtype=float)


def match_descriptors(desc1, desc2, ratio=0.75):
    matches = []
    for i, d1 in enumerate(desc1):
        distances = np.sum((desc2 - d1) ** 2, axis=1)
        order = np.argsort(distances)
        if len(order) < 2:
            continue
        best, second = order[0], order[1]
        if distances[best] < ratio * distances[second]:
            matches.append((i, best))
    return np.array(matches, dtype=int)


def estimate_affine(src, dst):
    a = []
    b = []
    for (x, y), (u, v) in zip(src, dst):
        a.append([x, y, 1, 0, 0, 0])
        a.append([0, 0, 0, x, y, 1])
        b.append(u)
        b.append(v)
    params, _, _, _ = np.linalg.lstsq(np.array(a), np.array(b), rcond=None)
    return params.reshape(2, 3)


def transform_points(points, matrix):
    homogeneous = np.column_stack([points, np.ones(len(points))])
    return homogeneous @ matrix.T


def ransac_affine(src_points, dst_points, iterations=700, threshold=4.0):
    if len(src_points) < 3:
        raise ValueError("Недостаточно соответствий для RANSAC.")

    best_matrix = None
    best_inliers = np.array([], dtype=int)

    for _ in range(iterations):
        ids = np.random.choice(len(src_points), 3, replace=False)
        matrix = estimate_affine(src_points[ids], dst_points[ids])
        predicted = transform_points(src_points, matrix)
        errors = np.linalg.norm(predicted - dst_points, axis=1)
        inliers = np.where(errors < threshold)[0]
        if len(inliers) > len(best_inliers):
            best_inliers = inliers
            best_matrix = matrix

    if best_matrix is None or len(best_inliers) < 3:
        raise ValueError("RANSAC не смог найти устойчивую модель.")
    best_matrix = estimate_affine(src_points[best_inliers], dst_points[best_inliers])
    return best_matrix, best_inliers


def draw_matches(img1, img2, pts1, pts2, matches, inlier_ids):
    h = max(img1.shape[0], img2.shape[0])
    w = img1.shape[1] + img2.shape[1]
    canvas = np.zeros((h, w), dtype=float)
    canvas[:img1.shape[0], :img1.shape[1]] = img1
    canvas[:img2.shape[0], img1.shape[1]:] = img2

    plt.figure(figsize=(12, 6))
    plt.imshow(canvas, cmap="gray")
    plt.axis("off")
    plt.title("RANSAC: согласованные и отброшенные соответствия особых точек")

    inlier_set = set(inlier_ids.tolist())
    for idx, (i, j) in enumerate(matches):
        x1, y1 = pts1[i]
        x2, y2 = pts2[j]
        x2 += img1.shape[1]
        if idx in inlier_set:
            plt.plot([x1, x2], [y1, y2], linewidth=1.4)
            plt.scatter([x1, x2], [y1, y2], s=18)
        else:
            plt.plot([x1, x2], [y1, y2], linewidth=0.5, alpha=0.18)


def main():
    np.random.seed(7)
    img1 = make_demo_image()
    angle = np.deg2rad(11)
    scale = 1.03
    tx, ty = 18, 12
    true_matrix = np.array([
        [scale * np.cos(angle), -scale * np.sin(angle), tx],
        [scale * np.sin(angle),  scale * np.cos(angle), ty]
    ])
    img2 = affine_warp(img1, true_matrix, img1.shape)
    img2 = np.clip(img2 + np.random.normal(0, 0.035, img2.shape), 0, 1)

    points1 = harris_corners(img1)
    points2 = harris_corners(img2)
    points1, desc1 = describe_points(img1, points1)
    points2, desc2 = describe_points(img2, points2)
    matches = match_descriptors(desc1, desc2)

    src = points1[matches[:, 0]]
    dst = points2[matches[:, 1]]
    estimated_matrix, inliers = ransac_affine(src, dst)

    print("Найдено особых точек на первом изображении:", len(points1))
    print("Найдено особых точек на втором изображении:", len(points2))
    print("Найдено первичных совпадений:", len(matches))
    print("Согласованных совпадений после RANSAC:", len(inliers))
    print("Оцененная аффинная матрица:")
    print(estimated_matrix)

    draw_matches(img1, img2, points1, points2, matches, inliers)
    plt.tight_layout()
    plt.savefig("ransac_result.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    main()
