# -*- coding: utf-8 -*-
"""
FERET (FERET-001, FERET-002, ...) + Eigenfaces (PCA)

- Split: N_TRAIN_PER_SUBJECT train + 2 test par sujet (par défaut les 2 dernières images)
- PCA: K (auto-limité par n_train-1)
- Matching:
  (1) L2 dans l'espace PCA whitened (Mahalanobis)
  (2) Angle+Mahalanobis: cosine similarity dans l'espace PCA whitened

Affichages conservés:
  - visage moyen
  - eigenfaces
  - reconstructions (sur 3 images test)
  - grilles par humain (c/t) pour L2 et Angle
  - accuracies (image-level), + taux strict "subject 100% OK" et mean(c/t)

+ Nouveau:
  - reconstruction de TA photo pour plusieurs valeurs de K (affichage simultané)
  - courbe MSE vs K
"""

import re
from pathlib import Path
from collections import defaultdict

import numpy as np
import cv2
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score


# ============================================================
# PARAMETRES
# ============================================================

# Dataset (si ton script est dans Projet/, et le dataset aussi dans Projet/FERET_80x80)
DATASET_ROOT = Path(__file__).resolve().parent / "FERET_80x80"

# PCA
K_EIGENFACES = 320
SHOW_N_EIGENFACES = 16

# Split
N_TRAIN_PER_SUBJECT = 5
TEST_POSITIONS = (-2, -1)

# Affichages
DPI = 120
SHOW_PCA_FIGURES = True

# Grille par humain (c/t)
PLOT_PER_SUBJECT_GRID = True
SHOW_ONLY_NOT_PERFECT = False  # True => affiche seulement les sujets pas "t/t"
N_COLS_GRID = 25
CELL_INCH = 0.55

# ===== Reconstruction de TA photo pour plusieurs K =====
ENABLE_USER_RECONSTRUCTION = True
USER_IMAGE_PATH = (
    Path(__file__).resolve().parent / "Theo.tif"
)  # <-- mets ton fichier ici
K_LIST_USER = [10, 20, 50, 100, 200, 400, 800]  # valeurs K affichées
USE_ONLY_TRAIN_FOR_USER_PCA = (
    True  # PCA pour ta reconstruction: train only (recommandé)
)


# ============================================================
# UTILS
# ============================================================
def natural_key(s: str):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", s)]


def imread_unicode(path: Path, flags=cv2.IMREAD_UNCHANGED):
    """Lecture robuste Unicode Windows: np.fromfile + cv2.imdecode."""
    path = Path(path)
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, flags)


def to_gray_uint8(img: np.ndarray) -> np.ndarray:
    """Convertit en grayscale uint8, gère uint16/float/RGB."""
    if img is None:
        return None
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype == np.uint8:
        return img
    img = img.astype(np.float32)
    mn = float(np.min(img))
    mx = float(np.max(img))
    if mx - mn < 1e-12:
        return np.zeros_like(img, dtype=np.uint8)
    img = (img - mn) / (mx - mn)
    return (255.0 * img).clip(0, 255).astype(np.uint8)


def load_and_vectorize_image(path: Path, img_shape):
    """Lit image, gray, resize, normalize [0,1], vectorise (1,d) + retourne uint8 pour display."""
    img = to_gray_uint8(imread_unicode(path, cv2.IMREAD_UNCHANGED))
    if img is None:
        raise RuntimeError(f"Impossible de lire l'image:\n  {path}")

    h, w = img_shape
    if img.shape != (h, w):
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)

    x = (img.astype(np.float32) / 255.0).ravel()[None, :]
    return x, img


def show_image(vec, img_shape, title=""):
    plt.figure(figsize=(3.2, 3.2), dpi=DPI)
    plt.imshow(vec.reshape(img_shape), cmap="gray")
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.show()


def show_eigenfaces(pca: PCA, img_shape, n_show=16):
    n_show = min(n_show, pca.components_.shape[0])
    cols = int(np.ceil(np.sqrt(n_show)))
    rows = int(np.ceil(n_show / cols))

    plt.figure(figsize=(10, 10), dpi=DPI)
    for i in range(n_show):
        ax = plt.subplot(rows, cols, i + 1)
        ax.imshow(pca.components_[i].reshape(img_shape), cmap="gray")
        ax.set_title(f"e{i+1}", fontsize=9)
        ax.axis("off")
    plt.suptitle("Top eigenfaces (PCA)")
    plt.tight_layout()
    plt.show()


def show_reconstructions(X, pca: PCA, img_shape, indices, title="Reconstructions"):
    n = len(indices)
    plt.figure(figsize=(3 * n, 6), dpi=DPI)
    for j, idx in enumerate(indices):
        x = X[idx : idx + 1]
        z = pca.transform(x)
        x_rec = pca.inverse_transform(z)

        ax1 = plt.subplot(2, n, j + 1)
        ax1.imshow(x.reshape(img_shape), cmap="gray")
        ax1.set_title("Original", fontsize=9)
        ax1.axis("off")

        ax2 = plt.subplot(2, n, n + j + 1)
        ax2.imshow(x_rec.reshape(img_shape), cmap="gray")
        ax2.set_title("Recon", fontsize=9)
        ax2.axis("off")

    plt.suptitle(title)
    plt.tight_layout()
    plt.show()


# ============================================================
# DATA LOADING
# ============================================================
def load_feret_faces(root_dir: Path):
    """
    root_dir/
      FERET-001/*.tif
      FERET-002/*.tif
    """
    root_dir = Path(root_dir)
    if not root_dir.exists():
        raise FileNotFoundError(f"Dataset introuvable:\n  {root_dir}")

    subject_dirs = sorted(
        [
            d
            for d in root_dir.iterdir()
            if d.is_dir() and d.name.upper().startswith("FERET-")
        ],
        key=lambda p: natural_key(p.name),
    )
    if len(subject_dirs) == 0:
        raise FileNotFoundError(f"Aucun dossier FERET-xxx dans:\n  {root_dir}")

    subject_to_paths = {}
    for sd in subject_dirs:
        m = re.match(r"FERET-(\d+)", sd.name.upper())
        if m is None:
            continue
        sid = int(m.group(1))

        imgs = sorted(
            list(sd.glob("*.tif")) + list(sd.glob("*.tiff")),
            key=lambda p: natural_key(p.name),
        )
        if imgs:
            subject_to_paths[sid] = imgs

    if len(subject_to_paths) == 0:
        raise FileNotFoundError(
            f"Aucune image *.tif/*.tiff trouvée sous:\n  {root_dir}"
        )

    first_path = next(iter(subject_to_paths.values()))[0]
    first_img = to_gray_uint8(imread_unicode(first_path, cv2.IMREAD_UNCHANGED))
    if first_img is None:
        raise RuntimeError(f"Impossible de lire la première image:\n  {first_path}")

    img_shape = first_img.shape
    h, w = img_shape

    paths, labels = [], []
    subject_to_indices = {}

    for sid in sorted(subject_to_paths.keys()):
        subject_to_indices[sid] = []
        for p in subject_to_paths[sid]:
            subject_to_indices[sid].append(len(paths))
            paths.append(p)
            labels.append(sid)

    X = np.zeros((len(paths), h * w), dtype=np.float32)
    for i, p in enumerate(paths):
        img = to_gray_uint8(imread_unicode(p, cv2.IMREAD_UNCHANGED))
        if img is None:
            raise RuntimeError(f"Impossible de lire l'image:\n  {p}")
        if img.shape != img_shape:
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        X[i] = (img.astype(np.float32) / 255.0).ravel()

    y = np.array(labels, dtype=np.int32)
    return X, y, img_shape, paths, subject_to_indices


def split_8train_2test(subject_to_indices, n_train=8, test_positions=(-2, -1)):
    train_idx, test_idx = [], []
    for _, idx_list in subject_to_indices.items():
        m = len(idx_list)
        if m < 3:
            continue

        tset = set()
        for pos in test_positions:
            if -m <= pos < m:
                tset.add(idx_list[pos])

        desired_tests = min(2, m - 1)
        while len(tset) < desired_tests:
            tset.add(idx_list[-(len(tset) + 1)])

        train_candidates = [i for i in idx_list if i not in tset]
        if len(train_candidates) == 0:
            continue
        if len(train_candidates) > n_train:
            train_candidates = train_candidates[:n_train]

        test_list = [i for i in idx_list if i in tset]
        train_idx.extend(train_candidates)
        test_idx.extend(test_list)

    return np.array(train_idx, dtype=int), np.array(test_idx, dtype=int)


# ============================================================
# MATCHING (2 méthodes)
# ============================================================
def nn_predict_l2(X_train, y_train, X_test):
    A = X_test.astype(np.float32)
    B = X_train.astype(np.float32)

    A2 = np.sum(A * A, axis=1, keepdims=True)
    B2 = np.sum(B * B, axis=1, keepdims=True).T
    D2 = A2 + B2 - 2.0 * (A @ B.T)
    # D² = ||A - B||² = A² + B² - 2AB^T
    D2 = np.maximum(D2, 0.0)

    nn_index = np.argmin(D2, axis=1)
    return y_train[nn_index]


def cosine_similarity_matrix(A, B, eps=1e-12):
    A = A.astype(np.float32)
    B = B.astype(np.float32)
    num = A @ B.T
    An = np.linalg.norm(A, axis=1, keepdims=True)
    Bn = np.linalg.norm(B, axis=1, keepdims=True).T
    denom = np.maximum(An * Bn, eps)
    return num / denom


def nn_predict_angle(X_train, y_train, X_test):
    sims = cosine_similarity_matrix(X_test, X_train)
    nn_index = np.argmax(sims, axis=1)
    return y_train[nn_index]


# ============================================================
# METRIQUES + GRILLE (c/t)
# ============================================================
def per_subject_stats(y_true, y_pred):
    stats = defaultdict(lambda: [0, 0])  # sid -> [correct, total]
    for t, p in zip(y_true, y_pred):
        t = int(t)
        p = int(p)
        stats[t][1] += 1
        if t == p:
            stats[t][0] += 1

    rows = []
    for sid in sorted(stats.keys()):
        c, tot = stats[sid]
        rows.append((sid, c, tot))

    strict_ok = sum(1 for (_, c, tot) in rows if c == tot)
    strict_ok_rate = strict_ok / max(1, len(rows))
    mean_correct_rate = float(np.mean([c / tot for (_, c, tot) in rows]))
    return rows, strict_ok_rate, mean_correct_rate


def plot_subject_grid(
    rows,
    title,
    image_acc,
    strict_ok_rate,
    mean_correct_rate,
    n_cols=25,
    cell_inch=0.55,
    show_only_not_perfect=False,
):
    if show_only_not_perfect:
        rows = [r for r in rows if r[1] != r[2]]

    n = len(rows)
    if n == 0:
        plt.figure(figsize=(8, 2.5), dpi=DPI)
        plt.title(title + " (rien à afficher)")
        plt.axis("off")
        plt.tight_layout()
        plt.show()
        return

    n_cols = max(1, int(n_cols))
    n_rows = int(np.ceil(n / n_cols))

    score = np.full((n_rows, n_cols), np.nan, dtype=np.float32)
    text = [["" for _ in range(n_cols)] for _ in range(n_rows)]

    for k, (sid, c, tot) in enumerate(rows):
        r = k // n_cols
        cc = k % n_cols
        score[r, cc] = c / tot
        text[r][cc] = f"{c}/{tot}"

    fig_w = max(10, n_cols * cell_inch)
    fig_h = max(4, n_rows * cell_inch + 1.2)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=DPI)
    im = ax.imshow(score, interpolation="nearest", vmin=0.0, vmax=1.0, cmap="RdYlGn")
    ax.set_axis_off()

    ax.set_title(
        f"{title}\n"
        f"Image accuracy={image_acc*100:.1f}% | Subject strict OK={strict_ok_rate*100:.1f}% | Mean (c/t)={mean_correct_rate*100:.1f}%",
        pad=18,
    )

    base_fs = 10
    fs = max(6, int(base_fs - 0.05 * (n_cols - 20) - 0.08 * (n_rows - 10)))

    for r in range(n_rows):
        for cc in range(n_cols):
            if text[r][cc] != "":
                ax.text(
                    cc,
                    r,
                    text[r][cc],
                    ha="center",
                    va="center",
                    fontsize=fs,
                    color="black",
                )

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("c/t (fraction correcte)", rotation=90)

    fig.text(
        0.02,
        0.01,
        "Chaque case = 1 humain | Texte = c/t (nb tests corrects / nb tests)",
        fontsize=11,
    )
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    plt.show()


# ============================================================
# RECONSTRUCTION MULTI-K DE TA PHOTO (sans 'pause')
# ============================================================
def reconstruct_with_K(x_vec, pca_full: PCA, K: int):
    """
    Reconstruit x via les K premières composantes de pca_full.
    x_hat = mean + ((x-mean) @ U_K^T) @ U_K
    """
    K = int(K)
    mean = pca_full.mean_[None, :]
    U = pca_full.components_[:K, :]
    xc = x_vec - mean
    z = xc @ U.T
    x_hat = mean + z @ U
    return x_hat


def plot_user_reconstructions(x_user, img_user_uint8, img_shape, pca_full: PCA, K_list):
    max_k_fit = pca_full.components_.shape[0]
    Ks = [int(k) for k in K_list if int(k) <= max_k_fit]
    if len(Ks) == 0:
        print("[WARN] Aucun K affichable pour ta photo (K_list > K_fit).")
        return

    h, w = img_shape
    recons = []
    mses = []
    for K in Ks:
        x_hat = reconstruct_with_K(x_user, pca_full, K)
        recons.append(x_hat)
        mses.append(float(np.mean((x_user - x_hat) ** 2)))

    # 1 fenêtre: original + reconstructions
    ncols = 1 + len(Ks)
    fig_w = max(10, 2.6 * ncols)
    fig_h = 4.2
    fig, axes = plt.subplots(1, ncols, figsize=(fig_w, fig_h), dpi=DPI)
    if ncols == 1:
        axes = [axes]

    axes[0].imshow(img_user_uint8, cmap="gray")
    axes[0].set_title("Original")
    axes[0].axis("off")

    for i, (K, x_hat, mse) in enumerate(zip(Ks, recons, mses), start=1):
        img_hat = (x_hat.reshape(h, w) * 255.0).clip(0, 255).astype(np.uint8)
        axes[i].imshow(img_hat, cmap="gray")
        axes[i].set_title(f"K={K}\nMSE={mse:.2e}")
        axes[i].axis("off")

    fig.suptitle("Ta photo – reconstruction PCA (plusieurs K)", y=1.03, fontsize=14)
    plt.tight_layout()

    # 2e figure: MSE vs K (affichée en même temps)
    fig2 = plt.figure(figsize=(6.5, 4.0), dpi=DPI)
    plt.plot(Ks, mses, marker="o")
    plt.xlabel("K")
    plt.ylabel("MSE reconstruction")
    plt.title("Erreur de reconstruction (ta photo) vs K")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()


# ============================================================
# MAIN
# ============================================================
def main():
    print("Dataset root:", DATASET_ROOT)
    print("Exists:", DATASET_ROOT.exists())

    # 1) Load
    X, y, img_shape, paths, subject_to_indices = load_feret_faces(DATASET_ROOT)
    print(
        f"Loaded: {len(X)} images | {len(subject_to_indices)} sujets | img={img_shape}"
    )

    # 2) Split 8 train + 2 test
    tr_idx, te_idx = split_8train_2test(
        subject_to_indices, n_train=N_TRAIN_PER_SUBJECT, test_positions=TEST_POSITIONS
    )
    X_train, y_train = X[tr_idx], y[tr_idx]
    X_test, y_test = X[te_idx], y[te_idx]
    print(f"Train: {len(X_train)} | Test: {len(X_test)} (≈2 tests / sujet)")

    #  如果有5个人，每人5张训练图
    # X_train.shape = (25, 6400)
    #                ↓       ↓
    #             25张图   每张6400像素

    # X_train[0] = [128, 120, 115, ..., 90]  # 长度6400，值在[0, 1]
    # #             ↑
    # #        某个人的某张照片（展开成向量）

    # 3) PCA K (auto-limité)
    max_k = max(1, len(X_train) - 1)
    K = min(K_EIGENFACES, max_k)
    if K != K_EIGENFACES:
        print(
            f"[INFO] K demandé={K_EIGENFACES}, n_train={len(X_train)} -> K ajusté à {K}"
        )

    pca = PCA(n_components=K, svd_solver="randomized", whiten=False, random_state=0)
    Z_train = pca.fit_transform(X_train)
    Z_test = pca.transform(X_test)

    # Z_train.shape = (25, 320)
    # #              ↓       ↓
    # #          25张图   K个PCA特征

    # # 对每个特征维度j：
    # Z_train_w[:, j] = Z_train[:, j] / sqrt(variance_j)
    # Whitening做的事：对每个PCA维度进行方差归一化

    explained = 100.0 * float(np.sum(pca.explained_variance_ratio_))
    print(f"PCA: K={K} | variance expliquée cumulée ≈ {explained:.1f}%")

    # 4) Whitening (Mahalanobis)
    lam = pca.explained_variance_.astype(np.float32)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(lam, 1e-12))
    Z_train_w = Z_train * inv_sqrt[None, :]
    Z_test_w = Z_test * inv_sqrt[None, :]

    # 5) METHOD 1: L2
    y_pred_l2 = nn_predict_l2(Z_train_w, y_train, Z_test_w)
    acc_l2 = accuracy_score(y_test, y_pred_l2)

    # 6) METHOD 2: Angle+Mah (cosine)
    y_pred_ang = nn_predict_angle(Z_train_w, y_train, Z_test_w)
    acc_ang = accuracy_score(y_test, y_pred_ang)

    print("\n==================== COMPARAISON ====================")
    print(f"L2 image accuracy     : {acc_l2 * 100:.2f}%")
    print(f"Angle image accuracy  : {acc_ang * 100:.2f}%")
    print(f"Delta (Angle - L2)    : {(acc_ang - acc_l2) * 100:+.2f} points")

    # 7) Affichages PCA (conservés)
    if SHOW_PCA_FIGURES:
        mean_face = np.mean(X_train, axis=0)
        show_image(mean_face, img_shape, "Visage moyen (train)")
        show_eigenfaces(pca, img_shape, n_show=SHOW_N_EIGENFACES)
        show_reconstructions(
            X, pca, img_shape, te_idx[:3].tolist(), title=f"Reconstructions (K={K})"
        )

    # 8) Grilles par humain (c/t) pour les 2 méthodes
    if PLOT_PER_SUBJECT_GRID:
        rows_l2, strict_l2, mean_ct_l2 = per_subject_stats(y_test, y_pred_l2)
        rows_ang, strict_ang, mean_ct_ang = per_subject_stats(y_test, y_pred_ang)

        plot_subject_grid(
            rows_l2,
            title="Par humain (c/t) - L2 (whitened PCA)",
            image_acc=acc_l2,
            strict_ok_rate=strict_l2,
            mean_correct_rate=mean_ct_l2,
            n_cols=N_COLS_GRID,
            cell_inch=CELL_INCH,
            show_only_not_perfect=SHOW_ONLY_NOT_PERFECT,
        )

        plot_subject_grid(
            rows_ang,
            title="Par humain (c/t) - Angle+Mah (cosine on whitened)",
            image_acc=acc_ang,
            strict_ok_rate=strict_ang,
            mean_correct_rate=mean_ct_ang,
            n_cols=N_COLS_GRID,
            cell_inch=CELL_INCH,
            show_only_not_perfect=SHOW_ONLY_NOT_PERFECT,
        )

    # 9) Ta photo: reconstruction pour plusieurs K, affichage simultané
    if ENABLE_USER_RECONSTRUCTION:
        if not USER_IMAGE_PATH.exists():
            print(f"[WARN] USER_IMAGE_PATH introuvable: {USER_IMAGE_PATH}")
        else:
            x_user, img_user_uint8 = load_and_vectorize_image(
                USER_IMAGE_PATH, img_shape
            )

            # PCA "full" pour ta reconstruction: fit une fois à Kmax
            X_pca_user = X_train if USE_ONLY_TRAIN_FOR_USER_PCA else X
            max_k_allowed = max(1, len(X_pca_user) - 1)
            K_max_req = max(int(k) for k in K_LIST_USER)
            K_max_fit = min(K_max_req, max_k_allowed)

            if K_max_fit != K_max_req:
                print(
                    f"[INFO] Pour ta reconstruction: Kmax demandé={K_max_req}, limite n_samples-1={max_k_allowed} -> Kmax fit={K_max_fit}"
                )

            pca_full_user = PCA(
                n_components=K_max_fit,
                svd_solver="randomized",
                whiten=False,
                random_state=0,
            )
            pca_full_user.fit(X_pca_user)

            plot_user_reconstructions(
                x_user, img_user_uint8, img_shape, pca_full_user, K_LIST_USER
            )

    # Un seul show global => tout apparaît sans 'space' entre figures
    plt.show()


if __name__ == "__main__":
    main()
